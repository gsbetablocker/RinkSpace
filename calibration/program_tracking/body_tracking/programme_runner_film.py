"""Camera evidence for close, turning skates with a continuous ice-plane mass correction."""
import json
import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import null_space
from .action_clip_input import _sha256
from .programme_world_fit import calibration


def source_rows(reg,path,source_file,config):
    doc=json.loads(source_file.read_text(encoding='utf8'));rec,pts,shots,camera=calibration(reg)
    if rec['source']['sha256']!=doc['source_sha256']:raise ValueError('Incorrect close skate film')
    rows=[r for r in doc['samples'] if r['role']=='fit']
    detail=json.loads((reg.parent/config['turn_land_neighbours']).read_text(encoding='utf8'))
    if detail['source_sha256']!=doc['source_sha256']:raise ValueError('Incorrect neighbouring exposures')
    rows.extend(r for r in detail['samples'] if r['role']=='fit')
    from scipy.interpolate import PchipInterpolator
    for key in sorted(set(r['action'] for r in rows)):
        group=sorted([r for r in rows if r['action']==key],key=lambda r:r['pts'])
        stamps=np.array([r['pts'] for r in group])
        centres=np.array([np.asarray(r['uv']).mean(0) for r in group])
        span=PchipInterpolator(stamps,centres,axis=0)
        for stamp in pts[(pts>stamps[0])&(pts<stamps[-1])&~np.isin(pts,stamps)]:
            rows.append(dict(action=key,foot=group[0]['foot'],pts=stamp,uv=[span(stamp)],kind='centre'))

    uv=[]
    for shot in shots:
        with np.load(path.with_suffix('')/(shot+'.npz')) as archive:
            if archive['parameter_sha256']!=_sha256(path):raise ValueError('Stale rolling shutter projection')
            uv.extend(archive['skate6_uv'])
    return rows,camera,np.asarray(uv)


def plane_basis(t,windows,flights,period):
    values=[];velocity=[];acceleration=[]
    for a,b in windows:
        breaks=np.unique(np.round(np.r_[a,np.arange(round(a/period),round(b/period),8)*period,b],9))
        for lo,hi in flights:
            if a<lo and hi<b:breaks=np.unique(np.r_[breaks[(breaks<lo)|(breaks>hi)],lo,hi])
        a,b=breaks[[0,-1]];knots=np.r_[[a]*3,breaks,[b]*3];eye=np.eye(len(knots)-4)
        raw=BSpline(knots,eye,3)
        eq=[raw([a,b],d) for d in range(3)]
        for lo,hi in flights:
            if a<lo and hi<b:eq.append(raw([lo,hi],2))
        coef=null_space(np.vstack(eq))
        curve=BSpline(knots,coef,3)
        used=(t>=a-1e-8)&(t<=b+1e-8)
        for out,d in zip((values,velocity,acceleration),range(3)):
            v=np.zeros((len(t),coef.shape[1]));v[used]=curve(t[used].clip(a,b),d);out.append(v)
    return tuple(np.concatenate(rows,axis=1) for rows in (values,velocity,acceleration))


class FilmFit:
    def __init__(self,model,path,seconds,gear,reg,source,config):
        import torch
        def T(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
        rows,camera,raw=source_rows(reg,path,source,config);t=model.times;clock=model.packet['pts']
        self.times=t;period=float(np.median(np.diff(t)))
        windows=config['turn_land_mass_windows_s'];jumps=json.loads((reg.parent/config['jump_file']).read_text(encoding='utf8'))
        flights=[(r['off'][1],r['on'][0]) for r in jumps['flights']]
        self.B,self.D,self.A=plane_basis(t,windows,flights,period)
        self.w=torch.nn.Parameter(torch.zeros((self.B.shape[1],2),device='cuda'))
        self.b=T(self.B);self.d=T(self.D);self.acc=T(self.A)
        tick=np.rint(seconds/model.packet['time_base'][0]*model.packet['time_base'][1]).astype(int)
        keys=[];targets=[];kind=[];weight=[];frame=[];leg=[];ref=[];jac=[]
        for row in rows:
            i=np.searchsorted(clock,row['pts']);side=int(row['foot']=='right');j=np.searchsorted(tick,clock[i])
            if j==len(tick) or tick[j]!=clock[i]:raise ValueError('Missing exposure for the fitted steel')
            u=np.asarray(row['uv'])
            if len(u)==1:u=np.repeat(u,2,axis=0)
            _,J=camera.with_jacobian(gear[j:j+1,side,[3,5]].reshape(1,2,3)/camera.info['metres_per_scene_unit'],[i])
            frame.append(i);keys.append(j);leg.append(side);targets.append(u);kind.append(row['kind']);ref.append(raw[i,side,[3,5]])
            jac.append(J[0]/camera.info['metres_per_scene_unit'])
        self.u=seconds;self.ud=T(plane_basis(seconds,windows,flights,period)[0])
        a,b=config['turn_land_glide']['range_s'];self.support=int(config['turn_land_glide']['foot']=='right')
        self.ix=np.flatnonzero((seconds[:-1]>=a-1e-8)&(seconds[1:]<=b+1e-8)&(np.diff(seconds)<period*.3))
        self.g=T(gear[:,self.support,3:]);self.dt=T(np.diff(seconds)[self.ix,None,None])

        self.frame=frame;self.key=keys;self.side=leg
        self.jac=T(np.asarray(jac));self.prior=T(np.asarray(ref));self.target=T(np.asarray(targets));self.normal=self.target[:,1]-self.target[:,0]
        self.normal=torch.stack([-self.normal[:,1],self.normal[:,0]],dim=1)/self.normal.norm(dim=1,keepdim=True).clamp_min(1)
        self.kind={name:T(np.array(kind)==name) for name in ['span','fragment','centre']}
        sec=(self.B**2).sum(axis=1)>1.e-8
        self.rows=np.flatnonzero(sec)
        anchor=model(t[self.rows])['joints'][:,[0,12,15,20,21]]
        _,J=camera.with_jacobian(anchor/camera.info['metres_per_scene_unit'],self.rows)
        self.body_jac=T(J[:,:,:,:2]/camera.info['metres_per_scene_unit'])
    def loss(self,shift):
        import torch
        delta=shift[self.key,self.side][:,[3,5]]
        plane=self.b@self.w;xy=plane[self.frame,None]
        dp=torch.cat([delta[:,:,:2]+xy,delta[:,:,2:]],dim=-1)
        uv=self.prior+(self.jac@dp[:,:,:,None])[...,0]
        midpoint=uv.mean(1)-self.target.mean(1)
        def norm(x,s):return (1+(x/s).square().sum(-1)).sqrt()-1
        dist=((uv-self.target)*self.normal[:,None]).sum(-1)
        loss=4.*(norm(uv-self.target,2.8).mean(1)*self.kind['span']).mean()
        loss+=3.0*(norm(dist,2.2)*self.kind['fragment']).mean()
        loss+=2.6*(norm(midpoint,3.)*(self.kind['centre']+.65*self.kind['fragment'])).mean()
        body=(self.body_jac@plane[self.rows,None,:,None])[...,0]
        loss+=.5*norm(body,5.5).mean()+.06*((self.acc@self.w)[self.rows]/2.7).square().mean()
        excess=torch.relu((self.acc@self.w)[self.rows].norm(dim=-1)-6.8)
        loss+=.65*(excess.topk(8).values/1.4).square().mean()
        k=self.ix;g=self.g+shift[:,self.support,3:]
        add=self.ud@self.w;plane=g[:,:,:2]+add[:,None];xz=.5*(g[k,:,2]+g[k+1,:,2])
        mix=torch.softmax(-(xz-xz.amin(1,keepdim=True))/.002,dim=1)
        velocity=((plane[k+1]-plane[k])/self.dt*mix[:,:,None]).sum(1)
        axis=plane[k,2]-plane[k,0]+plane[k+1,2]-plane[k+1,0];axis=axis/axis.norm(dim=1,keepdim=True).clamp_min(.02)
        transverse=velocity[:,0]*axis[:,1]-velocity[:,1]*axis[:,0]
        loss+=.78*(transverse/.42).square().mean()+.22*(transverse.abs().topk(8).values/.60).square().mean()

        return loss
    def store(self,p):
        x=self.w.detach().cpu().numpy()
        p['mass_plane_position_m']+=self.B@x;p['mass_plane_velocity_m_s']+=self.D@x


def glide_windows(reg,config):
    reads=json.loads((reg.parent/config['actions_file']).read_text(encoding='utf8'))
    glides=set(config['glide_actions'])
    result=[(*row['source_s'],int(row['stance']=='right')) for row in reads['actions'] if row['action'] in glides]
    evidence=json.loads((reg.parent/config['glide_file']).read_text(encoding='utf8'))
    if evidence['source_sha256']!=reads['source_sha256']:raise ValueError('Different source for observed glides')
    for side in (0,1):
        stamps=np.sort([r['pts']*config['time_base'][0]/config['time_base'][1] for r in evidence['samples'] if r['role']=='fit' and int(r['foot']=='right')==side])
        for group in np.split(stamps,np.flatnonzero(np.diff(stamps)>.36)+1):
            if len(group)>1:result.append((float(group[0]),float(group[-1]),side))
    return result


class GlideFit:
    def __init__(self,model,path,seconds,gear,root,reg,config):
        import torch
        from .programme_held_pose import ease
        def T(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
        rec,pts,shots,cam=calibration(reg)
        if rec['source']['sha256']!=str(model.packet['source_sha256']):raise ValueError('Different skating film')
        t=model.times;self.u=seconds;self.root=T(root[:,None,None,:2]);self.gear=T(gear[:,:,:,:2]-root[:,None,None,:2]);self.z=T(gear[:,:,:,2])
        period=float(np.median(np.diff(t)));windows=glide_windows(reg,config);intervals=[];weight=np.zeros((len(seconds)-1,2));mid=(seconds[1:]+seconds[:-1])*.5
        for a,b,s in sorted(windows):
            weight[:,s]=np.maximum(weight[:,s],ease((mid-a+.045)/.085)*ease((b+.045-mid)/.085))
            lo=round((a-.68)/period)*period;hi=round((b+.68)/period)*period
            if intervals and lo<=intervals[-1][1]+.15:intervals[-1]=(intervals[-1][0],max(hi,intervals[-1][1]))
            else:intervals.append((lo,hi))
        self.use=np.flatnonzero((weight.max(1)>.001)&(np.diff(seconds)<period*.3))
        self.weight=T(weight[self.use]);self.dt=T(np.diff(seconds)[self.use,None,None,None])
        flight_doc=json.loads((reg.parent/config['jump_file']).read_text(encoding='utf8'))
        flights=[(r['off'][1],r['on'][0]) for r in flight_doc['flights']]+[config['split_flight_s']]
        # End the correction before any partially covered airborne interval.
        safe=[]
        for a,b in intervals:
            for lo,hi in flights:
                if lo<a<hi:a=hi+.02
                if lo<b<hi:b=lo-.02
            safe.append((a,b))
        self.B,self.D,self.A=plane_basis(t,safe,flights,period);self.b=T(plane_basis(seconds,safe,flights,period)[0])
        self.w=torch.nn.Parameter(torch.zeros((self.B.shape[1],2),device='cuda'))
        self.rows=np.flatnonzero((self.B**2).sum(1)>1e-9);self.acc=T(self.A[self.rows])
        native=np.flatnonzero(abs((seconds-t[0])/period-np.rint((seconds-t[0])/period))<1e-5)
        self.frames=native;idx=np.rint((seconds[native]-t[0])/period).astype(int)
        self.ends=gear[native][:,:,[3,5]].reshape(len(idx),4,3)
        _,j=cam.with_jacobian(self.ends/cam.info['metres_per_scene_unit'],idx);self.jac=T(j/cam.info['metres_per_scene_unit'])
        _,j=cam.with_jacobian(model(t[self.rows])['joints'][:,[0,12,15,20,21]]/cam.info['metres_per_scene_unit'],self.rows)
        self.upper=T(j[:,:,:,:2]/cam.info['metres_per_scene_unit']);self.bn=T(self.B[self.rows])
    def loss(self,shift):
        import torch
        add=self.b@self.w
        xy=self.gear+shift[:,:,:,:2]+self.root+add[:,None,None]
        h=self.z+shift[:,:,:,2]
        k=self.use;g0=xy[k,:,3:];g1=xy[k+1,:,3:]
        weights=torch.softmax(-.5*(h[k,:,3:]+h[k+1,:,3:])/.002,dim=-1)
        speed=((g1-g0)/self.dt*weights[:,:,:,None]).sum(2)
        axis=g0[:,:,2]-g0[:,:,0]+g1[:,:,2]-g1[:,:,0];axis=axis/axis.norm(dim=-1,keepdim=True).clamp_min(.02)
        slip=speed[:,:,0]*axis[:,:,1]-speed[:,:,1]*axis[:,:,0]
        error=slip*self.weight
        loss=1.5*(error/.32).square().mean()+.45*(error.abs().flatten().topk(20).values/.56).square().mean()
        changes=shift[self.frames][:,:,[3,5]].flatten(1,2)
        move=torch.cat((changes[:,:,:2]+add[self.frames,None],changes[:,:,2:]),dim=-1)
        pix=(self.jac@move[:,:,:,None])[...,0].norm(dim=-1)
        loss+=.65*(pix/2.5).square().mean()+.40*(torch.relu(pix-6.).flatten().topk(20).values/3.2).square().mean()
        body=(self.upper@(self.bn@self.w)[:,None,:,None])[...,0].norm(dim=-1)
        accel=(self.acc@self.w).norm(dim=-1)
        return loss+.45*(body/3.).square().mean()+.18*(accel/2).square().mean()+.8*(torch.relu(accel-6.).topk(8).values/.9).square().mean()
    def store(self,p):
        x=self.w.detach().cpu().numpy();p['mass_plane_position_m']+=self.B@x;p['mass_plane_velocity_m_s']+=self.D@x

