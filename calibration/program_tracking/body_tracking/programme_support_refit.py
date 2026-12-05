"""Polish flight and travelling spin support in frozen cameras on original seconds."""
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d,minimum_filter1d
from scipy.sparse import block_diag,diags,kron,eye
from scipy.sparse.linalg import spsolve
from .programme_world_fit import calibration
from .programme_world_flight import edge
from .programme_world_motion import ProgrammeMotion
from .programme_seed import write_packet,log
from .action_clip_input import _sha256


def fit(reg,out,path,events,version):
    rec,pts,names,cam=calibration(reg);fn=ProgrammeMotion(path)
    prog=json.loads(events.read_text(encoding='utf8'))
    if str(fn.packet['source_sha256'])!=prog['source_sha256']:raise ValueError('Wrong support readings')
    t=fn.times;p=fn.packet['pelvis_world_m'];new=p.copy()
    scale=cam.info['metres_per_scene_unit'];receipts=[]
    def solve(ii,state,target,weight,dynamic,gravity,sigma):
        m=len(ii)
        landmarks=np.concatenate((state['joints'][:,:22],state['skates'].reshape(m,12,3)),axis=1)
        uv,J=cam.with_jacobian(landmarks/scale,ii);J/=scale
        vis=((uv>=[0,0])&(uv<=[1919,1079])).all(2)
        for k in np.flatnonzero(~vis.any(1)):vis[k]=True
        D1=diags([-1.,1.],[0,1],shape=(m-1,m)).tocsr()
        D2=diags([1.,-2.,1.],[0,1,2],shape=(m-2,m)).tocsr()
        w2=np.minimum.reduce((weight[:-2],weight[1:-1],weight[2:]))
        smooth=D1.T@D1/.040**2+D2.T@D2/.009**2
        ddy=D2@dynamic-gravity*.02**2
        acceleration=D2.T@diags(w2/sigma**2)@D2
        rhs=weight[:,None]*target/.022**2-D2.T@(w2[:,None]*ddy)/sigma**2
        strength=vis.astype(float);correction=np.zeros_like(target)
        for _ in range(9):
            proj=np.einsum('nkcd,nkce,nk->nde',J,J,strength)/vis.sum(1)[:,None,None]/2.4**2
            normal=np.eye(3)[None]*(weight/.022**2+(1-weight)**3/.006**2+.5/.17**2)[:,None,None]+proj
            system=block_diag(normal)+kron(smooth+acceleration,eye(3))
            correction=spsolve(system.tocsc(),rhs.ravel()).reshape(-1,3)
            pixels=np.linalg.norm(np.einsum('nkcd,nd->nkc',J,correction),axis=2)
            strength=vis*(1+np.maximum(pixels/3.2-1,0)**2*12)
        # Bound the visible change across the full skeleton on neighbouring
        # frames as well; a brief conflict should not become a correction spike.
        limit=np.minimum(1.,3.0/(pixels*vis).max(1).clip(.01))
        envelope=gaussian_filter1d(minimum_filter1d(limit,7,mode='nearest'),1.2,mode='nearest')
        correction*=np.minimum(envelope,limit)[:,None]
        # The smooth boundary joins the exact previous continuous solution.
        border=np.minimum(np.arange(m),np.arange(m)[::-1]).clip(0,5)/5
        correction*=(border*border*(3-2*border))[:,None]
        new[ii]+=correction
        visible=np.linalg.norm(np.einsum('nkcd,nd->nkc',J,correction),axis=2)*vis
        return np.percentile(visible.max(1),[50,95,100]).round(2).tolist()
    for event in prog['flights']:
        core=event['takeoff'][1],event['landing'][0]
        a,_=edge(fn,event['takeoff'],1,event.get('takeoff_foot'),core)
        b,_=edge(fn,event['landing'],-1,event.get('landing_foot'),core)
        ii=np.flatnonzero((t>=a-.26)&(t<=b+.26));tt=t[ii]-.5*(a+b)
        state=fn(t[ii]);com=state['com'];g=np.array([0,0,-9.80665])
        select=(t[ii]>=a)&(t[ii]<=b)
        M=np.column_stack((tt*0+1,tt));v=com-.5*tt[:,None]**2*g
        target=M@np.linalg.lstsq(M[select],v[select],rcond=None)[0]-v
        w=np.clip(np.minimum(t[ii]-a+.02,b+.02-t[ii])/.05,0,1)
        receipts.append([event['name'],solve(ii,state,target,w,com,g,.00057)])
    for event in prog['spin_holds']:
        a,b=event['range'];ii=np.flatnonzero((t>=a-.21)&(t<=b+.21));n=len(ii)
        s,v,om,vs=fn.velocities(t[ii]);f=int(event['support']=='right')
        # Locate the instantaneous material on the runner moving most slowly.
        rail=s['skates'][:,f,3:];rv=vs[:,f,3:];uu=np.linspace(0,1,41)
        h=np.maximum(0,2*uu-1);weights=np.stack((np.maximum(1-2*uu,0),1-abs(2*uu-1),h),1)
        points=np.einsum('km,nmj->nkj',weights,rail);vel=np.einsum('km,nmj->nkj',weights,rv)
        cost=(vel[:,:,:2]**2).sum(2)+(np.maximum(points[:,:,2]-rail[:,:,2].min(1)[:,None]-.028,0)/.05)**2
        cost+=.45*(uu[None]-.60)**2
        trans=9*(uu[:,None]-uu[None])**2;back=np.zeros((n,len(uu)),int);best=cost[0]
        for k in range(1,n):
            local=best[:,None]+trans;back[k]=local.argmin(0);best=local.min(0)+cost[k]
        selected=np.zeros(n,int);selected[-1]=best.argmin()
        for k in range(n-1,0,-1):selected[k-1]=back[k,selected[k]]
        u=gaussian_filter1d(uu[selected],2,mode='nearest')
        W=np.stack((np.maximum(1-2*u,0),1-abs(2*u-1),np.maximum(2*u-1,0)),1)
        pivot=(W[:,:,None]*rail).sum(1);drift=gaussian_filter1d(pivot,6.0,axis=0,mode='nearest')
        # Preserve observed travel; constrain high-frequency wobble about it.
        drift[:,2]-=np.sign(drift[:,2])*np.maximum(abs(drift[:,2])-.060,0)*.45
        w=np.clip(np.minimum(t[ii]-a+.07,b+.07-t[ii])/.16,0,1)
        receipts.append([event['form'],solve(ii,s,drift-pivot,w,pivot-drift,np.zeros(3),.0018)])
    result=path.parent/(version+'.npz');write_packet(result,**dict(fn.packet,pelvis_world_m=new))
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:write_packet(path.parent/(version+'_phase.npz'),**dict(z))
    log(out,'native_support_and_flight',projected_corrections_p50_p95_max_px=receipts,path=str(result),sha256=_sha256(result))
    return result
