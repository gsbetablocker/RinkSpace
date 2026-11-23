"""Jointly add originally named shoe/runner material measurements with uncertain track associations."""
from pathlib import Path
import json,sys
import numpy as np,torch
from scipy.special import expit
from scipy.spatial.transform import Rotation
from joint_programme import JointFit,T,I,mv,robust,array,log,mean_where
from joint_evidence import WORK,BASE,PROGRAM,OBS,digest,write,protocol,partition
from joint_source_objective import FEATURES,material_points
from calibration.program_tracking.body_tracking.source_motion_refit import NativeShoePoints
from calibration.program_tracking.body_tracking.absolute_motion_state import curve_from_packet
from calibration.program_tracking.body_tracking.skate_physics import fk_state
from motion_overlay import moving_projection
from joint_workflow import verify_frozen
from joint_validation import evaluate

LEDGER=PROGRAM/'source_work/body_skate_whole_1115.json'
METHOD=WORK/'named_method.json'
def split():
    rows=json.loads(LEDGER.read_text('utf8'))['samples'];s=np.load(OBS/'shoe_occlusion_source.npz')
    pts=s['source_pts'];sec=pts/12800;_,oldguard=partition(sec,protocol());shots=s['shot_ids']
    points=np.zeros(len(pts),int)
    for r in rows:
        if r['role']=='fit' and 'pixel_box' not in r and r.get('source_kind') in (None,'assistant_native_source_review'):
            points[np.searchsorted(pts,r['pts'])]+=1
    windows=[]
    for shot in np.unique(shots):
        ids=np.flatnonzero((shots==shot)&~oldguard)
        possible=[i for i in ids if i>=14 and i+14<len(pts) and np.all((shots[i-14:i+15]==shot)&~oldguard[i-14:i+15])]
        if possible:
            # Select by availability of direct marks only, never by residual or coordinate.
            i=max(possible,key=lambda k:(min(12,int(points[k-12:k+13].sum())),-abs(k-np.median(ids))))
            windows.append([float(sec[i-12]),float(sec[i+12])])
    cfg=dict(method=digest(__file__),ledger=digest(LEDGER),windows=windows,buffer_s=.10,steps=100,
        test='All new named material observations and descendants of source anchors in these windows and guards are excluded. Primary raw-image observations remain available. Original fully held experiment remains separately masked in the blind path.',
        evidence='Fit pixel boxes as regions; retain both sides for ambiguous tracks, coupling exclusive pairs. Exclude historical temporal guesses. Same global body, camera, contact, motion and source observations as the frozen fit.')
    if METHOD.exists():assert json.loads(METHOD.read_text('utf8'))==cfg
    else:write(METHOD,cfg)
    return cfg

def native_projection(fit,materials):
    ref=fit.ref;cam=fit.cam;geo=ref.binding.packet();ring=geo['upper'][np.unique(geo['collar'])]
    out=np.zeros((fit.n,2,len(materials),2))
    for a in range(0,fit.n,48):
        ii=np.arange(a,min(a+48,fit.n));times=(ref.times[ii,None]+cam.readout_times(ii)[:,None]*np.linspace(-.5,.5,5)).ravel()
        s=fk_state(ref,ref.at(times),np.zeros((len(times),69)))
        w=s['O'][:,:,None]+np.einsum('nfij,vj->nfvi',s['R'],materials)
        alpha=ref.binding.deformation(s['native'],s['frames'],skate_relative_R=s['skate_relative_R'])
        w[:,:,6]=s['O']+np.einsum('nfij,nfj->nfi',s['R'],ref.binding.deform(ring,alpha).mean(2))
        out[ii]=moving_projection(cam,w.reshape(len(ii),5,-1,3),ii)['uv'].reshape(len(ii),2,7,2)
    return out

def anchor(r):
    for k in ['anchor_pts','source_anchor_pts','tracking_anchor_pts','flow_anchor_pts']:
        if k in r:return r[k]
    return None

class NamedFit(JointFit):
    def __init__(self,mode):
        verify_frozen();super().__init__(mode);self.coremode=mode
        self.out=WORK/('named_'+mode);self.out.mkdir(exist_ok=True)
        cfg=split();self.mode='named_'+mode
        doc=json.loads(LEDGER.read_text('utf8'));rows=doc['samples'];exclude=np.zeros(self.n,bool)
        for a,b in cfg['windows']:exclude|=(self.t>=a-.100001)&(self.t<=b+.100001)
        exclude|=self.hidden
        def group(r):return r.get('association_track',r.get('association_group',r.get('id','')).split(':flow:',1)[0])
        banned={group(r) for r in rows if group(r) and exclude[np.searchsorted(self.pts,r['pts'])]}
        forbidden={'temporal_inference','temporal_inference_region'}
        self.rows=[r for r in rows if r['role']=='fit' and not exclude[np.searchsorted(self.pts,r['pts'])]
            and group(r) not in banned and r.get('source_kind') not in forbidden and (anchor(r) is None or not exclude[np.abs(self.pts-int(anchor(r))).argmin()])]
        factor=NativeShoePoints(None,dict(samples=self.rows));self.group=factor.groups
        self.groups=[]
        graph={k:set() for k in factor.groups}
        for pair in factor.exclusive.values():
            if len(pair)==2:
                x,y=pair;graph[x].add(y);graph[y].add(x)
        seen=set()
        for name in graph:
            if name in seen:continue
            color={name:0};queue=[name]
            while queue:
                i=queue.pop()
                for j in graph[i]:
                    if j not in color:color[j]=1-color[i];queue.append(j)
                    elif color[j]==color[i]:raise ValueError('Invalid physical-foot exclusivity')
            seen.update(color);self.groups.append([(np.array(factor.groups[k]),v) for k,v in color.items()])
        self.yix=np.array([np.searchsorted(self.pts,r['pts']) for r in self.rows])
        self.kix=np.array([FEATURES.index(r['feature']) for r in self.rows])
        box=np.asarray([r.get('pixel_box',[r['uv'],r['uv']]) for r in self.rows])
        self.lo=T(box[:,0]);self.hi=T(box[:,1]);self.sig=T(np.maximum(3.,factor.sigma))
        weights=np.minimum(factor.weight,12.);self.w=T(weights)
        self.initial_side=np.array([next(iter(options)) for options in factor.proposal_indices]);self.mat_w=T(np.eye(2)[self.initial_side])
        m=material_points(self.ref.binding);self.mat=T(m);self.cor=0
        exact=native_projection(self,m);proj=[]
        with torch.no_grad():
            for a in range(0,self.n,512):
                s=slice(a,min(a+512,self.n));proj.append(array(self.material_uv(s)))
        self.cor=T(exact-np.concatenate(proj));self.rowcache={}
        with np.load(WORK/mode/'candidate.npz') as z:start=curve_from_packet(z)
        d=np.concatenate([((start.position_controls-self.curve.position_controls)/.15)[:,None,:],
            Rotation.from_matrix((self.curve.rotation_controls.transpose(0,1,3,2)@start.rotation_controls).reshape(-1,3,3)).as_rotvec().reshape(len(self.p),22,3)],axis=1)
        with torch.no_grad():self.delta.copy_(T(d))
        self.obs_count['named_material_rows']=len(self.rows);self.obs_count['competing_material_tracks']=len(self.groups)
    def material_uv(self,s):
        state=self.state(s);point=state['org'][:,:,None]+mv(state['rr'][:,:,None],self.mat)
        pred=self.proj(point.flatten(1,2),s).reshape(*point.shape[:-1],2)
        return pred+(self.cor[s] if torch.is_tensor(self.cor) else 0.)
    def phase_update(self):
        cp,identity=super().phase_update();uv=[]
        with torch.no_grad():
            for a in range(0,self.n,512):uv.append(array(self.material_uv(slice(a,min(a+512,self.n)))))
        q=np.concatenate(uv)[self.yix,:,self.kix];diff=q-np.clip(q,array(self.lo)[:,None],array(self.hi)[:,None])
        score=np.minimum(32,(diff**2).sum(-1)/array(self.sig)[:,None]**2);weights=np.eye(2)[self.initial_side]
        for grouping in self.groups:
            cost=np.zeros(2)
            for ids,flip in grouping:cost+=np.mean(score[ids],axis=0)[::1 if flip==0 else -1]
            p=expit((cost[1]-cost[0])*1.5)
            for ids,flip in grouping:
                weights[ids]=([p,1-p] if not flip else [1-p,p])
        self.mat_w=T(weights);return cp,identity
    def loss(self,a,b):
        parts=super().loss(a,b)
        if (a,b) not in self.rowcache:
            ii=np.flatnonzero((self.yix>=a)&(self.yix<b));self.rowcache[a,b]=(I(ii),I(self.yix[ii]-a),I(self.kix[ii]))
        rows,t,k=self.rowcache[a,b]
        if not len(rows):return parts
        uv=self.material_uv(slice(a,b))[t,:,k]
        diff=uv-torch.maximum(self.lo[rows,None],torch.minimum(self.hi[rows,None],uv))
        # Express named-material readings in 3-pixel-equivalent units with their archived uncertainty.
        r=diff*(3/self.sig[rows,None,None]);weight=self.w[rows,None]*self.mat_w[rows]
        parts['original_named_material']=mean_where(robust(r,3).sum(-1),weight)*3.
        return parts
if __name__=='__main__':
    if sys.argv[1]=='prepare':split()
    else:
        mode=sys.argv[1];fit=NamedFit(mode);fit.run(100);del fit
        evaluate('named_'+mode,'held' if mode=='blind' else 'whole')

