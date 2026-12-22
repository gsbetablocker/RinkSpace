"""Reproject all original exposures; measure local contour failures, including out-of-crop body mesh."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys,numpy as np,cv2
from scipy.spatial import cKDTree
from runner_image_review import ROOT,WORK,OBS,read_json,digest
import joint_review as review
from runner_publish import videos

class Complete(review.MeasuredMesh):
    def reset(self,a,b):
        super().reset(a,b);shape=(b-a,2);self.extra={}
        for k in ['arc90','reverse90','steel90','mount90','missing_steel_points','missing_shoe_points']:
            self.extra[k]=np.full(shape,np.nan,'f4')
        if hasattr(self,'original_boot'):
            for k in ['new_boot90','new_boot_missing_points']:self.extra[k]=np.full(shape,np.nan,'f4')
        for k in ['outside','full_iou']:self.extra[k]=np.full(b-a,np.nan,'f4')
    def masks(self,ii):
        masks=super().masks(ii)
        for i,m in zip(ii,masks):
            k=i-self.a
            if self.active[i]:
                x,y,r,b=self.box[i];seg=cv2.resize(self.fg[i].astype('u1'),(r-x,b-y),interpolation=cv2.INTER_NEAREST).astype(bool)
                mdl=m[y:b,x:r]>0;nbody=np.count_nonzero(m)
                outside=nbody-mdl.sum();self.extra['outside'][k]=outside/max(1,nbody)
                self.extra['full_iou'][k]=(seg&mdl).sum()/max(1,(seg|mdl).sum()+outside)
            for f in range(2):
                # One original foot can be partly hidden even when the other foot is clear.
                contour=self.region[i,f][self.use[i,f]]
                orig=self.steel[i,f];orig=orig[np.isfinite(orig).all(1)]
                for pts,zone,metric,miss in [(contour,(m==2+f)|(m==4+f),'arc90','missing_shoe_points'),
                         (orig,m==4+f,'steel90','missing_steel_points'),
                         (self.mount[i,f] if self.hasmount[i,f] else [],m==4+f,'mount90',None)]:
                    if len(pts)<(8 if metric=='arc90' else 1):continue
                    paths,_=cv2.findContours(zone.astype('u1'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
                    if miss:self.extra[miss][k,f]=0 if paths else len(pts)
                    if not paths:continue
                    uv=np.concatenate(paths)[:,0];dist=cKDTree(uv).query(pts)[0]
                    self.extra[metric][k,f]=np.percentile(dist,90)
                    if metric=='arc90' and len(contour)>=65 and not self.partial[i,f]:
                        closed=np.zeros(m.shape,'u1')
                        cv2.polylines(closed,[np.rint(contour).astype('int32')],True,1,1)
                        yy,xx=np.where(closed);inv=cKDTree(np.stack([xx,yy],1)).query(uv)[0]
                        self.extra['reverse90'][k,f]=np.percentile(inv,90)
                if hasattr(self,'original_boot'):
                    source=self.original_boot[i,f,self.boot_usable[i,f]]
                    if len(source)<8:continue
                    mask=(m==2+f)|(m==4+f)
                    paths,_=cv2.findContours(mask.astype('u1'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
                    self.extra['new_boot_missing_points'][k,f]=0 if paths else len(source)
                    if paths:
                        dist=cKDTree(np.concatenate(paths)[:,0]).query(source)[0]
                        self.extra['new_boot90'][k,f]=np.percentile(dist,90)
        return masks

def initialise(key,name):
    review.initialise(key,name);m=review.renderer.model
    m.__class__=Complete
    with np.load(ROOT/'mount_observations.npz') as z:m.mount=z['runner'];m.hasmount=z['use']
    with np.load(OBS/'shoe_occlusion_source.npz') as z:m.partial=z['partial_boundary']|(z['source_pair_overlap'][:,None]>.1)
    if name in ('reviewed_skates','visible_motion','optical_skates','contact_skates','seated_skates','mounted_final','programme_motion','reviewed_motion','skater_motion'):
        with np.load(ROOT/'original_boot_envelopes.npz') as z:m.original_boot=z['contour'];m.boot_usable=z['usable_points']
def run_segment(span):
    renderer=review.renderer;a,b=span;p=renderer.folder/f'{a:05}_{b:05}.mp4'
    if p.exists():
        metrics=p.with_suffix('.npz')
        if metrics.exists():
            with np.load(metrics) as z:
                if 'full_iou' in z:return str(p)
            metrics.replace(p.with_suffix('.incomplete.npz'))
        p.replace(p.with_suffix('.incomplete.mp4'))
    name=review.measured_segment(span);m=renderer.model
    dest=Path(name).with_suffix('.npz');np.savez_compressed(dest,arc=m.arc,steel=m.metal,iou=m.iou,**m.extra)
    return name
def prepare_segments(name):
    d=WORK/name
    with np.load(d/'modes.npz') as z:n=len(z['pts'])
    key=digest(d/'candidate.npz');spans=[(a,min(a+224,n)) for a in range(0,n,224)]
    with ProcessPoolExecutor(max_workers=3,initializer=initialise,initargs=(key,name)) as pool:
        for j,p in enumerate(pool.map(run_segment,spans)):print('native material/body audit',j+1,len(spans),p,flush=True)
def run(name):
    videos(name,prepare_segments=prepare_segments)
if __name__=='__main__':run(sys.argv[1])
