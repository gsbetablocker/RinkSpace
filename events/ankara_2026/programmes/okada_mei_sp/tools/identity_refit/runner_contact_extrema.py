"""Locate the actual frames at which an articulated contact correction changes a boot."""
import sys,numpy as np
from runner_leg_contact import BladeTrajectory,WORK,ROOT,OBS,read_json,write,support,leg_geometry
def run(name,base):
    a=BladeTrajectory(WORK/base/'trajectory.npz');b=BladeTrajectory(WORK/name/'trajectory.npz')
    with np.load(WORK/name/'modes.npz') as z:src=z['pts']/12800;cond=z['conditional_foot'];exc=z['excluded']
    with np.load(OBS/'shoe_occlusion_source.npz') as z:shots=z['shot_ids']
    t=np.arange(round(src[0]*800),round(src[-1]*800)+1)/800
    data=[]
    for s in np.array_split(t,(len(t)+799)//800):
        old=a(s);new=b(s);w,valid,_=support(s,src,cond,shots,exc)
        delta=(new['origin_m']-old['origin_m'])*100
        height=new['lowest_steel_m'][:,:,2]*100
        data.extend(np.stack([np.linalg.norm(delta[:,:,:2],axis=-1),height,old['lowest_steel_m'][:,:,2]*100,w,*np.moveaxis(delta,-1,0)],axis=-1))
    data=np.array(data);result={}
    for key,k in [('transverse_displacement',0),('support_height',1)]:
        g=abs(data[:,:,k]).copy()
        if k==1:g[data[:,:,3]<1.-1e-8]=0
        peaks=[]
        for j in range(12):
            i,f=np.unravel_index(g.argmax(),g.shape);peaks.append([float(t[i]),int(f),data[i,f].round(6).tolist()]);g[max(0,i-32):i+33]=0
        result[key]=peaks
    write(ROOT/(name+'_extrema.json'),result);print(result,flush=True)
if __name__=='__main__':run(*sys.argv[1:3])
