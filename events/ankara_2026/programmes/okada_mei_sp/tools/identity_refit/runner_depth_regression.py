"""Exercise ownership and millimetre-scale occlusion using the same renderer as the source overlays."""
from pathlib import Path
import numpy as np
from runner_image_review import ROOT,write
from whole_camera_overlay import DepthMask
def run():
    from joint_evidence import DATA
    q=np.array([[0,1,2]],'i4')
    r=[DepthMask([q,q,q[:0],q[:0],q[:0]],[3,3,0,0,0],DATA/'runtime_tools/results3d/Lib/site-packages') for _ in range(2)]
    xy=np.array([[800.,500.],[1000.,500.],[900.,700.]])
    counts=0
    for z in [8.,25.,50.,100.]:
        for distance in [.001,.005,.025]:
            for j,renderer in enumerate(r):
                points=np.c_[np.tile(xy,(2,1)),np.repeat([z,z-distance] if j==0 else [z-distance,z],3)]
                assert renderer.render(points)[570,900]==(2 if j==0 else 1)
                counts+=1
    write(ROOT/'depth_regression.json',dict(cases=counts,distances_m=[.001,.005,.025],scene_depth_m=[8,25,50,100],all_correct=True))
    print(counts,'correct occlusion tests')
if __name__=='__main__':run()
