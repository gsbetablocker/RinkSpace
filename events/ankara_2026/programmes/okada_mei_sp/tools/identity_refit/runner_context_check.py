"""Verify native comparison renders against independently rendered single-model frames."""
import sys,hashlib,numpy as np
from runner_image_review import ROOT,WORK,OLD,write,read_json
from joint_review import Model
def run(order,name):
    folders={'old':OLD,'new':WORK/name};models={k:Model(folders[k]) for k in order.split(',')}
    pts=next(iter(models.values())).ref.p['pts']
    result={k:[] for k in models}
    for t in [48.08,48.10,48.14,48.18,48.78,63.66,160.68]:
        i=np.searchsorted(pts,round(t*12800))
        for k,m in models.items():
            mask=m.masks([i])[0]
            result[k].append(hashlib.sha256(mask.tobytes()).hexdigest())
    write(ROOT/('raster_context_'+order.replace(',','_')+'.json'),result)
    print(order,[v[3][:12] for v in result.values()],flush=True)
if __name__=='__main__':run(*sys.argv[1:])
