"""Programme-bound native source observations and precommitted continuous review blocks."""
from pathlib import Path
import os,sys,json,hashlib
import numpy as np
import cv2,av
from scipy.ndimage import gaussian_filter1d

PROJECT=Path(__file__).resolve().parents[6]
DATA=Path(os.environ.get('RINKSPACE_DATA', 'D:/CodexData/RinkSpace_Data'))
PROGRAM=DATA/'events/ankara_2026/programmes/okada_mei_sp'
WORK=PROGRAM/'joint_motion_1121'
BASE=PROGRAM/'jump_blades_1120'
PREVIOUS=PROGRAM/'blade_contours_1121'
OBS=DATA/'runs/body_s01_20261029/structure_camera_1108/audit_af48_1113/source_motion_1115/input'
for folder in [PROJECT,PROJECT/'src',PROGRAM/'jump_contact_1120']:
    sys.path.insert(0,str(folder))

def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def write(path,data):
    p=Path(path);q=p.with_suffix('.pending'+p.suffix)
    q.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8');q.replace(p)

def protocol():
    # Fixed by shot clocks and named action classes, without looking at new scores.
    regions=[(32.42,32.66),(52.22,52.50),(57.04,57.26),(65.06,65.32),
             (89.92,90.20),(106.10,106.34),(127.44,127.70),(138.36,138.62),
             (162.54,162.82),(48.48,48.62),(49.76,49.90),(77.90,78.04),(117.46,117.60)]
    obj=dict(test_s=regions,guard_s=.10,source_time_base=[1,12800],
             selection='Fixed before this fit, by shot clock and the four jump flight interiors. All scored rows and the adjacent guard removed from blind fit; native pose controls with intersecting temporal support reinitialised from exterior controls.',
             metrics=['all admitted original body joints','visible same-foot shoe arc distance','blade profile where separately visible','boot opening','grip distance','gliding speed across blade','airborne COM and angular momentum'],
             limits='Shared previously calibrated camera, human shape and outer motion history. Same original single programme. Not a new camera/athlete or a previously unseen broadcast.',
             method='Freeze full method before blind readout. Fit a separate full-data delivery using identical settings. Raw-data fit residuals and withheld predictions stay separate.')
    path=WORK/'protocol.json'
    if path.exists():
        assert json.loads(path.read_text('utf8'))==json.loads(json.dumps(obj))
    else:write(path,obj)
    return obj

def partition(times,protocol):
    hold=np.zeros(len(times),bool);guard=hold.copy()
    for a,b in protocol['test_s']:
        hold|=(times>=a-1e-8)&(times<=b+1e-8)
        guard|=(times>=a-protocol['guard_s']-1e-8)&(times<=b+protocol['guard_s']+1e-8)
    return hold,guard

def steel_band(gray,polygon,cuff):
    """Side views only. Trace two separate image bands along a single physical source instance."""
    lo=polygon.min(0);hi=polygon.max(0);span=hi-lo
    if span[0]<32 or span[0]<span[1]*.70 or (np.isfinite(cuff).all() and cuff[1]>lo[1]+span[1]*.64):return
    xs=lo[0]+span[0]*np.linspace(.15,.85,7);margin=max(5,span[1]*.20)
    y0=max(1,int(lo[1]+span[1]*.36));y1=min(1078,int(hi[1]+margin))
    if y1-y0<15 or xs.min()<3 or xs.max()>1916:return
    xx=np.rint(xs).astype(int);yy=np.arange(y0,y1);v=gray[yy[:,None,None],xx[None,:,None]+np.arange(-1,2)].mean(2)
    v=gaussian_filter1d(v,.85,axis=0);gg=np.gradient(v,axis=0);centers=np.flatnonzero(yy>=lo[1]+span[1]*.58)
    candidates=[]
    # One ribbon needs a sole and a separate runner with brighter posts/gap between.
    for j in range(7):
        peaks=np.where((v[1:-1,j]<=v[:-2,j])&(v[1:-1,j]<v[2:,j]))[0]+1
        opts=[]
        for ai,bi in zip(peaks[:-1],peaks[1:]):
            if bi not in centers or not max(3,span[0]*.043)<bi-ai<min(32,span[0]*.29) or bi+4>=len(v):continue
            gap=v[ai:bi+1,j].max()-max(v[ai,j],v[bi,j])
            outer=np.mean(v[bi+2:bi+5,j])-v[bi,j]
            if gap<3.8 or outer<3.5:continue
            end=bi+np.argmax(gg[bi:bi+5,j])
            opts.append((yy[end],min(22,gap)+min(22,outer)))
        candidates.append(opts)
    lines=[]
    for j in (1,3,5):
        for anchor,_ in candidates[j]:
            for slope in np.arange(-.7,.71,.1):
                pred=anchor+slope*(xs-xs[j]);pts=[];strength=[]
                for x,y,choices in zip(xs,pred,candidates):
                    q=[(s-abs(a-y),a) for a,s in choices if abs(a-y)<=max(2.5,span[0]*.035)]
                    if q:
                        sc,a=max(q);pts.append([x,a]);strength.append(sc)
                if len(pts)>=4 and np.ptp(np.array(pts)[:,0])>=span[0]*.43:
                    lines.append((sum(strength),pts))
    if not lines:return
    score,points=max(lines,key=lambda item:item[0])
    if score/len(points)<11:return
    points=np.asarray(points);fit=np.polyfit(points[:,0]-xs.mean(),points[:,1],1)
    normal=np.array([-fit[0],1]);normal/=np.linalg.norm(normal)
    result=np.full((7,2),np.nan)
    for x,y in points:result[np.argmin(abs(xs-x))]=[x,y]
    return result,normal

def prepare():
    WORK.mkdir(exist_ok=True);protocol()
    tracefile=WORK/'source_steel.npz'
    if tracefile.exists():return
    z=np.load(OBS/'shoe_occlusion_source.npz');pts=z['source_pts'];poly=z['region'];valid=z['visible']&(z['role']==1)&(z['source_pair_overlap'][:,None]<.15)
    cuffs=np.load(PROGRAM/'flip_feet_1121/rgb_cuffs.npz');np.testing.assert_array_equal(cuffs['pts'],pts);cuff=cuffs['uv']
    native=json.loads((PROGRAM/'jump_contact_1120/jump_reprojection/projection.json').read_text('utf8'))['source']
    steel=np.full((len(pts),2,7,2),np.nan,'f4');normal=np.zeros((len(pts),2,2),'f4');cv2.setNumThreads(1)
    with av.open(native['path']) as media:
        stream=media.streams.video[0];media.seek(int(pts[0]),stream=stream);i=0
        for frame in media.decode(stream):
            if frame.pts<pts[0]:continue
            if i==len(pts):break
            assert frame.pts==pts[i]
            if valid[i].any():
                gray=frame.to_ndarray(format='gray')
                for f in np.flatnonzero(valid[i]):
                    contour=poly[i,f]
                    if not np.isfinite(contour).all():continue
                    out=steel_band(gray,contour,cuff[i,f])
                    if out:steel[i,f],normal[i,f]=out
            i+=1
    assert i==len(pts)
    np.savez_compressed(tracefile,pts=pts,uv=steel,normal=normal,source_sha256=native['sha256'])
    print('source-first steel',np.isfinite(steel[...,0]).sum(),flush=True)
if __name__=='__main__':prepare()
