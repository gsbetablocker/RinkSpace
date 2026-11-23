"""Freeze contiguous native crops for source-only measurements on a separate readout."""
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from runner_image_review import ROOT,WORK,OBS,read_json,write,digest
from rinkspace.viewer3d.source import SourceVideo
def run(confirm=False,final=False,verify=False):
    with np.load(OBS/'shoe_occlusion_source.npz') as z:
        pts=z['source_pts'];shot=z['shot_ids'];reg=z['region'];valid=z['boundary_valid']&np.isfinite(reg).all(-1)
        visible=z['visible']&(z['role']==1)&(z['source_pair_overlap'][:,None]<.10)
    with np.errstate(all='ignore'):
        x=np.where(valid,reg[...,0],np.nan);span=np.nanmax(x,axis=-1)-np.nanmin(x,axis=-1)
    config=read_json(ROOT/'image_method.json');reader=SourceVideo(config['source'],(1,12800))
    forbidden=np.zeros(len(pts),bool);t=pts/12800
    for a,b in read_json(ROOT/'cold_method.json')['ranges']+read_json(WORK/'protocol.json')['test_s']+read_json(WORK/'named_method.json')['windows']+config['additional_test']:
        forbidden|=(t>a-.3)&(t<b+.3)
    for row in read_json(ROOT/'raw_cards.json'):forbidden|=abs(t-row['seconds'])<.32
    base_forbidden=np.zeros_like(forbidden)
    for row in read_json(ROOT/'raw_cards.json'):base_forbidden|=abs(t-row['seconds'])<.10
    if confirm:
        for row in read_json(ROOT/'fresh_cards.json')['rows']:
            base_forbidden|=abs(t-row['seconds'])<.18
        forbidden|=base_forbidden
    if final:
        for row in read_json(ROOT/'confirm_cards.json')['rows']:
            base_forbidden|=abs(t-row['seconds'])<.32
        forbidden|=base_forbidden
    if verify:
        for row in read_json(ROOT/'sealed_cards.json')['rows']:base_forbidden|=abs(t-row['seconds'])<.32
        forbidden|=base_forbidden
    prefix='witness_' if verify else 'sealed_' if final else 'confirm_' if confirm else 'check_'
    rows=[];font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',13)
    for j,s in enumerate(np.unique(shot)):
        ii=np.where(shot==s)[0];target=np.quantile(ii,.455 if verify else .22 if final else .84 if confirm else .34);choices=[]
        for i in ii[3:-3]:
            ix=np.arange(i-1,i+2)
            for f in range(2):
                if not forbidden[ix].any() and np.all(visible[ix,f]&(span[ix,f]>=24)):
                    choices.append((abs(target-i),-min(span[ix,f]),f,i))
        if not choices and confirm:
            for i in ii[2:-2]:
                ix=np.arange(i-1,i+2)
                for f in range(2):
                    if not base_forbidden[ix].any() and np.all(visible[ix,f]&(span[ix,f]>=12)):
                        choices.append((abs(target-i),-min(span[ix,f]),f,i))
        if not choices:continue
        _,_,f,i=min(choices)
        page=Image.new('RGB',(960,238),(20,29,35));d=ImageDraw.Draw(page)
        for k,idx in enumerate(range(i-1,i+2)):
            q=reg[idx,f][valid[idx,f]];lo,hi=q.min(0),q.max(0);center=(lo+hi)/2
            w=max(45,np.ptp(q[:,0])*1.5,np.ptp(q[:,1])*1.95);center[1]+=.065*w
            half=np.array([w,.65*w])*.5;box=np.rint(np.r_[center-half,center+half]).astype(int)
            x0=k*320;image=Image.fromarray(reader.read(int(pts[idx]))).crop(tuple(box)).resize((320,208),Image.Resampling.LANCZOS)
            page.paste(image,(x0,25));d.text((x0+4,2),f'{s} / {t[idx]:.3f} s  '+['左','右'][f],font=font)
            for tx in range(10,100,10):d.line((x0+tx*3.2,25,x0+tx*3.2,30),fill=(10,200,180),width=1)
            rows.append(dict(id=f'{j+1}-{k+1}',pts=int(pts[idx]),seconds=t[idx],foot=int(f),box=box.tolist(),shot=str(s)))
        page.save(ROOT/(prefix+str(j+1)+'.png'))
    reader.close()
    write(ROOT/('witness_cards.json' if verify else 'sealed_cards.json' if final else 'confirm_cards.json' if confirm else 'fresh_cards.json'),dict(method=digest(__file__),solver=digest(__file__.replace('runner_fresh_cards','runner_glide_constraint' if verify else 'runner_paired_material' if final else 'runner_separated_fit' if confirm else 'runner_direction_fit')),rows=rows,role='Source tracker visibility and width used to select windows. Source readout is separate from automatic images available to reconstruct the motion.'))
if __name__=='__main__':
    import sys
    run(any(v in sys.argv for v in ('--confirm','--final','--verify')),any(v in sys.argv for v in ('--final','--verify')),'--verify' in sys.argv)
