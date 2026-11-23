"""Native 3F examples and a nine-shot montage using exactly the same original crop in each column."""
import sys,numpy as np
from PIL import Image,ImageDraw,ImageFont
from joint_review import Model,SourceVideo,meta,paint,fit_tile,bounds,nine
from runner_image_review import WORK,ROOT,OLD,read_json
def run(name):
    ref=Model(WORK/name);prior=Model(OLD);reader=SourceVideo(meta['source']['path'],(1,12800))
    pts=ref.ref.p['pts'];by={r['pts']:r for r in meta['clips']['3F']['source_frames']}
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19)
    stamps=[48.08,48.10,48.14,48.18,48.72,48.76,48.78,48.80,48.82]
    grid=Image.new('RGB',(1170,len(stamps)*173),(22,30,36));draw=ImageDraw.Draw(grid)
    for j,t in enumerate(stamps):
        k=int(round(t*12800));i=np.searchsorted(pts,k);assert pts[i]==k
        mask=ref.masks([i])[0];old=prior.masks([i])[0];im=reader.read(k);box=by[k]['foot_crop'];row=j*173
        for c,(title,image) in enumerate([('原片',im),('前版回投',paint(im,old)),('当前回投',paint(im,mask))]):
            x=390*c;draw.text((x+6,row+2),f'{t:.3f} 秒  {title}',font=font)
            grid.paste(fit_tile(Image.fromarray(image),box,(386,145)),(x+2,row+28))
    grid.save(ROOT/(name+'_3F.jpg'),quality=96,subsampling=0)
    reader.close()
    if (WORK/('whole_rasters_'+name+'.npz')).exists():nine(name)
if __name__=='__main__':run(sys.argv[1])
