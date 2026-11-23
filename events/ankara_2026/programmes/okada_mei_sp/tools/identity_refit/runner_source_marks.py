"""Pixel measurements made on source-only cards before looking at the new reprojection."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from runner_image_review import ROOT,read_json,write
from rinkspace.viewer3d.source import SourceVideo

# Coordinates on the card rulers. Values become original pixel coordinates below.
# Only the indicated arc is a measurement; neither hidden endpoint is extrapolated.
MARKS={
    '1-1':([(32,72),(42,73),(54,72),(64,69),(74,66)],'刀架下面的灰色弧，右端高起'),
    '1-2':([(32,73),(42,73),(53,72),(63,69),(74,65)],'鞋底黑线下方的独立钢条'),
    '1-3':([(40,73),(45,72),(51,69),(57,66),(63,63)],'前半段可见，向画面右侧上斜'),
    '1-6':([(32,76),(37,76),(42,75)],'前段钢带；后段与影子混合'),
    '1-7':([(32,78),(38,79),(44,79),(49,78)],'鞋底黑线下方的前半段钢带；后段与影子混合'),
    '1-8':([(41,73),(48,73),(54,71),(60,67),(67,65)],'两根刀架下方可见的钢条'),
    '2-3':([(19,71),(29,71),(42,71),(55,71),(65,70),(73,68)],'右刀后端、立柱下缘至前段的钢带'),
    '2-4':([(42,73),(47,73),(54,71),(60,69)],'两根立柱以下的下缘'),
    '2-6':([(26,67),(29,69.5),(38,72.5),(48,73.5),(61,73.5),(75,73.5)],'可见弯曲前端、支架间直段及伸出后跟的刀尾'),
    '2-7':([(43,62),(51,60),(60,58),(71,54),(80,51)],'反光钢刃的下缘，沿亮钢条读取'),
    '3-1':([(22,62),(26,65),(34,68),(45,69),(54,70)],'近侧鞋下方较低的弧；另一只鞋在左上'),
    '3-3':([(53,73),(56,68),(61,62),(66,56),(68,52)],'斜刃外侧下边界'),
    '3-7':([(38,59),(43,63),(48,66),(53,69),(57,71)],'画面中间白鞋下的倾斜钢带'),
}
def build():
    cards=read_json(ROOT/'raw_cards.json');cfg=read_json(ROOT/'image_method.json')
    vid=SourceVideo(cfg['source'],(1,12800));ledger=[]
    for c in cards:
        key=c['id']
        if key not in MARKS:continue
        xy,note=MARKS[key];box=np.array(c['box']);coord=box[:2]+np.array(xy)/100*(box[2:]-box[:2])
        ledger.append(dict(**c,source_uv=coord.round(2).tolist(),description=note,
            role=('source-only readout withheld from fitting' if c['test'] else
                  'source-only development reading subsequently used for material refinement'),edge='visible lower band'))
    write(ROOT/'source_marks.json',ledger)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19);small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',15)
    def make(keys,target):
        width,height=446,253;panel=Image.new('RGB',(920,len(keys)*(height+50)+9),(20,29,35));draw=ImageDraw.Draw(panel)
        for j,key in enumerate(keys):
            row=next(c for c in ledger if c['id']==key);box=row['box'];y=j*(height+50)
            raw=Image.fromarray(vid.read(row['pts'])).crop(tuple(box)).resize((width,height),Image.Resampling.LANCZOS)
            draw.text((8,y+4),f"{row['seconds']:.3f} 秒 · 原片",font=font)
            draw.text((468,y+4),'同一曝光 · 青线沿可辨钢刃',font=font)
            panel.paste(raw,(8,y+34));panel.paste(raw,(467,y+34))
            pts=[(467+round(x*width/100),y+34+round(v*height/100)) for x,v in MARKS[key][0]]
            draw.line(pts,fill=(0,242,212),width=2)
            draw.text((8,y+height+34),row['description'],font=small,fill=(215,224,228))
        panel.save(ROOT/target)
    make(['2-6','1-8','1-7'],'what_is_the_blade.png')
    make(['1-1','1-2','1-3','2-3','2-4','2-7','3-1','3-3','3-7'],'source_material_gallery.jpg')
    vid.close()
if __name__=='__main__':build()
