"""Independent native-image readouts on three consecutive exposures in each selected shot."""
import sys,numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
from scipy.spatial import cKDTree
from runner_image_review import ROOT,WORK,OLD,read_json,write,digest
from joint_review import Model,paint,SourceVideo
from joint_validation import stat
# Measured on 320 x 238 cards with the photograph beginning at row 25.
# Where the steel fades into ice an outsole or the visible tip is scored separately.
TRACES={
1:('steel',[(65,179),(98,183),(143,186),(185,189),(222,190),(247,181)],[(67,176),(100,181),(144,184),(187,189),(226,188),(248,179)],[(68,178),(103,182),(147,186),(193,190),(230,189),(245,183)]),
2:('sole',[(123,166),(140,165),(156,161),(174,156)],[(115,160),(135,158),(153,154),(168,150)],[(111,166),(130,164),(151,160),(170,154)]),
4:('steel',[(35,211),(72,216),(122,217),(166,217),(216,216),(244,211)],[(36,211),(74,215),(125,217),(172,217),(220,215)],[(38,211),(81,217),(133,218),(173,219),(223,216)]),
5:('steel',[(140,189),(149,188),(163,184)],[(129,189),(145,188),(160,184),(178,183)],[(118,188),(138,190),(160,188),(187,183)]),
6:('steel',[(104,192),(111,185),(120,177),(130,168)],[(104,192),(113,183),(124,174),(133,164)],[(99,191),(107,184),(118,174),(129,164)]),
7:('tip',[(111,188)],[(109,189)],[(108,187)]),
8:('sole',[(105,184),(122,184),(146,184),(166,183)],[(92,188),(114,188),(144,187),(165,185)],[(85,187),(114,186),(139,185),(159,184)]),
9:('steel',[(83,187),(104,189),(133,186),(155,182),(185,181)],[(94,189),(119,190),(144,187),(176,181),(204,176),(247,175)],[(93,186),(115,188),(139,185),(169,179),(200,174),(225,171)])}

CONFIRM={
1:('sole',[(91,168),(115,168),(139,167),(154,164)],[(88,164),(109,164),(135,165),(150,161)],[(85,162),(105,163),(127,164),(145,160)]),
2:('sole',[(59,181),(88,184),(116,187),(143,187),(167,181)],[(62,180),(91,183),(117,185),(147,185),(173,178)],[(60,182),(88,184),(119,186),(149,185),(169,180)]),
3:('steel',[(104,184),(126,186),(150,188),(175,189),(198,187),(211,180)],[(106,183),(129,186),(153,187),(177,187),(197,185),(210,179)],[(106,184),(131,187),(153,189),(182,188),(200,186),(211,180)]),
4:('sole',[(111,179),(127,182),(148,184),(167,185)],[(119,187),(133,190),(147,190),(166,185)],[(128,185),(142,187),(156,187)]),
5:('steel',[(90,166),(115,175),(146,181),(176,187),(208,191),(221,186)],[(91,166),(117,175),(146,181),(175,187),(209,190),(221,184)],[(92,169),(117,177),(149,182),(177,188),(208,190),(222,185)]),
6:('steel',[(61,187),(96,188),(131,188),(168,189),(212,189),(251,187)],[(80,187),(104,188),(139,188),(171,189),(207,189),(241,186)],[(83,192),(113,192),(143,192),(174,192),(208,191),(240,188)]),
7:('steel',[(90,175),(114,178),(138,183),(164,188),(191,189)],[(78,175),(104,178),(131,182),(158,186),(191,186)],[(76,182),(103,183),(131,188),(161,191),(187,193)]),
8:('sole',[(114,171),(122,176),(139,180),(157,182)],[(113,169),(124,174),(139,177),(153,177)],[(113,168),(124,173),(137,175),(150,175)]),
9:('steel',[(115,176),(141,181),(165,187),(197,189),(233,190),(248,185)],[(102,176),(132,182),(162,188),(194,189),(225,189),(246,185)],[(64,180),(105,182),(137,185),(171,188),(209,190),(244,184)])}

SEALED={
1:('steel',[(60,177),(91,181),(124,185),(153,188),(178,189)],[(63,176),(95,181),(124,186),(153,188)],[(64,174),(87,179),(120,184),(149,188)]),
2:('sole',[(165,153),(185,154),(209,154),(238,151)],[(173,156),(194,156),(222,156),(241,154)],[(167,151),(191,151),(216,151),(237,149)]),
3:('sole',[(105,180),(131,182),(154,185),(172,185)],[(112,184),(136,184),(158,187),(177,187)],[(122,166),(142,165),(158,168),(173,168)]),
4:('steel',[(72,163),(95,168),(126,175),(157,181),(179,185),(200,186)],[(79,170),(107,176),(138,182),(170,188),(200,188)],[(76,181),(108,182),(138,186),(166,189),(202,188)]),
5:('steel',[(143,173),(163,179),(187,186),(208,188),(226,189)],[(137,171),(162,180),(190,187),(211,189),(230,189)],[(119,172),(148,180),(179,188),(198,195),(226,196),(239,194)]),
6:('steel',[(78,187),(108,189),(143,190),(171,190),(201,188),(217,182)],[(91,186),(115,188),(143,189),(168,188),(191,187),(205,183)],[(88,185),(114,188),(143,190),(168,189),(193,188),(206,184)]),
7:('steel',[(192,63),(197,94),(204,128),(209,159),(209,188)],[(199,67),(207,98),(212,126),(215,159),(214,188)],[(201,66),(208,97),(212,124),(210,156),(205,188)]),
8:('tip',[(255,142)],[(262,142)],[(259,142)]),
9:('sole',[(75,155),(95,155),(118,156),(139,158),(156,154)],[(76,155),(97,155),(119,157),(144,157),(162,151)],[(63,176),(85,175),(112,176),(136,177),(151,174)])}

WITNESS={
1:('steel',[(182,174),(206,175),(229,174),(252,174),(261,173)],[(183,178),(209,179),(237,179),(258,178),(270,178)],[(172,181),(198,183),(225,185),(251,184),(262,183)]),
2:('steel',[(152,174),(173,180),(199,185),(220,188),(234,187)],[(149,174),(173,180),(194,184),(219,187),(235,187)],[(149,173),(174,179),(200,186),(227,187),(243,186)]),
3:('unresolved',[],[],[]),
4:('steel',[(108,192),(138,191),(165,189),(191,186),(218,181),(235,174)],[(109,210),(134,209),(165,206),(196,202),(228,198),(251,187)],[(122,189),(143,187),(172,182),(204,176),(227,168),(239,160)]),
5:('steel',[(147,176),(155,181),(164,185),(174,190),(180,190)],[(146,177),(160,182),(174,186),(185,189),(194,190)],[(132,167),(153,178),(173,183),(190,188),(209,190)]),
6:('steel',[(91,173),(108,179),(137,183),(162,186),(191,186),(219,186)],[(91,177),(110,182),(136,185),(165,188),(196,187),(221,189)],[(92,176),(111,182),(142,186),(168,187),(198,187),(222,189)]),
7:('sole',[(88,166),(108,168),(128,169),(141,169)],[(82,164),(102,166),(120,166),(137,165)],[(91,158),(104,159),(119,160),(138,161)]),
8:('sole',[(163,160),(176,163),(194,162),(213,160),(233,159)],[(162,159),(178,163),(197,162),(219,160),(240,158)],[(161,159),(178,163),(198,163),(221,160),(239,158)]),
9:('steel',[(75,183),(102,187),(134,188),(160,188),(192,187),(222,185),(234,182)],[(79,184),(111,187),(139,189),(173,188),(201,186),(229,184)],[(115,186),(138,190),(160,189),(178,187),(198,186),(213,182)])}

def run(name,role='development'):
    confirm=role in ('confirm','sealed','witness')
    traces=WITNESS if role=='witness' else SEALED if role=='sealed' else CONFIRM if confirm else TRACES
    tag=role if confirm else 'fresh'
    cfg=read_json(ROOT/(tag+'_cards.json'));models=[Model(OLD),Model(WORK/name)];pts=models[-1].ref.p['pts']
    stem=name+'_'+tag
    src=SourceVideo(read_json(ROOT/'image_method.json')['source'],(1,12800));font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',15)
    out=[];card=Image.new('RGB',(960,len(traces)*186),(22,30,34));draw=ImageDraw.Draw(card)
    for c in cfg['rows']:
        j,k=map(int,c['id'].split('-'));kind=traces[j][0];f=c['foot'];box=np.array(c['box'])
        raw=src.read(c['pts']);xy=(np.asarray(traces[j][k],float).reshape(-1,2)-[0,25])/[320,208]*(box[2:]-box[:2])+box[:2]
        i=np.searchsorted(pts,c['pts']);masks=[m.masks([i])[0] for m in models];metrics={}
        for model,mask in zip(['previous','current'],masks):
            paths,_=cv2.findContours((mask==(f+(2 if kind=='sole' else 4))).astype('u1'),cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
            dist=cKDTree(np.concatenate(paths)[:,0]).query(xy)[0] if paths and len(xy) else None
            metrics[model]=dict(points=len(xy),nearest_px=dist.tolist() if dist is not None else [],missing=not bool(paths))
            if kind=='steel' and len(xy)>1:
                tangent=np.gradient(xy,axis=0);tangent/=np.maximum(1.e-5,np.linalg.norm(tangent,axis=1,keepdims=True))
                normal=tangent[:,::-1]*[-1,1];center=(box[:2]+box[2:])/2
                normal*=np.where(((xy-center)*normal).sum(-1,keepdims=True)>=0,1.,-1.)
                signed=[None]*len(xy)
                if paths:
                    delta=np.concatenate(paths)[:,0][None]-xy[:,None]
                    along=(delta*tangent[:,None]).sum(2);across=(delta*normal[:,None]).sum(2)
                    ends=np.max(np.where(abs(along)<=1.25,across,-np.inf),axis=1)
                    signed=[float(v) if np.isfinite(v) else None for v in ends]
                metrics[model]['outer_normal_px']=signed
        out.append(dict(**c,kind=kind,source_uv=xy.tolist(),**metrics))
        if k==2:
            y=list(traces).index(j)*186;raw_line=raw.copy()
            if len(xy)>1:cv2.polylines(raw_line,[np.rint(xy).astype('i4')],False,(10,239,208),1,cv2.LINE_AA)
            elif len(xy):cv2.circle(raw_line,tuple(np.rint(xy[0]).astype(int)),2,(10,239,208),1)
            for ix,item in enumerate([raw,raw_line,paint(raw,masks[-1])]):
                tile=Image.fromarray(item).crop(tuple(box)).resize((315,156),Image.Resampling.LANCZOS)
                x=ix*320;draw.text((x+5,y),f"{c['seconds']:.3f} s  "+['原片',{'steel':'钢刃读线','sole':'鞋底读线','tip':'可辨刀尖','unresolved':'靶脚被遮，这一段无独立读线'}[kind],'当帧回投'][ix],font=font)
                card.paste(tile,(x,y+24))
    src.close();card.save(ROOT/(stem+'_cards.jpg'),quality=96,subsampling=0)
    summary={kind:{key:stat([v for r in out if r['kind']==kind for v in r[key]['nearest_px']]) for key in ['previous','current']} for kind in ['steel','sole','tip']}
    summary['outer_steel']={}
    for key in ['previous','current']:
        values=[v for r in out if r['kind']=='steel' for v in r[key]['outer_normal_px']]
        summary['outer_steel'][key]=dict(error_px=stat([abs(v) for v in values if v is not None]),covered=sum(v is not None for v in values),total=len(values))
    write(ROOT/(stem+'_readings.json'),dict(candidate=digest(WORK/name/'candidate.npz'),rows=out,summary=summary,
        role=('source readouts reserved after algorithm freeze' if role=='witness' or (role=='sealed' and name=='reviewed_skates') or (role=='confirm' and name=='whole_skates') else 'development or prior confirmation comparison; retained for regression'),
        interpretation='Native pixels. Automatic image observations available. Tip score is proximity to visible steel. Repeated frames of the same physical feature are correlated.'))
    print(summary,flush=True)
if __name__=='__main__':run(*sys.argv[1:])
