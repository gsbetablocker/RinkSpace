"""Native pixels and projected 3-D material paths in a self-contained local viewer."""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
from html import escape
from pathlib import Path
import hashlib
import json

import cv2
import numpy as np

from . import ptz_circle_views as cv, ptz_line_controls as lc, ptz_line_report as rt, ptz_line_replay as lr
from .ptz_audit import save_json
from .ptz_geometry import field
from .ptz_inputs import digest, read, require
from .ptz_quality_page import original
from .ptz_replay import arrays
from .ptz_signals import source_time
from ..storage import AssetStore


def projected(f,c,j,*,rail=None,metres=None):
    """Draw at real pixel centres. Split invalid spans instead of connecting through them."""
    groups=defaultdict(list)
    keys=list(f.paths)
    points=[]
    for key in keys:
        p=f.paths[key]
        points.append(f.exact(key,np.linspace(0.,1.,1025)) if p["kind"]==0 else f.table(key)[1])
    labels=[f.paths[k]["label"] for k in keys]
    if rail is not None:
        from .ptz_rail_profiles import height_at, rails
        s=np.arange(0.,f.period*metres,.04)
        height=height_at(rail,s)
        y=f.at(f.keys[rails(f)[1]],s/metres)[0].copy()
        y[:,2]+=height/(100.*metres)
        points.append(y)
        labels.append("board.yellow")
    x=np.vstack(points)
    raw=c.project(f.core,np.full(len(x),j),x)
    start=0
    for label,y in zip(labels,points):
        sl=slice(start,start+len(y))
        start+=len(y)
        v=raw["uv"][sl]
        visible=(raw["status"][sl]==0)&(v>=-40).all(1)&(v<=[1960,1120]).all(1)
        if label=="board.yellow":visible&=height>.20
        idx=np.flatnonzero(visible)
        if not len(idx):continue
        for i in np.split(idx,np.flatnonzero(np.diff(idx)>1)+1):
            if len(i)<2:continue
            # Max 0.06 display pixel error at 1:1. This simplification is never used by the solver.
            closed=np.linalg.norm(v[i[0]]-v[i[-1]])<1.e-5
            a=cv2.approxPolyDP(v[i].astype(np.float32),.06,closed).reshape(-1,2)
            if closed and len(a)>1:
                a=np.vstack((a,a[0]))
            if len(a)>1:groups[label].append(np.round(a.astype(float),2).reshape(-1).tolist())
    return dict(groups)


def per_view(out,trial,name,j,z,*,uprights=None,rails=None):
    values=defaultdict(list)
    dots=defaultdict(list)
    n=int(z["primary"])
    k=np.flatnonzero(z["frame"][:n]==j)
    for pid in np.unique(z["pid"][k]):
        h=k[z["pid"][k]==pid]
        values[z["labels"][pid],"old"].append(np.c_[z["profiled"][h],z["err"][h]])
    with np.load(trial/"direct"/name) as fit:
        for folder in ("native","neighbours"):
            path=out/folder/name
            require(digest(path)==str(fit[folder+"_proof"]),"wrong gallery source")
            a=arrays(path)
            if not len(a["base"]):continue
            ii=np.flatnonzero(a["frame"]==j)
            if not len(ii):continue
            z1=fit[folder+"_error"]
            for kind in np.unique(a["kind"][ii]):
                pick=ii[a["kind"][ii]==kind]
                for label in np.unique(a["label"][pick]):
                    ids=pick[a["label"][pick]==label]
                    pair=np.c_[a["base"][ids],z1[ids]]
                    points=a["uv"][ids]
                    mode="scan"
                    if kind==lr.HISTORY:
                        take=a["confirmed"][ids]
                        if not take.any():continue
                        shift=a["shift"][ids[take],None]
                        pair=pair[take]+shift
                        points=points[take]+shift*a["n"][ids[take]]
                        mode="reread"
                    elif kind==lr.CORNER:
                        pair=np.linalg.norm(pair.reshape(-1,2,2),axis=1)
                        points=points[::2]
                        mode="corner"
                    elif kind==lr.REMOTE:mode="far"
                    values[label,mode].append(pair)
                    dots[label].extend(np.round(points.astype(float),2).tolist())
    if uprights is not None:
        from .ptz_panel_rows import colour_estimates
        from .ptz_balance import trace
        a,phase=colour_estimates(out,name)
        take=a["accepted"]&(a["frame"]==j)
        if take.any():
            frame,pid=a["frame"][take],a["path"][take]
            points=a["uv"][take].copy()
            points[:,:,0]+=phase["adaptive"][take]
            def offset(field,camera):
                v=trace(camera,field,frame,pid)
                dx,dy=np.moveaxis(np.gradient(v,axis=1),2,0)
                return points[:,:,0]-v[:,:,0]-(points[:,:,1]-v[:,:,1])*dx/dy
            both=np.stack([offset(*pair) for pair in uprights],axis=2)
            for code,ok,uv,err in zip(pid,a["valid"][take],points,both):
                label=z["labels"][code]
                values[label,"colour"].append(err[ok])
                dots[label].extend(np.round(uv[ok].astype(float),2).tolist())
    if rails is not None:
        from . import ptz_rail_profiles as ra
        p,model,f,before,cam,metres=rails
        i=np.flatnonzero(p["frame"]==j)
        side=p["side"][i]
        rise=np.where(side==1,ra.height_at(model,p["course"][i]),0.)
        phase=ra.band_correction({k:p[k][i] for k in ("side","width","g")},rise,model["scale_cm"])
        uv=p["uv"][i].copy()
        uv[:,1]+=phase
        def at(camera):
            return ra.rail_projection(f,camera,p["frame"][i],p["pid"][i],p["station"][i],uv,rise,metres)[3]
        errors=np.c_[at(before),at(cam)]
        for edge,h in enumerate(("board.top","board.yellow")):
            ids=side==edge
            if ids.any():
                values[h,"band"].append(errors[ids])
                dots[h].extend(np.round(uv[ids],2).tolist())
    scores=[]
    for (h,mode),parts in sorted(values.items()):
        r=rt.change(np.vstack(parts))
        scores.append([h,mode,r["n"],*[round(float(r[k+"_p50"]),3) for k in ("before","after")]])
    return dict(scores=scores,points=dict(dots))


def addresses(cfg,recipe,alerts):
    """Extra visual cases are documentary. Solver inputs are independent of this list."""
    views={}
    for v in [*cfg.get("views",[]),*recipe.get("views",[])]:
        r={"id":v} if isinstance(v,str) else dict(v)
        views[r["id"]]=r
    if recipe.get("show_alerts"):
        grouped=defaultdict(list)
        for r in alerts:
            if r["category"] not in ("recovery","prior_assignment"):
                grouped[r["programme"],r["category"]].append(r)
        for (pg,category),group in sorted(grouped.items()):
            r=max(group,key=lambda x:(int(x["exposures"]),int(x["observations"])))
            name=pg+"/"+str(r["peak_pts"])
            views.setdefault(name,dict(id=name,label=r["name"],category=category,
                                        count=int(r["exposures"])))
    return views


def pictures(ctx,job,cfg,out,trial,views,*,colour=False,rail=None):
    state=np.array(read(trial/"proposal.json")["state"])
    plan=defaultdict(dict)
    for key in views:
        if "/" in key:
            pg,t=key.rsplit("/",1)
            require(str(int(t))==t,"expected integer PTS")
            plan[pg][int(t)]=key
    first=None
    for item in cv.items(ctx,job):
        if first is None:first=item
        pg,k,m,primary,w,f,c,sha=item
        if pg not in plan:continue
        hit=sorted(set(plan[pg]).intersection(c.pts))
        if not hit:continue
        name=pg+"/"+k+".npz"
        path=trial/"fit"/name
        z=arrays(path)
        cam,after=rt.installed(ctx,cfg,item,path,state)
        gates={g["pts"]:g["decoded_bgr_sha256"] for g in w["gates"]}
        pair=None
        if rail is not None:
            from . import ptz_rail_profiles as ra
            pair=ra.rail_sites(item,arrays(out/"rails"/name)),rail,f,c,cam,w["metres"]
        for t in hit:
            j=int(np.searchsorted(c.pts,t))
            yield (plan[pg][t],w,f,c,after,cam,j,dict(programme=pg,shot=k,mount=m,archive=False,
                    primary=primary,origin=sha,**per_view(out,trial,name,j,z,
                    uprights=((f,c),(after,cam)) if colour else None,rails=pair)),gates.get(t))
    if all("/" in key for key in views):return
    cal=AssetStore(Path.cwd()).data/cfg["calibration"]["root"]
    b,sc,_=lr.chart(ctx,cfg,first)
    f=field(next(iter(ctx[0].values())))
    after=sc.shifted(b,state)
    for fid,row,c,m,z in lc.archive(cal,cfg["calibration"]):
        if fid not in views:continue
        t=Fraction(row["time_base"])
        w=dict(source=row["video_path"],tb=[t.numerator,t.denominator],source_sha256=row["source_video_sha256"])
        yield (fid,w,f,c,after,c,0,dict(programme=row["programme"],shot=fid,mount=m,archive=True,
               points={},scores=[],origin=cfg["calibration"]["solution"]["sha256"]),row["decoded_bgr_sha256"])


def build(ctx,job,base,cfg,out,trial,dest,recipe,result,shots,alerts):
    folder=dest/"gallery"
    folder.mkdir(exist_ok=True)
    views=addresses(cfg,recipe,alerts)
    ids=list(views)
    photos={}
    rail=arrays(dest/"visible_rails.npz") if "rails" in result else None
    metres=float(arrays(dest/"parameters"/"scene.npz")["metres"]) if rail is not None else None
    letters=defaultdict(list)
    if "lettering" in result:
        import csv
        with (dest/"lettering.csv").open(encoding="utf-8-sig",newline="") as src:
            for row in csv.DictReader(src):
                key=row["programme"]+"/"+row["pts"]
                if key in views:letters[key].append(row)
    for key,w,f,c,after,cam,j,rec,sha in pictures(ctx,job,cfg,out,trial,views,colour=recipe.get("colour",False),rail=rail):
        require(key not in photos and np.array_equal(c.pts,cam.pts),"wrong gallery clock")
        pts=int(c.pts[j])
        photo=original(w,pts)
        raw=hashlib.sha256(photo.tobytes()).hexdigest()
        require(photo.shape==(1080,1920,3) and (not sha or sha==raw),"raw gallery pixels")
        rec.update(pts=pts,tb=list(w["tb"]),time=source_time(pts,w["tb"]),source=w["source_sha256"],
                   image=raw,**views[key])
        for row in letters[key]:
            rec["points"].setdefault(row["label"],[]).append([float(row["x"]),float(row["y"])])
            rec["scores"].append([row["label"],"word",1,float(row["before"]),float(row["after"]),row["part"]])
        selected=folder/("v%03d.png"%(ids.index(key)+1))
        data=selected.with_suffix(".js")
        ok,pixels=cv2.imencode(".png",photo,[cv2.IMWRITE_PNG_COMPRESSION,2])
        require(ok,"native image encode")
        selected.write_bytes(pixels.tobytes())
        require(np.array_equal(photo,cv2.imdecode(np.frombuffer(selected.read_bytes(),np.uint8),
                                                 cv2.IMREAD_COLOR)),"lossy native pixels")
        chart=dict(before=projected(f,c,j,rail=rail,metres=metres),after=projected(after,cam,j,rail=rail,metres=metres),
                   points=rec.pop("points"),scores=rec.pop("scores"))
        data.write_text("register("+json.dumps([key,chart],ensure_ascii=False,separators=(",",":"),
                                               allow_nan=False)+")\n",encoding="utf-8")
        rec.update(file=selected.name,overlay=data.name,png=digest(selected),geometry=digest(data))
        photos[key]=rec
    require(set(photos)==set(views),"incomplete native visual review")
    ordered=[photos[k] for k in ids]
    save_json(folder/"photos.json",ordered)
    write_page(dest,recipe,result,shots,ordered)
    return len(ordered)


def write_page(dest,recipe,result,shots,photos):
    entries=[]
    for group,keys in ((result["scores"],{"current":"原读点","native_focus":"三条冰线","native_arc":"目标弧线",
            "native_corner":"广告角点","native_yellow":"黄带下沿","mid":"帧间中点","neighbours_arc":"邻近弧线",
            "native_tail":"历史大偏差弧段复读","native_ambiguous":"目标弧线多解点"}),
            (result.get("flow",[]),{"all_median":"背景全点，原景深假设","steady_change":"低速抖动，原景深假设",
                        "pan_median":"快速运动，原景深假设","all_angular":"无落点时只计角运动",
                        "all_surface":"冰面和围挡","all_extension":"围挡上方延伸","all_unknown":"无落点射线",
                        "steady_angular_change":"低速抖动，无落点时只计角运动"}),
            (result.get("rails",{}).get("scores",[]),{"blue_band":"蓝带上沿，计入模糊",
                        "yellow_ground":"黄带下沿相对冰面","yellow_band":"黄带下沿，计入遮盖和模糊",
                        "yellow_separate_scan":"另一批黄带读点，固定候选相机，仅改可见高度",
                        "raised_low_band":"远景黄带，固定候选相机，计入遮盖和模糊"}),
            (result.get("lettering",{}).get("scores",[]),{"word":"广告字形，整组平移",
                        "adjacent":"相邻帧同一组字形的偏差变化","steady":"低速同一组字形的偏差变化"})):
        for row in group:
            if row["programme"]!="all" or row.get("mount","all")!="all":continue
            if row["measure"] not in keys or not int(row["n"]):continue
            values=[float(row[u+"_"+v]) for v in ("p50","p95") for u in ("before","after")]
            entry="<tr><th>"+keys[row["measure"]]+"</th><td>"+format(int(row["n"]),",")+"</td>"
            for x,y in zip(values[::2],values[1::2]):
                colour="better" if y<x else "worse"
                entry+=f'<td>{x:.3f} → <b class="{colour}">{y:.3f}</b></td>'
            entries.append(entry+"</tr>")
    additional=[]
    if "rails" in result:
        additional.append('<a href="rail_scores.csv">围挡色带</a><a href="rail_stations.csv">各段黄带可见高度</a>')
    if "lettering" in result:
        additional.append('<a href="lettering.csv">逐帧字形</a><a href="letter_scores.csv">分词结果</a>')
    if "colour" in result:
        additional.append('<a href="colour_scores.csv">广告竖边和宽度</a>')
        for row in result["colour"]["scores"]:
            if row["method"]!="adaptive" or row["blur"] not in ("all","blurred"):continue
            label=("广告竖边" if row["scope"]=="edge" else "广告整幅宽度")+("，模糊" if row["blur"]=="blurred" else "")
            entry=f'<tr><th>{label}</th><td>{int(row["n"]):,}</td>'
            for stat in ("p50","p95"):
                x,y=row["before_"+stat],row["after_"+stat]
                colour="better" if y<x else "worse"
                entry+=f'<td>{x:.3f} → <b class="{colour}">{y:.3f}</b></td>'
            entries.append(entry+"</tr>")
    if "height_profiles" in result:additional.append('<a href="height_profiles.csv">冰面分组测量</a>')
    triple=[]
    for r in result["triples"]:
        name="合计" if r["programme"]=="all" else r["programme"].replace("_"," ")
        triple.append("<tr><th>"+escape(name)+"</th><td>"+str(r["n"])+"</td><td>"+
                      str(r["better_linear_axes"])+" → "+str(r["better_after"])+"</td><td>"+
                      str(r["conflict_linear_axes"])+" → "+str(r["conflict_after"])+"</td></tr>")
    data=json.dumps(photos,ensure_ascii=False,default=lambda x:x.item(),allow_nan=False).replace("<",r"\u003c")
    text=PAGE.replace("@NAME@",escape(recipe["name"])).replace("@COUNT@",
         f'{result["programmes"]} 套节目　{len(shots)} 个镜头　{result["exposures"]:,} 个原片 PTS　'
         f'{result.get("repeats",0)} 次已核重复显示　{result["intervals"]:,} 个帧间区间')
    text=text.replace("@LINKS@","".join(additional))
    text=text.replace("@RAILS@",("围挡底部实线为冰面交线，虚线为跨机位测得的黄带可见下缘。两版共用这条色带参照。"
                                if "rails" in result else ""))
    text=text.replace("@TABLE@","".join(entries)).replace("@TRIPLE@","".join(triple)).replace("@DATA@",data)
    (dest/"index.html").write_text(text,encoding="utf-8")


PAGE=r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>原片与投影核对 · @NAME@</title>
<style>
:root{color-scheme:dark;background:#0c131b;color:#dae6ef;font:15px/1.5 system-ui,"Microsoft YaHei",sans-serif}
*{box-sizing:border-box}body{max-width:2000px;margin:auto;padding:1.1rem 2vw 3rem}
h1,h2,p{margin:0}h1{font-size:1.4rem;letter-spacing:.03em}h2{font-size:1.12rem}
p,small{color:#a7bbca}a{color:#7edce3;text-underline-offset:4px}
header,nav,.tools,.ctl{display:flex;align-items:center;gap:.5rem;flex-wrap:wrap}
header{justify-content:space-between;margin-bottom:1rem}
nav{margin-top:1rem;gap:1rem}
main{display:grid;grid-template-columns:minmax(0,1fr) minmax(290px,23%);column-gap:1rem}
.tools{margin:.7rem 0}button,select,option{font:inherit;border:1px solid #425463;border-radius:5px;color:inherit;background:#172534;padding:.36rem .7rem;cursor:pointer}
button:hover,a:hover,button:focus-visible,select:focus{color:white;border-color:#95e3e3}
.active{background:#08585a;border-color:#74e4d3;color:#fff}
select{flex:1;min-width:165px;max-width:100%}label{display:inline-flex;align-items:center;gap:.3rem}input{accent-color:#37bfb5}
canvas{width:100%;display:block;aspect-ratio:16/9;background:#030506;cursor:crosshair;touch-action:none}
aside{background:#111e29;border-radius:8px;padding:.9rem;min-width:0}
#scroll{max-height:47vh;overflow:auto;margin:.5rem 0}#pick{width:100%;margin-top:.6rem}
#meta{color:#e7f6fa;font-variant-numeric:tabular-nums;margin-top:.3rem}
.caption{display:flex;flex-wrap:wrap;justify-content:space-between;gap:.4rem;padding-top:.5rem}
.before,.worse{color:#f6b951}.after,.better{color:#52e0ba}.raw{color:#edf4f8}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:.9rem}
th,td{padding:.38rem .32rem;text-align:right;border-bottom:1px solid #263746}
th{text-align:left;font-weight:500;overflow-wrap:anywhere}
thead{color:#b6c8d8;background:#1a2a39;position:sticky;top:0}thead th+th{text-align:right}
tbody tr:hover{background:#1d3042}#scores tr{cursor:pointer}#scores td{white-space:nowrap}
.summary{margin-top:1.2rem;display:grid;grid-template-columns:1fr 1fr;gap:1rem}
article{padding:1rem;border:1px solid #263d4d;border-radius:8px}
article p{margin:.4rem 0 .8rem;font-size:.9rem}
@media(max-width:1000px){main,.summary{grid-template-columns:1fr}aside{margin-top:1rem}#scroll{max-height:24rem}}
@media(max-width:620px){body{font-size:14px}article{padding:.4rem}th,td{padding:.31rem .17rem}table{font-size:.8rem}}
</style></head>
<body>
<header><h1>共同场地与相机　<small>候选 @NAME@</small></h1><p>@COUNT@</p></header>
<main><section>
<div class="ctl"><button id="prev" aria-label="上一张">←</button><select aria-label="原片时刻" id="photo"></select>
<button id="next" aria-label="下一张">→</button><a id="raw" target="_blank" rel="noopener">打开原图</a></div>
<div class="tools"><button data-m="0">原画</button><button class="before" data-m="1">基线</button>
<button class="after" data-m="2">候选</button><button data-m="3">叠加</button>
<label><input id="dots" type="checkbox">独立读点</label><label><input id="only" type="checkbox">仅选中材料</label>
<button id="reset">全景</button><button id="zoom">放大</button><span id="factor"></span></div>
<canvas width="1920" height="1080" id="screen" aria-label="原画与场地投影"></canvas>
<div class="caption"><p id="meta"></p><p>滚轮缩放　拖动平移　空格切换基线与候选　按住 R 看原画</p></div>
</section>
<aside><h2 id="where">原片读点</h2><p id="note"></p><select id="pick" aria-label="局部材料"></select>
<div id="scroll"><table><thead><tr><th>材料</th><th>点数</th><th>基线</th><th>候选</th></tr></thead><tbody id="scores"></tbody></table></div>
<p id="info"></p><small>本帧绝对偏差中位数，单位为原片像素。旧点保留原有材料归属。白点显示新扫描、复读与角点。@RAILS@点击材料行可定位。</small></aside></main>
<div class="summary"><article><h2>逐曝光与帧间复核</h2>
<p>基线 → 候选，单位为原片像素。背景行以相邻两帧的跟踪差中位数为一个样本。低速抖动统计相邻区间的残差向量变化。</p>
<p>两版均能落在已建模表面的射线才归入冰面和围挡。任一版缺少可靠交点时，两版都另算去掉平移分量的结果。每组每个区间至少需要 20 个跟踪点。多解点和复读点也会计入各自的原始分类。</p>
<table><thead><tr><th>来源</th><th>样本数</th><th>中位数</th><th>P95</th></tr></thead><tbody>@TABLE@</tbody></table></article>
<article><h2>同帧三处的相容性</h2>
<p>此前局部纵横比例试算 → 本轮三维重投影。三处改善要求每处误差都下降。冲突表示同一帧有一处改善超过 0.5 像素且另一处退步超过 0.5 像素。</p>
<table><thead><tr><th>节目</th><th>帧数</th><th>三处改善</th><th>冲突</th></tr></thead><tbody>@TRIPLE@</tbody></table></article></div>
<nav><a href="shots.csv">逐镜结果</a><a href="exposures.csv">全部曝光</a><a href="alert_support.csv">持续警报</a>
<a href="native_angles.csv">跨机位对照</a><a href="band_scores.csv">色带与直径</a><a href="archive_scores.csv">固定机位复核</a>
@LINKS@<a href="field.csv">场地调整量</a><a href="scores.csv">分材料结果</a><a href="parameters/cameras.json">参数清单</a><a href="report.json">审计清单</a></nav>
<script>
const photos=@DATA@, by=id=>document.getElementById(id), screenEl=by("screen"), ctx=screenEl.getContext("2d")
const names={main:"主机",end:"端机",secondary:"副机"}, desc={old:"旧点",scan:"新读",far:"远线",reread:"复读",corner:"角点",colour:"竖边",band:"色带"}
const reasons={unresolved:"仍需判断",other_material:"材料混读",supported_arc_residual:"原画复读仍偏",supported_arc:"有弧线复读",regression:"新增退步"}
const label=h=>h.replace(/^ice\./,""), cache=new Map()
let index=-1, mode=2, mag=1, x=0, y=0, picture=null, chart=null, focus="", held=false, start=null
function register([key,value]){cache.set(key,value)}
const options=(el,text,value)=>el.add(new Option(text,value))
function limit(){x=Math.max(0,Math.min(x,1920-1920/mag)); y=Math.max(0,Math.min(y,1080-1080/mag))}
function paint(){
  ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,1920,1080)
  if(!picture)return
  ctx.setTransform(mag,0,0,mag,-mag*x,-mag*y);ctx.imageSmoothingEnabled=mag<2
  ctx.drawImage(picture,0,0)
  by("factor").textContent=mag.toFixed(1)+"×"
  if(held||!mode||!chart)return
  ctx.translate(.5,.5)
  const allow=h=>!focus||!by("only").checked||h===focus||(focus==="board.yellow"&&h==="board.bottom")
  function overlay(paths,color){
    for (const [name,lines] of Object.entries(paths)){
      if(!allow(name))continue
      ctx.lineWidth=(name===focus?1.85:1.15)/mag
      ctx.setLineDash(name==="board.yellow"?[7/mag,4/mag]:[])
      ctx.globalAlpha=focus&&name!==focus ? .5 : .97
      ctx.strokeStyle=color;ctx.beginPath()
      for(const a of lines){ctx.moveTo(a[0],a[1]);for(let j=2;j<a.length;j+=2)ctx.lineTo(a[j],a[j+1])}
      ctx.stroke()
    }
  }
  if(mode&1)overlay(chart.before,"#ffad2f")
  if(mode&2)overlay(chart.after,"#00ef9d")
  ctx.setLineDash([])
  ctx.globalAlpha=1
  if(by("dots").checked)for(const [name,points] of Object.entries(chart.points)){
    if(!allow(name))continue
    for(const [u,v] of points){
      ctx.beginPath();ctx.arc(u,v,2.1/mag,0,Math.PI*2);ctx.fillStyle="#fff";ctx.fill()
      ctx.lineWidth=.9/mag;ctx.strokeStyle="#26183b";ctx.stroke()
    }
  }
}
function change(m){mode=m;for(const b of document.querySelectorAll("[data-m]")){
  b.classList.toggle("active",+b.dataset.m===mode);b.setAttribute("aria-pressed",+b.dataset.m===mode)
}paint()}
function fit(){mag=1;x=0;y=0;paint()}
function zoom(r,u=960,v=540){
  const prev=mag;mag=Math.max(1,Math.min(9,mag*r));x+=u*(1/prev-1/mag);y+=v*(1/prev-1/mag);limit();paint()
}
function position(e){const a=screenEl.getBoundingClientRect();return [(e.clientX-a.left)*1920/a.width,(e.clientY-a.top)*1080/a.height]}
function locate(h){
  focus=h;by("pick").value=h
  if(!h)return fit()
  const paths=chart.after[h]||chart.before[h]||[]
  const points=chart.points[h]||[]
  let l=1920,t=1080,r=0,b=0
  function add(u,v){l=Math.min(l,u);r=Math.max(r,u);t=Math.min(t,v);b=Math.max(b,v)}
  for(const a of paths)for(let i=0;i<a.length;i+=2)add(a[i],a[i+1])
  for(const a of points)add(...a)
  if(r<l||b<t)return paint()
  mag=Math.max(1,Math.min(6,1710/(r-l+40),950/(b-t+30)))
  x=(l+r)/2-960/mag;y=(t+b)/2-540/mag;limit();paint()
}
function populate(v){
  const labels=[...new Set([...Object.keys(chart.before),...Object.keys(chart.after),...chart.scores.map(a=>a[0])])].sort()
  by("pick").replaceChildren();options(by("pick"),"全景 · 选择材料定位","")
  for(const h of labels)options(by("pick"),label(h),h)
  by("scores").replaceChildren()
  for(const [h,k,n,a,b,part] of chart.scores){
    const tr=by("scores").insertRow()
    for(const text of [label(h)+" · "+(part||desc[k]),n,a.toFixed(2),b.toFixed(2)])tr.insertCell().textContent=text
    tr.lastChild.className=b>a?"worse":"better";tr.onclick=()=>locate(h)
  }
  by("info").textContent=v.archive?"固定原机位，只替换场地参数。":v.primary?"基线为前轮联合解。":"基线为现有登记相机。"
  by("where").textContent=(names[v.mount]||v.mount)+"　"+v.shot.toUpperCase()
  by("note").textContent=v.note||(v.category?((reasons[v.category]||v.category)+" · "+v.count+" 帧"):"")
  focus=labels.includes(v.label)?v.label:"";by("pick").value=focus
}
async function select(i){
  index=(i+photos.length)%photos.length
  const v=photos[index], here=index
  by("photo").value=index;by("raw").href="gallery/"+v.file
  by("meta").textContent="正在读取原片…"
  picture=chart=null;focus="";fit()
  try{
    const image=new Image();image.src=by("raw").href
    const load=cache.has(v.id)?Promise.resolve():new Promise((ok,bad)=>{
      const s=document.createElement("script");s.src="gallery/"+v.overlay;s.onload=ok;s.onerror=bad;document.head.appendChild(s)
    })
    await Promise.all([image.decode(),load])
    if(index!==here)return
    picture=image;chart=cache.get(v.id);populate(v)
    by("meta").textContent=v.time+"　PTS "+v.pts+"　时基 "+v.tb.join("/")+"　"+(v.archive?"固定校准帧":"单节目原片")
    paint()
  }catch(err){if(index===here)by("meta").textContent="读取失败，请保持 gallery 与本页的相对路径。"}
}
for(const [i,v] of photos.entries())options(by("photo"),(i+1)+" / "+photos.length+"　"+v.programme.replaceAll("_"," ")+"　"+v.shot.toUpperCase()+"　"+v.time+(v.label?"　"+label(v.label):""),i)
for(const b of document.querySelectorAll("[data-m]"))b.onclick=()=>change(+b.dataset.m)
by("pick").onchange=e=>locate(e.target.value);by("photo").onchange=e=>select(+e.target.value)
by("next").onclick=()=>select(index+1);by("prev").onclick=()=>select(index-1)
by("reset").onclick=fit;by("zoom").onclick=()=>zoom(1.75);by("dots").onchange=by("only").onchange=paint
screenEl.onwheel=e=>{e.preventDefault();zoom(e.deltaY<0?1.2:1/1.2,...position(e))}
screenEl.onpointerdown=e=>{screenEl.setPointerCapture(e.pointerId);start=[...position(e),x,y]}
screenEl.onpointermove=e=>{if(!start)return;const [u,v]=position(e);x=start[2]+(start[0]-u)/mag;y=start[3]+(start[1]-v)/mag;limit();paint()}
screenEl.onpointerup=screenEl.onpointercancel=()=>{start=null}
window.onkeydown=e=>{
  if(e.target.tagName==="SELECT"||e.repeat)return
  if(e.code==="Space"){e.preventDefault();change(mode===2?1:2)}
  if(e.code==="KeyR"){held=true;paint()}
  if(e.key==="ArrowRight")select(index+1)
  if(e.key==="ArrowLeft")select(index-1)
}
window.onkeyup=e=>{if(e.code==="KeyR"){held=false;paint()}}
window.onblur=()=>{held=false;paint()}
change(2);if(photos.length)select(0)
</script></body></html>"""
