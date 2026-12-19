"""Native-address acceptance, time coverage and export of replayable trial parameters."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

import numpy as np

from . import ptz_circle_views as cv,ptz_line_report as rt,ptz_line_replay as lr
from .ptz_audit import save_json
from .ptz_inputs import Camera,digest,read,require
from .ptz_parallax import rows
from .ptz_replay import arrays
from .ptz_report import csv_file
from ..session.ptz_experiment import save_arrays
from ..session.ptz_resection import flow_error


def grouped_percentile(code,values,count,fraction):
    """Unweighted percentile at every native time, including frames with no observation."""
    require(len(code)==len(values) and np.all((code>=0)&(code<count)) and
            np.isfinite(values).all() and 0<=fraction<=1,"invalid percentile addresses")
    size=np.bincount(code,minlength=count)
    ids=np.flatnonzero(size)
    start=(size.cumsum()-size)[ids]
    v=np.full(count,np.nan)
    d=(size[ids]-1)*fraction
    y=values[np.lexsort((values,code))]
    v[ids]=y[start+np.floor(d).astype(int)]*(1.-d%1.)+y[start+np.ceil(d).astype(int)]*(d%1.)
    return v


def time_rows(pts,tb,frame,err,check,c):
    n=len(pts)
    count=np.bincount(frame,minlength=n)
    median,high=[[grouped_percentile(frame,abs(y),n,t) for y in err.T] for t in (.5,.95)]
    for i,stamp in enumerate(pts):
        fields=dict(pts=int(stamp),tb_num=int(tb[0]),tb_den=int(tb[1]),clock=float(c.time[i]),
                    observations=int(count[i]),p50_before=median[0][i],p50_after=median[1][i],
                    p95_before=high[0][i],p95_after=high[1][i])
        if i<n-1:
            fields.update(next_pts=int(pts[i+1]),flow_before=check["flow0"][i],flow_after=check["flow"][i],
                          flow_support_before=check["count0"][i],flow_support_after=check["count"][i])
            for k in ("mid","curve_chord","curve_side_bound","curve_error_bound","curve_extra",
                      "curve_reverse_bound","curve_speed_bound","curve_sampled"):
                fields[k+"_before"]=check[k+"0"][i]
                fields[k+"_after"]=check[k][i]
        yield fields


def errors_by_interval(f,c,motion):
    use=motion["capture"][motion["capture"][:,9]>0.]
    frame=use[:,0].astype(int)
    if not len(use):return frame,np.empty(0)
    d,_,valid=flow_error(f,c,frame,use[:,1:5])
    y=np.linalg.norm(d,axis=1)
    y[~valid]=np.nan
    return frame,y


def transition_metrics(z,check,rec,f,c,after,cam):
    """Exact projection of every retained background track with the new row times."""
    require(np.array_equal(c.pts,cam.pts) and np.array_equal(rec["pts"],c.pts)
            and np.array_equal(rec["tb"],z["tb"]) and str(rec["camera"])==str(z["origin"])
            and str(rec["source"])==str(z["source"]),"clock or transition origin changed")
    pre=replace(cam,ctrl=z["raw_ctrl"],dt=float(z["raw_dt"]),time=c.time) if "raw_ctrl" in z else cam
    ix,start=errors_by_interval(f,c,rec)
    middle=errors_by_interval(after,pre,rec)[1]
    final=errors_by_interval(after,cam,rec)[1]
    tested=rec["checked"]
    take=np.isin(z["frame"],np.r_[tested,tested+1])
    spatial=z.get("raw_error",z["err"])
    values=dict(transition_tracks=np.c_[start,final],time_tracks=np.c_[middle,final],
                time_materials=np.c_[spatial[take],z["err"][take]])
    rows_=[]
    for i in tested:
        keep=ix==i
        rows_.append(dict(pts=c.pts[i],next_pts=c.pts[i+1],clock_delta=c.time[i+1]-c.time[i],
                          sensor_delta=cam.time[i+1]-cam.time[i],repeat=int(cam.time[i+1]==cam.time[i]),
                          stride=rec["stride"][i],before_mid=check["mid0"][i],after_mid=check["mid"][i],
                          observed=int(rec["observed"][i]),possible=int(rec["possible"][i]),
                          held=int(z["held"][i]) if "held" in z else 0,
                          jump=int(z["jumps"][i]) if "jumps" in z else 0,
                          strength=z["strength"][i] if "strength" in z else 0.,
                          cells=int(rec["velocity"][i,5]),**rt.change(values["time_tracks"][keep])))
    require(np.isin(ix,tested).all(),"unsupported transition")
    return values,rows_


def camera_packet(z):
    """No fitted observations are needed for an independent playback of this camera."""
    return {h:z[h] for h in ("pts","tb","time","first","dt","ctrl","rig","source","origin","logzoom","margin",
                              "parent_time","repeats","repeat_evidence","repeat_luma") if h in z}


def open_camera(folder,name,*,full_scene=False):
    """Load a verified non-default candidate, preserving both PTS and the registered spline clock."""
    manifest=read(folder/"cameras.json")
    path=folder/name
    grazing=manifest["schema"]=="rinkspace.grazing-parameters/1"
    require((grazing or manifest["schema"]=="rinkspace.line-parameters/1") and name in manifest["files"]
            and path.resolve().is_relative_to(folder.resolve()) and digest(path)==manifest["files"][name]
            and digest(folder/"scene.npz")==manifest["scene"],"camera or scene changed")
    z=arrays(path)
    c=Camera(z["pts"],z["rig"],z["ctrl"],z["time"],float(z["first"]),float(z["dt"]))
    scene=arrays(folder/"scene.npz")
    if grazing:
        from .ptz_grazing_camera import adjusted
        c=adjusted(c,manifest["grid"],z["coefficients"],float(scene["metres"]))
        require(np.array_equal(z["vertical"],getattr(c,"vertical",np.array([]))),"changed optical response")
    require(full_scene or "marking_plane" not in scene,"optical height requires full_scene=True")
    return c,z["tb"],scene if full_scene else scene["scene_values"]


def candidate_field(w,scene):
    """Reconstruct all markings, preserving the physical ground and the original board."""
    from ..session.ptz_factors import revised_field
    from .ptz_geometry import field
    from .ptz_inputs import checked
    f=field(w)
    spec=read(checked(w["geometry"]["structure"]))
    with np.load(checked(w["geometry"]["snapshot"])) as origin:
        require(np.array_equal(f.board,scene["board"]) and w["metres"]==float(scene["metres"]) and
                spec["shared_geometry_options"]==int(scene["options"]) and
                np.allclose(origin["scene_values"],scene["origin"],rtol=0,atol=1.e-10) and
                np.allclose(scene["origin"]+scene["directions"]@scene["cm"],scene["scene_values"],
                            atol=1.e-11,rtol=0),"incompatible rink for this candidate")
    after=revised_field(f,f.core,spec,scene["scene_values"])
    if "crown_s" in scene or "print_indices" in scene:
        from ..session.ptz_installation import install
        install(after,scene)
    if "marking_plane" in scene:
        require(np.array_equal(scene["plane_basis"]*scene["cm"][-2:],scene["marking_plane"])
                and scene["marking_plane"].shape==(2,),"inconsistent marking height")
        from .ptz_geometry import optical_model
        after.marking_plane=optical_model(scene)
        after.tables={key:v for key,v in after.tables.items() if after.paths[key]["layer"]!="ice"}
    return after


def source_scores(z,cfg,identity):
    n=int(z["primary"])
    er=np.c_[z["profiled"],z["err"]]
    pid=z["pid"][:n]
    labels=z["labels"]
    current=er[:n]
    yield "current",current
    yield "registered",np.c_[z["base"][:n],z["err"][:n]]
    yield "station_fixed",np.c_[z["base"][:n],z["frozen"][:n]]
    yield "auxiliary",er[n:]
    yield "all_admitted",er
    yield "fixed",current[z["fixed"][:n]]
    yield "identity",current[identity["index"]]
    for h in ("board","ice","advertisement"):
        yield h,current[(z["layers"]==h)[pid]]
    for h in (*cfg["focus"],*cfg["labels"],*cfg["control"][1:],"board.bottom","board.top"):
        yield h,current[(labels==h)[pid]]


def direct_scores(folder,name,trial,cfg):
    with np.load(trial/"direct"/name) as measures:
        for key in ("native","neighbours"):
            path=folder/key/name
            require(digest(path)==str(measures[key+"_proof"]),"wrong native score")
            with np.load(path) as z:
                if not len(z["base"]):continue
                kind,label,confirmed,shift,branch,ids,pts=[z[k] for k in
                    ("kind","label","confirmed","shift","branch","id","pts")]
                pair=np.c_[z["base"],measures[key+"_error"]]
                require(np.isfinite(pair).all(),"missing source score")
                for j,h in enumerate(("line","remote","arc","history","corner","yellow")):
                    idx=kind==j
                    if not idx.any():continue
                    val=pair[idx]
                    if h=="corner":
                        require(np.array_equal(pts[idx][::2],pts[idx][1::2]) and
                                np.array_equal(ids[idx][::2],ids[idx][1::2]),"broken corner")
                        val=np.linalg.norm(val.reshape(-1,2,2),axis=1)
                    yield key+"_"+h,val
                hist=(kind==lr.HISTORY)&confirmed
                for tag,i in (("confirmed",hist),("tail",hist&(abs(pair[:,0])>=6.))):
                    yield key+"_"+tag,pair[i]+shift[i,None]
                yield key+"_ambiguous",pair[np.isin(kind,(lr.ARC,lr.HISTORY))&(branch<=1.25)]
                if key=="native":
                    lines=kind==lr.LINE
                    yield "native_focus",pair[lines&np.isin(label,cfg["focus"])]
                    for h in cfg["focus"]+cfg["labels"]+cfg["control"][1:]:
                        yield "native_"+h,pair[(lines|(kind==lr.ARC))&(label==h)]
                else:
                    direct=(kind==lr.LINE)|(kind==lr.ARC)
                    for h in np.unique(label[direct|hist]):
                        use=label==h
                        if (use&direct).any():
                            yield "neighbours_"+h,pair[use&direct]
                        matched=use&hist
                        if matched.any():
                            yield "neighbours_confirmed_"+h,pair[matched]+shift[matched,None]

def unit_table(values):
    """Report exposures and layers in their original units without fitting weights."""
    grouping=defaultdict(list)
    for (pg,k,m,name),x in values.items():
        if not len(x):continue
        for j,h in ((pg,m),(pg,"all"),("all",m),("all","all")):grouping[j,h,name].append(x)
    for (pg,m,name),chunks in sorted(grouping.items()):
        yield dict(programme=pg,mount=m,measure=name,**rt.change(np.concatenate(chunks)))


def identity_row(z,w,applied):
    i=w["index"]
    r=w["reason"]
    if applied:
        require(np.array_equal(z["weight"][i],w["before"]*w["factor"]) and
                np.array_equal(z["pid"][i],w["path"]) and np.array_equal(z["frame"][i],w["frame"])
                and not z["fixed"][i].any(),"changed identity outcomes")
    return dict(examined=len(w.get("test_index",[])),blocked=len(w["blocked"]),soft=len(i),
                edited=len(i) if applied else 0,ring=int(((r&4)>0).sum()),graphic=int(((r&8)>0).sum()),
                prior=int(((r&3)>0).sum()),plate=int(((r&16)>0).sum()))


def acceptance(ctx,job,cfg,out,trial,dest,index,*,direct=True):
    """Report and export only exact, original-clock splines. Never relabel a trial as a registration."""
    proposal=read(trial/"proposal.json")
    state=np.array(proposal["state"])
    replay=read(trial/"replay.json")
    require(digest(trial/"proposal.json")==replay["proposal"] and proposal["steps"]==digest(trial/"steps.npz"),
            "proposal changed after physical evaluation")
    files=replay["files"]
    applied="identity/files.json" in proposal.get("proof",{})
    ledger="material_conflicts" if "material_conflicts/files.json" in proposal.get("proof",{}) else "identity"
    identities=read(out/ledger/"files.json")
    motion=read(out/"background"/"files.json")
    parameters=dest/"parameters"
    parameters.mkdir(exist_ok=True)
    record=dict(schema="rinkspace.line-parameters/1",source=digest(trial/"replay.json"),files={})
    frames=[]
    shots=[]
    spans=[]
    transitions=[]
    stats={}
    scene=None
    for item in cv.items(ctx,job):
        pg,k,m,primary,w,f,c,sha=item
        name=pg+"/"+k+".npz"
        key=dict(programme=pg,shot=k,mount=m)
        fit=trial/"fit"/name
        checks=fit.with_name(k+"_check.npz")
        alerts=fit.with_name(k+"_spans.csv")
        require(all(files[h.relative_to(trial/"fit").as_posix()]==digest(h) for h in (fit,checks,alerts))
                and digest(out/ledger/name)==identities[name] and digest(out/"background"/name)==motion[name],
                "acceptance addresses changed")
        z=arrays(fit)
        q=arrays(checks)
        raw=arrays(out/"background"/name)
        with np.load(out/ledger/name) as a:
            mask={h:a[h] for h in a if not h.startswith("test_") or h=="test_index"}
        cam,after=rt.installed(ctx,cfg,item,fit,state)
        if scene is None:
            scene=z["scene_values"]
            b,sc,_=lr.chart(ctx,cfg,item)
            require(np.allclose(scene,sc.values+sc.directions@state,rtol=0,atol=1.e-11),"wrong shared field")
            axes=lr.lf.field_axes(ctx[3]["targets"],cfg)
            require(len(axes)==len(state),"missing field axes")
            extra={} if sc.plane_basis is None else dict(plane_basis=sc.plane_basis,marking_plane=sc.plane(state))
            save_arrays(parameters/"scene.npz",scene_values=scene,origin=sc.values,directions=sc.directions,
                        cm=state,metres=w["metres"],board=f.board,labels=cfg["labels"]+cfg["control"][1:],
                        focus=cfg["focus"],options=sc.raw["shared_geometry_options"],axes=axes,**extra)
            csv_file(dest/"field.csv",[dict(index=i,axis=h,cm=value) for i,(h,value) in enumerate(zip(axes,state))])
            recovered=candidate_field(w,arrays(parameters/"scene.npz"))
            for h in after.keys:
                if after.paths[h]["layer"]=="ice":
                    grid=np.linspace(0.,1.,33)
                    require(np.allclose(recovered.exact(h,grid),after.exact(h,grid),rtol=0,atol=1.e-10),
                            "export changed an ice path")
            record["scene"]=digest(parameters/"scene.npz")
        require(np.allclose(scene,z["scene_values"],rtol=0,atol=1.e-11) and len(z["pts"])==index[name]["exposures"]
                and np.array_equal(z["pts"],mask["clock"]) and len(z["weight"])==len(z["err"])
                and np.all(z["weight"]>0.) and np.all(np.diff(c.pts)>0) and z["margin"]>0.,
                "incomplete acceptance")
        path=parameters/name
        require(path.resolve().parent.parent==parameters,"parameter path")
        path.parent.mkdir(exist_ok=True)
        save_arrays(path,**camera_packet(z),mount=m,shot=k,programme=pg)
        record["files"][name]=digest(path)
        n=int(z["primary"])
        frame=z["frame"][:n]
        def add(h,v):
            require((pg,k,m,h) not in stats and v.shape[1:]==(2,),"duplicate score")
            stats[pg,k,m,h]=v
        for h,v in source_scores(z,cfg,mask):add(h,v)
        if direct:
            for h,v in direct_scores(out,name,trial,cfg):add(h,v)
        for h in ("flow","mid","curve_side_bound","curve_error_bound","curve_sampled","curve_speed_bound",
                  "curve_reverse_bound","curve_extra"):
            add(h,np.c_[q[h+"0"],q[h]])
        extra,ts=transition_metrics(z,q,raw,f,c,after,cam)
        for h,v in extra.items():add(h,v)
        transitions.extend(dict(**key,**r) for r in ts)
        spans.extend(dict(programme=pg,mount=m,**v) for v in rows(alerts))
        err=stats[pg,k,m,"current"]
        times=list(time_rows(c.pts,z["tb"],frame,err,q,cam))
        repeated=np.r_[False,np.diff(cam.time)==0]
        independent=np.cumsum(~repeated)-1
        for i,row in enumerate(times):
            row.update(repeat=int(repeated[i]),sensor_index=int(independent[i]),parent_clock=c.time[i])
        frames.extend(dict(**key,**v) for v in times)
        shots.append(dict(**key,pts0=c.pts[0],pts1=c.pts[-1],tb_num=z["tb"][0],tb_den=z["tb"][1],
                    exposures=len(c.pts),sensor_exposures=int((~repeated).sum()),repeats=int(repeated.sum()),
                    intervals=len(c.pts)-1,missing_frames=sum(v["observations"]==0 for v in times),
                    primary=n,admitted=len(z["err"]),prior_rejected=int(z["rejected"]),margin=float(z["margin"]),
                    readout_before=1000.*c.rig[37],readout_after=1000.*cam.rig[37],
                    **identity_row(z,mask,applied),**rt.change(err)))
    require(len(shots)==len(index)-sum(q["archive"] for q in index.values()) and
            len(frames)==sum(x["exposures"] for x in shots) and
            sum(r["observations"] for r in frames)==sum(s["primary"] for s in shots) and
            sum(s["admitted"] for s in shots)==proposal["originals"],"lost time or material addresses")
    save_json(parameters/"cameras.json",record)
    for name in record["files"]:
        c,tb,packet=open_camera(parameters,name,full_scene=True)
        v=packet["scene_values"]
        with np.load(trial/"fit"/name) as source:
            require(all(np.array_equal(getattr(c,h),source[h]) for h in ("pts","time","ctrl","rig","first","dt"))
                    and np.array_equal(packet.get("marking_plane"),source.get("marking_plane"))
                    and np.array_equal(tb,source["tb"]) and np.allclose(v,source["scene_values"],atol=1.e-11,rtol=0),
                    "export changed camera")
    csv_file(dest/"exposures.csv",frames)
    csv_file(dest/"shots.csv",shots)
    csv_file(dest/"transitions.csv",transitions)
    csv_file(dest/"spans.csv",spans)
    scores=list(unit_table(stats))
    csv_file(dest/"scores.csv",scores)
    return shots,scores,spans,transitions


def track_components(f,c,motion):
    """Keep original temporal address and explicit range status for every match."""
    count=len(c.pts)-1
    require(np.array_equal(c.pts,motion["pts"]) and np.array_equal(motion["checked"],np.arange(count)),
            "partial background clock")
    z=motion["capture"]
    u=z[z[:,9]>0.]
    i=u[:,0].astype(int)
    require(np.all(u[:,0]==i) and (np.diff(i)>=0).all() and (i>=0).all() and (i<count).all()
            and motion["visible"][i].all(),"invalid motion interval")
    delta=np.empty((len(i),2))
    kind=np.empty(len(i),np.uint8)
    for j in range(0,len(i),65536):
        sl=slice(j,j+65536)
        d,_,ok,h=flow_error(f,c,i[sl],u[sl,1:5],classify=True)
        require(ok.all() and np.isfinite(d).all(),"lost background evidence")
        delta[sl]=d
        kind[sl]=h
    n=np.bincount(i,minlength=count)
    cell=motion["velocity"][:,5]
    require(((n==0)|((n==motion["velocity"][:,4])&(n>=20)&(cell>=3))).all(),"mixed track support")
    return i,delta,kind


def track_summary(i,delta,count):
    n=np.bincount(i,minlength=count)
    error=np.linalg.norm(delta,axis=1)
    mid=grouped_percentile(i,error,count,.5)
    high=grouped_percentile(i,error,count,.95)
    offset=np.column_stack([grouped_percentile(i,v,count,.5) for v in delta.T])
    turn=np.linalg.norm(np.diff(offset,axis=0),axis=1)
    return dict(n=n,median=mid,high=high,offset=offset,change=np.r_[np.nan,turn][:count])


def track_statistics(f,c,motion):
    """Legacy fixed-range diagnostic, including clamped out-of-footprint tracks."""
    i,d,_=track_components(f,c,motion)
    return track_summary(i,d,len(c.pts)-1)


def range_metrics(f,c,after,cam,motion):
    """Same address union on both sides, plus the exact old convention.

    Changes of visibility cannot move a match into a more favourable
    subset. The angular comparison retains every measured correspondence,
    restricting the translation-free convention to unsupported rays.
    """
    n=len(c.pts)-1
    i,a,k=track_components(f,c,motion)
    j,b,h=track_components(after,cam,motion)
    require(np.array_equal(i,j),"flow support changed")
    kind=np.maximum(k,h)
    masks={"surface":kind==0,"extension":kind==1,"unknown":kind==2}
    counts={name:np.bincount(i[use],minlength=n) for name,use in masks.items()}
    counts["switched"]=np.bincount(i[k!=h],minlength=n)
    u=motion["capture"]
    alt=np.flatnonzero(masks["unknown"])
    pts=u[np.flatnonzero(u[:,9]>0)[alt],1:5]
    def audit(f,c,error):
        stats=track_summary(i,error,n)
        if len(alt):
            for lo in range(0,len(alt),65536):
                sl=slice(lo,lo+65536)
                rows=alt[sl]
                e,_,ok=flow_error(f,c,i[rows],pts[sl],free_ray=np.ones(len(rows),bool))
                require(ok.all() and np.isfinite(e).all(),"lost angular support")
                error[rows]=e
            angle=track_summary(i,error,n)
        else:angle=stats
        stats.update(angular=angle["median"],angular_change=angle["change"],angular_high=angle["high"])
        mag=np.linalg.norm(error,axis=1)
        for name,use in masks.items():
            med=grouped_percentile(i[use],mag[use],n,.5)
            stats[name]=np.where(counts[name]>=20,med,np.nan)
        return stats
    return audit(f,c,a),audit(after,cam,b),counts


def motion_table(item,out,trial,cfg,ctx,state,proof,fit):
    pg,k,m,_,w,f,c,sha=item
    name=pg+"/"+k+".npz"
    path=out/"continuous"/name
    source=trial/"fit"/name
    require(digest(path)==proof[name] and digest(source)==fit[name],"different motion input")
    cam,after=rt.installed(ctx,cfg,item,source,state)
    motion=arrays(path)
    require(str(motion["source"])==w["source_sha256"] and str(motion["camera"])==sha
            and np.array_equal(motion["tb"],w["tb"]),"other background video")
    base,candidate,counts=range_metrics(f,c,after,cam,motion)
    velocity=motion["velocity"]
    speed=np.linalg.norm(velocity[:,:4],axis=1)
    with np.load(source) as z:
        jumps=z.get("jumps",np.zeros(len(speed),bool))
        held=z.get("held",np.zeros(len(speed),bool))
        seed=z.get("edge_seed",np.zeros((len(c.pts),3)))
    for j,(t,u) in enumerate(zip(c.pts,c.pts[1:])):
        r=dict(programme=pg,shot=k,mount=m,pts=t,next_pts=u,tb_num=w["tb"][0],tb_den=w["tb"][1],
               repeat=int(cam.time[j]==cam.time[j+1]),support=base["n"][j],cells=int(velocity[j,5]),has_masks=int(motion["visible"][j]),
               speed=speed[j],observed=int(motion["observed"][j]),used_jump=int(jumps[j]),held=int(held[j]),
               end_prior=int(bool(np.any(seed[j:j+2]))))
        r.update({h+"_points":v[j] for h,v in counts.items()})
        for prefix,data in (("before",base),("after",candidate)):
            for h in ("median","high","change","angular","angular_change","angular_high","surface","extension","unknown"):r[prefix+"_"+h]=data[h][j]
            r[prefix+"_dx"],r[prefix+"_dy"]=data["offset"][j]
        yield r


def movement_rows(data):
    """Stratify by image motion, including unsupported intervals in the full ledger."""
    b=defaultdict(list)
    for r in data:
        speed=r["speed"]
        tail=r["support"]>0 and np.isfinite(speed)
        for h,flag in (("all",True),("steady",tail and speed<=1.5),("pan",tail and speed>=12.),
                       ("independent",not r.get("repeat",False)),("repeat",r.get("repeat",False)),
                       ("jump",r["used_jump"]),("observed",r["observed"]),("endpoint",r["end_prior"])):
            if not flag:continue
            for metric in ("median","high","change","angular","angular_change","angular_high","surface","extension","unknown"):
                if "before_"+metric not in r:continue
                k=r["programme"],r["shot"],r["mount"],h+"_"+metric
                b[k].append((r["before_"+metric],r["after_"+metric]))
    return list(unit_table({k:np.array(v) for k,v in b.items()}))


def continuous(ctx,job,cfg,out,trial,dest,workers):
    from concurrent.futures import ThreadPoolExecutor
    proof=read(out/"continuous"/"files.json")
    replay=read(trial/"replay.json")
    require(digest(trial/"proposal.json")==replay["proposal"],"changed trajectory")
    state=np.array(read(trial/"proposal.json")["state"])
    rows_=[]
    pending={}
    n=0
    def one(item):
        return list(motion_table(item,out,trial,cfg,ctx,state,proof,replay["files"]))
    with ThreadPoolExecutor(workers) as pool:
        for item in cv.items(ctx,job):
            name=item[0]+"/"+item[1]+".npz"
            n+=len(item[6].pts)-1
            pending[name]=pool.submit(one,item)
        for name,task in pending.items():rows_.extend(task.result())
    require(len(rows_)==n and set(pending)==set(proof),"missing background pairs")
    csv_file(dest/"flow.csv",rows_)
    result=movement_rows(rows_)
    csv_file(dest/"flow_summary.csv",result)
    return rows_,result




def interval_support(out,trial,name,z,mask,spans):
    """Independently annotate the exact historical rows of every sustained alert.

    A flag stays in the table even when a different material can be identified.
    The highlighted labels require repeated evidence on a majority of the
    high-error rows. Counts also expose incomplete, weaker and mixed support.
    """
    if not spans:return
    n=int(z["primary"])
    feedback=np.zeros(n,np.uint16)
    if "test_index" in mask:
        idx=mask["test_index"]
        feedback[idx[mask["test_wall"]]]|=4
        feedback[idx[mask["test_mark"]]]|=8
    feedback[mask["index"]]|=mask["reason"].astype(np.uint16)
    if "panel_index" in mask:
        i=mask["panel_index"]
        ok=mask["panel_repeat"]
        for flag,bit in ((1,16),(2,32)):
            feedback[i[ok&(mask["panel_problem"]==flag)]]|=bit
    confirmed=np.zeros(n,bool)
    baseline=np.full(n,np.nan)
    evidence=np.full(n,np.nan)
    with np.load(trial/"direct"/name) as fit:
        for h in ("native","neighbours"):
            require(digest(out/h/name)==str(fit[h+"_proof"]),"other alert source")
            with np.load(out/h/name) as u:
                if not len(u["base"]):continue
                idx=np.flatnonzero((u["kind"]==lr.HISTORY)&u["confirmed"])
                if not len(idx):continue
                j=u["id"][idx]
                require((j>=0).all() and (j<n).all() and np.array_equal(z["frame"][j],u["frame"][idx])
                        and np.array_equal(z["labels"][z["pid"][j]],u["label"][idx]),
                        "different historical arc addresses")
                confirmed[j]=True
                baseline[j]=u["base"][idx]+u["shift"][idx]
                evidence[j]=fit[h+"_error"][idx]+u["shift"][idx]
    length=len(z["pts"])
    code=z["pid"][:n].astype(np.int64)*length+z["frame"][:n]
    order=np.argsort(code)
    sorted_code=code[order]
    for r in spans:
        pid=int(r["pid"])
        t=np.array([int(r[h]) for h in ("first_pts","last_pts")])
        j=np.searchsorted(z["pts"],t)
        require(np.array_equal(z["pts"][j],t),"shifted alert")
        lo,hi=np.searchsorted(sorted_code,pid*length+j+[0,1])
        rows=order[lo:hi]
        require(len(rows)==int(r["observations"]) and r["name"]==z["labels"][pid],"other alert membership")
        high=rows[abs(z["err"][rows])>=6.]
        # Recoveries retain the counts at the same original addresses.
        selected=high if r["flag"]=="persistent" else rows
        h=feedback[selected]
        repeats=confirmed[selected]
        v=evidence[selected[repeats]]
        old=dict(photos_ring=int(((h&4)>0).sum()),photos_mark=int(((h&8)>0).sum()),
                 photos_rail=int(((h&16)>0).sum()),photos_print=int(((h&32)>0).sum()))
        identified=int(((h&60)>0).sum())
        if r["flag"]!="persistent":
            group=r["flag"]
        elif identified>len(h)/2:group="other_material"
        elif len(v)>len(h)/2 and np.median(abs(v))>=6.:group="supported_arc_residual"
        elif len(v)>len(h)/2:group="supported_arc"
        elif ((h&3)>0).sum()>len(h)/2:group="prior_assignment"
        else:group="unresolved"
        yield dict(**r,category=group,selected=len(h),over_six=len(high),conflicts=identified,
                   prior_rows=int(((h&3)>0).sum()),confirmed_arcs=len(v),
                   arc_frames=len(np.unique(z["frame"][selected[repeats]])),
                   original_arc_p50=np.median(abs(baseline[selected[repeats]])) if len(v) else None,
                   revised_arc_p50=np.median(abs(v)) if len(v) else None,**old)


def evidence(ctx,job,cfg,out,trial,dest):
    from . import ptz_panel_rows as pr
    proposal=read(trial/"proposal.json")
    state=np.array(proposal["state"])
    ledger="material_conflicts" if "material_conflicts/files.json" in proposal["proof"] else "identity"
    proof=read(out/ledger/"files.json")
    files=read(trial/"replay.json")["files"]
    alerts=[]
    evidence=[]
    panels=[]
    scores={}
    for item in cv.items(ctx,job):
        pg,k,m,_,_,f,_,_=item
        name=pg+"/"+k+".npz"
        path=trial/"fit"/name
        alarm=path.with_name(k+"_spans.csv")
        require(digest(path)==files[name] and digest(alarm)==files[pg+"/"+alarm.name]
                and digest(out/ledger/name)==proof[name],"different alert evidence")
        z=arrays(path)
        mask=arrays(out/ledger/name)
        key=dict(programme=pg,mount=m,shot=k)
        for record in interval_support(out,trial,name,z,mask,rows(alarm)):
            alerts.append(dict(programme=pg,mount=m,**record))
        if ledger=="material_conflicts":
            cam,_=rt.installed(ctx,cfg,item,path,state)
            line,check,points=pr.audit(out,name,f,cam,z,mask)
            panels.append(dict(**key,**line))
            evidence.extend(dict(**key,**r) for r in points)
            for h,a in check.items():scores[pg,k,m,h]=a
    summary=list(unit_table(scores))
    csv_file(dest/"alert_support.csv",alerts)
    if panels:
        csv_file(dest/"panel_checks.csv",panels)
        csv_file(dest/"panel_rows.csv",evidence)
        csv_file(dest/"panel_scores.csv",summary)
    return alerts,panels,evidence,summary


def stripe_readings(packet):
    """Same original row, independent strips. Preserve masked and ambiguous reads."""
    if "stripe_idx" not in packet:return
    z={k:packet["stripe_"+k] for k in ("idx","frame","uv","norm","label","station","flags","base")}
    ids=z["idx"]
    part=dict(index=ids,frame=z["frame"],path=z["label"],uv=z["uv"].copy(),station=z["station"],
          state=np.zeros(len(ids),np.uint8),original=z["base"],offset=np.full(len(ids),np.nan))
    visible=np.flatnonzero(z["flags"]==3)
    part["state"][visible]=1
    if not len(visible):return part
    require(np.array_equal(visible,packet["stripe_read_index"]),"different stripe packet")
    used=packet["stripe_read_used"]
    v=visible[used]
    if not len(v):return part
    shift=packet["stripe_read_centre"][used]
    part["offset"][v]=shift
    part["uv"][v]+=shift[:,None]*z["norm"][v]
    require(np.allclose(part["uv"][v],packet["stripe_read_xy"],atol=1.e-6,rtol=0),"new stripe position")
    obs=packet["stripe_read_measurements"][used]
    width=obs[:,:,2].mean(1)
    # Same isolation test as the independent grid. Proximity is measured
    # at the re-read position, never at the fitted trial prediction.
    room=(packet["stripe_read_depth"]>=0.)&(packet["stripe_read_nearest"]>=width*.5+4.)
    part["state"][v]=2
    clean=room&(abs(obs[:,0,0]-obs[:,1,0])<=1.)&(obs[:,:,1].min(1)>=4.)
    part["state"][v[room]]=3
    part["state"][v[clean]]=4
    part["state"][v[clean&(abs(shift)<=2.)]]=5
    return part


def stripe_packet(item,out,proof):
    pg,k,_,_,w,f,c,sha=item
    name=pg+"/"+k+".npz"
    files=proof[name]["files"]
    require(set(files)=={str(i)+".npz" for i in range(0,len(c.pts),128)},"missing original stripes")
    blocks=[]
    for file in sorted(files,key=lambda p:int(p[:-4])):
        base=int(file[:-4])
        src=out/"neighbours"/pg/k/file
        require(digest(src)==files[file],"changed stripe read")
        with np.load(src)as z:
            require(str(z["camera"])==sha and np.array_equal(z["pts"],c.pts[base:base+128])
                    and str(z["source"])==w["source_sha256"] and np.array_equal(z["tb"],w["tb"]),
                    "different physical stripe source")
            q=stripe_readings(z)
            if q:blocks.append(q)
    if blocks:return {h:np.concatenate([q[h]for q in blocks])for h in blocks[0]}


def reproject_stripes(item,cam,after,z,data):
    from .ptz_geometry import residuals
    n=int(z["primary"])
    i=data["index"]
    require(((i>=0)&(i<n)).all() and len(np.unique(i))==len(i)
            and np.array_equal(z["frame"][i],data["frame"]) and np.array_equal(z["pid"][i],data["path"])
            and np.array_equal(z["base"][i],data["original"]),"other stripe rows")
    out=np.full((len(i),2),np.nan)
    use=data["state"]>=2
    ids=i[use]
    if not len(ids):return out
    a=dict(row=ids,keep=np.ones(len(ids),bool),path=data["path"][use],frame=data["frame"][use],
            uv=data["uv"][use],radius=np.full(len(ids),np.inf),station=data["station"][use],
            fixed=np.zeros(len(ids),bool))
    for j,(g,c) in enumerate(((item[5],item[6]),(after,cam))):
        r=residuals(g,a,c,init=a["station"] if j==0 else z["station"][ids])
        require(np.isfinite(r["err"]).all(),"original stripe projection lost")
        out[use,j]=r["err"]
    return out


def stripe_review(ctx,job,cfg,out,trial,dest,workers):
    """Review all original straight-ice observations, including rejected searches."""
    from concurrent.futures import ThreadPoolExecutor
    state=np.array(read(trial/"proposal.json")["state"])
    source=out/"neighbours"/"sources.json"
    proof=read(source)
    def one(item):
        pg,k,m=item[:3]
        name=pg+"/"+k+".npz"
        s=stripe_packet(item,out,proof)
        if s is None:return [],[]
        path=trial/"fit"/name
        cam,after=rt.installed(ctx,cfg,item,path,state)
        with np.load(path)as fit:
            z={h:fit[h] for h in ("primary","frame","pid","base","station","labels","err","pts","profiled")}
        v=reproject_stripes(item,cam,after,z,s)
        a=s["index"]
        t=s["state"]
        before,final=z["profiled"][a],z["err"][a]
        base=dict(programme=pg,shot=k,mount=m)
        groups=[]
        alerts=[]
        for pid in np.unique(s["path"]):
            same=s["path"]==pid
            for scope,good in (("found",same&(t>=2)),("isolated",same&(t>=4)),
                               ("confirmed",same&(t==5)),("difficult",same&(t>=4)&(abs(before)>=6.))):
                if not good.any():continue
                for kind,x in (("original",np.c_[before[good],final[good]]),("reread",v[good])):
                    groups.append(dict(**base,pid=pid,label=z["labels"][pid],scope=scope,method=kind,
                        **rt.change(x)))
        for r in rows(path.with_name(k+"_spans.csv")):
            pid=int(r["pid"])
            j,h=np.searchsorted(z["pts"],[int(r["first_pts"]),int(r["last_pts"])])
            select=(s["path"]==pid)&(s["frame"]>=j)&(s["frame"]<=h)
            if not select.any():continue
            sel=select&(abs(final)>=6.) if r["flag"]=="persistent" else select
            use=sel&(t>=4)
            x=v[use]
            alerts.append(dict(**base,pid=pid,label=r["name"],flag=r["flag"],first_pts=r["first_pts"],
                       last_pts=r["last_pts"],peak_pts=r["peak_pts"],selected=sel.sum(),registered=int(r["observations"]),
                       frames=len(np.unique(s["frame"][use])),masked=(sel&(t==0)).sum(),failed=(sel&(t==1)).sum(),
                       ambiguous=(sel&(t==2)).sum(),weak=(sel&(t==3)).sum(),confirmed=(sel&(t==5)).sum(),
                       supported_high=int((abs(x[:,1])>=6.).sum()),
                       before=np.median(abs(x[:,0])) if len(x) else np.nan,
                       after=np.median(abs(x[:,1])) if len(x) else np.nan,clear=use.sum()))
        return groups,alerts
    groups=[]
    checks=[]
    with ThreadPoolExecutor(workers) as pool:
        for a,b in pool.map(one,cv.items(ctx,job)):
            groups.extend(a);checks.extend(b)
    csv_file(dest/"stripe_scores.csv",groups)
    csv_file(dest/"stripe_alerts.csv",checks)
    total=sum(r["n"]for r in groups if r["scope"]=="isolated" and r["method"]=="reread")
    return dict(input=digest(source),isolated=int(total),intervals=len(checks))

def alert_key(r):
    return (r["programme"],r["shot"],int(r["pid"]),int(r["first_pts"]),int(r["last_pts"]))


def match_alerts(spans,checks,*,assay):
    """Join a word part or an edge only to the same path and native exposures.

    A translated word supplies context for a stroke, not its individual normal.
    Keep the signed boundary estimator and both phase conventions separate.
    """
    by=defaultdict(list)
    for span in spans:
        key=alert_key(span)
        by[key[:3]].append(key)
    matched=defaultdict(lambda:defaultdict(list))
    for q in checks:
        pg,k,t=q["programme"],q["shot"],int(q["pts"])
        if assay=="word":
            if int(q["stable"])!=1:continue
            ids=set(map(int,q["pids"].split("|")))
            cols=("before","after")
        elif assay=="trace":
            ids=[int(q["pid"])]
            cols=("before","after","mid_before","mid_after")
        else:
            require(assay=="edge","unknown print measurement")
            if int(q["supported"])<9:continue
            ids=[int(q["pid"])]
            cols=("adaptive_before","adaptive_after","half_before","half_after")
        for pid in ids:
            for key in by.get((pg,k,pid),()):
                if key[3]<=t<=key[4]:
                    v=np.array([q[h] for h in cols],float)
                    if np.isfinite(v[:2]).all():matched[key][t].append(abs(v))
    for key,hits in matched.items():
        a=np.array([np.median(x,axis=0) for x in hits.values()])
        yield key,(len(a),*np.median(a,axis=0))


def alert_report(alerts,dest,recipe,*,letters=None):
    """Keep every historical flag and add the repeatable source checks beside it."""
    import csv
    from collections import Counter
    checks={}
    for assay,path,active in (("word",letters or dest/"lettering.csv",recipe.get("letter_motion")),
            ("edge",dest/"colour_edges.csv",recipe.get("colour")),
            ("trace",dest/"column_edges.csv",recipe.get("columns"))):
        if active:
            with path.open(encoding="utf-8-sig") as stream:
                checks[assay]=dict(match_alerts(alerts,csv.DictReader(stream),assay=assay))
    other={}
    keys={alert_key(r) for r in alerts}
    require(len(keys)==len(alerts),"duplicate historical span")
    for h,mode in (("stripes","stripe"),("rails","rail")):
        if recipe.get(h):
            for r in rows(dest/(mode+"_alerts.csv")):
                key=alert_key(r)
                require(key in keys and key not in other,"unbound alert support")
                other[key]=mode,r
    report=[]
    for a in alerts:
        key=alert_key(a)
        n=int(a["exposures"])
        data=dict(a)
        for assay,table in checks.items():
            hit=table.get(key)
            extra={"trace":("mid_before","mid_after"),"edge":("half_before","half_after"),"word":()}
            cols=("frames","before","after")+extra[assay]
            for i,col in enumerate(cols):
                data[assay+"_"+col]=hit[i] if hit else 0 if i==0 else None
        data.update(context="none",frames_checked=0,points_checked=0,check_before=None,check_after=None)
        def set_check(mode,frames,samples,before,after):
            if int(frames)>0:
                require(0<int(frames)<=n and int(samples)>=int(frames),"invalid alert support")
                data.update(context=mode,frames_checked=int(frames),points_checked=int(samples),
                            check_before=float(before),check_after=float(after))
        if key in other:
            mode,r=other[key]
            require(a["flag"]==r["flag"] and a["name"]==r["label"],"wrong alert material")
            if mode=="stripe":
                data.update(stripe_confirmed=int(r["confirmed"]),stripe_high=int(r["supported_high"]))
                set_check("line",r["frames"],r["clear"],r["before"],r["after"])
            else:
                data.update(rail_physical_before=r["physical_before"],rail_physical_after=r["physical_after"],
                            rail_visible_before=r["edge_before"],rail_visible_after=r["edge_after"])
                set_check("band",r["frames"],r["matched"],r["band_before"],r["band_after"])
        elif int(a.get("arc_frames",0)):
            set_check("arc",a["arc_frames"],a["confirmed_arcs"],a["original_arc_p50"],a["revised_arc_p50"])
        else:
            # Prefer independent full colour traces when they also cover a majority.
            for mode in ("trace","edge","word"):
                hit=checks.get(mode,{}).get(key)
                if hit and (not data["frames_checked"] or hit[0]>data["frames_checked"]):
                    set_check(mode,hit[0],hit[0],*hit[1:3])
                    if hit[0]*2>n and hit[0]>=3:break
        mode=data["context"]
        complete=data["frames_checked"]>=3 and data["frames_checked"]*2>n
        if mode in ("line","arc","band"):
            complete=complete and data["points_checked"]*2>int(a["selected"])
        if int(a["conflicts"])*2>int(a["selected"]):
            status="other_material"
        elif not complete:
            status="partial" if data["frames_checked"] else "unseen"
        elif data["check_after"]>=6.:
            status="high"
        elif data["check_after"]>=data["check_before"]+1.:
            status="increased"
        elif data["check_after"]<=data["check_before"]-1.:
            status="improved"
        else:
            status="similar"
        data.update(majority=int(complete),review=status)
        report.append(data)
    csv_file(dest/"alert_review.csv",report)
    return report,{flag:dict(Counter(r["review"] for r in report if r["flag"]==flag))
                   for flag in sorted({r["flag"] for r in report})}
