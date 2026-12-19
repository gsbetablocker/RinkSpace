"""Cross-view signed observations. Keep the physical station and acquisition path of every read."""

from __future__ import annotations

import numpy as np

from . import ptz_grazing as gr, ptz_rail_profiles as rail, ptz_replay as replay
from .ptz_comparison import replace_camera
from .ptz_inputs import digest, require
from ..session import ptz_joint_repair as joint
from ..session.ptz_experiment import save_arrays


def vertical(f, cam, unit, frame, path, s, uv, origin, row):
    """Express an observed minus predicted normal offset as a vertical intercept at its x."""
    xyz = np.empty((len(frame),3))
    direct = np.empty_like(xyz)
    for j in np.unique(path):
        take = path==j
        xyz[take], direct[take] = f.at(f.keys[j],s[take])
    p = cam.project(f.core, frame, xyz, jac=True)
    J = p["jacobian_xyz"]
    t = np.einsum("nij,nj->ni", J, direct)
    ok = (p["status"]==0) & (abs(t[:,0])>1.e-6)
    slope = np.divide(t[:,1], t[:,0], out=np.zeros(len(t)), where=ok)
    ok &= abs(slope)<=1.
    scale = (J[:,1]-slope[:,None]*J[:,0])/(1000.*unit)
    dx, dy = (uv-p["uv"]).T
    err = np.where(ok,dy-slope*dx,np.nan)
    return np.column_stack((frame, path, s, row, np.full(len(s),origin), uv, p["uv"],
                            slope, err, xyz*unit, scale))


FIELDS = "frame path station row origin x y px py slope error X Y Z jx jy jz".split()


def records(f, cam, unit, a, z, q):
    # Use original detector positions, not the adjusted camera's projected observations.
    paths = list(f.paths.values())
    typ = np.zeros(len(paths), int)
    for i, path in enumerate(paths):
        if path["layer"]=="ice" and path["kind"]==0:
            typ[i] = 1
        if path["layer"]=="advertisement":
            if ".top_edge" in f.keys[i]:
                typ[i] = 2
            if ".bottom_edge" in f.keys[i]:
                typ[i] = 3
        if path["kind"]==7 and path["label"] in rail.LABELS:
            typ[i] = 4+rail.LABELS.index(path["label"])
    groups = []
    for k in range(1,6):
        ids = np.flatnonzero(typ[a["path"]]==k)
        if len(ids):
            groups.append(vertical(f,cam,unit,a["frame"][ids],a["path"][ids],
                                   z["station"][ids],a["uv"][ids],k,ids))
    if "pid" in q:
        v = joint.physical_columns(f,a,q)
        if v is not None:
            take = (v["branch"]==0) & v["unique"]
            if take.any():
                obs = {h:v[h][take] for h in ("frame","x","y","station","pid")}
                e,s,_ = gr.replay(f,cam,q,obs)
                valid = np.isfinite(e)
                if valid.any():
                    uv = np.c_[obs["x"],obs["y"]]
                    groups.append(vertical(f,cam,unit,obs["frame"][valid],v["code"][take][valid],
                                           s[valid],uv[valid],6,v["index"][take][valid]))
    loc, side = np.divmod(q["rail_use"],2)
    for j in (0,1):
        ix = np.flatnonzero((side==j) & q["rail_valid"])
        if not len(ix):
            continue
        src = loc[ix]
        uv = q["rail_uv"][src,j].copy()
        uv[:,1] += rail.SIGNS[j]*q["rail_values"][ix,0]
        groups.append(vertical(f,cam,unit,q["rail_frame"][src],np.full(len(src),q["rail_path"][j]),
                               q["rail_station"][src],uv,7+j,ix))
    return np.vstack(groups) if groups else np.empty((0,len(FIELDS)))


def packet(root, k, item, f, unit, field_signature, out):
    path = root/"automatic"/item["selected"]/(k+".npz")
    pix = path.with_suffix(".pixels.npz")
    raw = root/(k+"_final_data.npz")
    require(digest(path)==item["final"]["camera"] and digest(pix)==item["final"]["ledger"]
            and digest(raw)==item["data"],"source packet changed "+k)
    cam = replace_camera(path)
    z,a,q = [replay.arrays(h) for h in (path,raw,pix)]
    require(str(a["field_sha256"])==field_signature==str(q["field_sha256"])
            and str(q["camera_sha256"])==item["final"]["camera"]
            and np.array_equal(a["pts"],cam.pts[a["frame"]]) and np.array_equal(cam.pts,q["pts"])
            and a["keep"].all() and np.all(a["weight"]>0),"source geometry/clock "+k)
    points = records(f,cam,unit,a,z,q)
    pose = cam.pose(f.core,cam.time)
    require(not pose["status"].any(),"invalid camera "+k)
    save_arrays(out,fields=np.array(FIELDS), points=points, words=q.get("words",np.empty(0)),
                labels=np.array([p["label"] for p in f.paths.values()]), pts=cam.pts,
                mount=item["mount"],camera=item["final"]["camera"],field=field_signature, data=item["data"],
                fx=pose["fx"].ravel(), position=pose["centre"]*unit, ledger=item["final"]["ledger"])
    return len(points)


def closest(frame,x,other,columns,radius):
    """Nearest column in the *same* exposure. Reject uncovered positions."""
    if not len(other):
        return np.full(len(frame),-1,int)
    sites = 4096.*other+columns
    order = np.argsort(sites)
    v = 4096.*frame+x
    idx = np.searchsorted(sites[order],v)
    a,b = order[np.maximum(0,idx-1)], order[np.minimum(len(order)-1,idx)]
    hit = np.where(abs(v-sites[a])<abs(v-sites[b]),a,b)
    return np.where((other[hit]==frame)&(abs(columns[hit]-x)<=radius),hit,-1)


def ledges(f,cam,frame,x,q,unit):
    from .ptz_panel_height import curve

    near = closest(frame,x,q["rail_frame"],q["rail_uv"][:,0,0],140.)
    initial = q["rail_station"][np.maximum(near,0)] if len(q["rail_station"]) else np.zeros(len(x))
    top,base = [curve(f,cam,f.keys[j],initial,frame,x,unit) for j in rail.rails(f)]
    good = (near>=0)&top.valid&base.valid&(base.y>top.y+35.)
    result = dict(top=top.y, top_station=top.s, top_x=top.xyz[:,0]*unit, top_y=top.xyz[:,1]*unit,
                  dz=top.dz, tilt=top.slope, bottom=base.y, surface=good, panel=np.full(len(x),-1,int),
                  ad_station=np.full(len(x),np.nan), ad=np.full(len(x),np.nan), angle=np.zeros(len(x)))
    for j,key in enumerate(f.keys):
        path = f.paths[key]
        if path["kind"]!=8 or ".bottom_edge" not in key:
            continue
        se = np.asarray(path["vertices"])[:,0]
        if abs(se[-1]-se[0])<1.e-7:
            continue
        p = (top.s-se[0])/(se[-1]-se[0])
        ix = np.flatnonzero(good & (p>=0.) & (p<=1.))
        if not len(ix):
            continue
        e = curve(f,cam,key,p[ix],frame[ix],x[ix],unit)
        keep = e.valid & (e.s>.004) & (e.s<.996)
        hit = ix[keep]
        result["panel"][hit] = j
        result["ad_station"][hit] = e.s[keep]
        result["ad"][hit] = e.y[keep]
        result["angle"][hit] = e.slope[keep]
    return result


def band_centres(luma):
    """Read the same de-skewed profiles two ways. Keep both edges and failure codes."""
    count = len(luma)
    raw = luma[:,None]
    axis = np.full((count,2),50.)
    args = raw,np.arange(count),np.zeros(count,int),axis,np.zeros_like(axis)
    half = gr.wide_band(*args,detrend=True)
    peak = gr.edges(*args,False)
    e1,e2 = half["edges"]-50.,peak["edges"]-50.
    agree = (half["flags"]==0) & (peak["flags"]==0) & (abs((e1-e2).mean(1))<=1.5)
    return dict(half=e1, gradient=e2, half_flags=half["flags"], gradient_flags=peak["flags"],
                mean_contrast=half["contrast"].mean(1), agree=agree)


def capture(w, k, f, cam, q, names, dest):
    """Direct column comparisons from native planes including steep stripes on the other mounts."""
    import cv2
    from .ptz_inputs import frames
    from .ptz_pixels import people
    from .ptz_profiles import footprint
    from .ptz_transverse import strip
    from .ptz_panel_height import print_edge
    from .ptz_visual_check import policy

    unit = w["metres"]
    masks,stamp = people(w,cam.pts)
    require(np.array_equal(stamp,cam.pts),"wrong occlusion clock")
    hud = (policy(w) or {"hud":w["hud"]})["hud"]
    parts = []
    for j,key in enumerate(f.keys):
        path = f.paths[key]
        if path["kind"]!=0 or path["label"] not in names:
            continue
        loc = gr.addresses(f,cam,key,0.,max_slope=.75)
        if loc is not None:
            parts.append(np.c_[loc["frame"],loc["col"],np.full(len(loc["frame"]),j),loc["station"][:,0],
                               loc["y"][:,0],loc["slope"][:,0]])
    meta = dict(pts=cam.pts, tb=w["tb"], field=w["field"], source=w["source_sha256"],
                camera=q["camera_sha256"], mask=digest(w["mask"]), labels=np.array([p["label"] for p in f.paths.values()]))
    if not parts:
        save_arrays(dest,**meta,frame=np.empty(0,int))
        return 0
    u = np.vstack(parts)
    u = u[np.argsort(u[:,0],kind="stable")]
    frame,col,path = u[:,:3].astype(int).T
    s,y,slope = u[:,3:].T
    x = gr.X[col]
    rows = ledges(f,cam,frame,x,q,unit)
    length = len(x)
    raw = np.zeros((length,3,101),np.uint16)
    ice_clear = np.zeros(length,bool)
    board_raw = np.zeros((length,3,3,len(rail.U)),np.uint8)
    print_raw = np.zeros((length,3,3,65),np.uint8)
    board_clear, print_clear = np.zeros((2,length),bool)
    bounds = np.searchsorted(frame,np.arange(len(cam.pts)+1))
    for i, planes, gate in frames(w,cam.pts):
        ids = np.arange(*bounds[i:i+2])
        if not len(ids) or not masks[i]:
            continue
        hide = list(hud)+list(masks[i])+([gate["xy_bounds"]] if gate else [])
        dy = 51+np.ceil(23*abs(slope[ids]))
        clear = (y[ids]>dy)&(y[ids]<1079-dy)&~footprint(np.c_[x[ids],y[ids]],np.c_[dy*0+24,dy],hide)
        loc = ids[clear]
        if len(loc):
            dx = np.arange(-7,8)[None,:]+np.array([-16,0,16])[:,None]
            yy = y[loc,None,None]+slope[loc,None,None]*dx
            map_y = yy[:,:,:,None]+np.arange(-50,51)
            map_x = np.broadcast_to((x[loc,None,None]+dx)[:,:,:,None],map_y.shape)
            grid = np.stack([map_x,map_y],axis=-1).astype("f").reshape(-1,101,2)
            val = cv2.remap(planes[0],grid,None,cv2.INTER_LINEAR)
            raw[loc] = val.reshape(len(loc),3,15,101).sum(2,dtype=np.uint16)
            ice_clear[loc] = True
        for name,angle,ok,data,cross,v in [
            ("top","tilt",board_clear,board_raw,rail.X,rail.U),
            ("ad","angle",print_clear,print_raw,np.array([-4.,0.,4.]),np.arange(-32,33))]:
            mid = np.c_[x[ids],rows[name][ids]+.5*(v[-1]+v[0])]
            size = np.array([10.,np.ptp(v)*.5+5])
            take = (mid-size>=0.).all(1)&(mid+size<[1919,1079]).all(1)
            loc = ids[take & ~footprint(mid,size,hide) & rows["surface"][ids]]
            if not len(loc):
                continue
            centre = np.c_[x[loc],rows[name][loc]]
            tangent = np.c_[np.ones(len(loc)),rows[angle][loc]]
            grid = centre[:,None,None]+tangent[:,None,None]*cross[None,:,None,None]+np.c_[v*0,v]
            data[loc] = strip(planes,grid)
            ok[loc] = True

    results = []
    for lo in range(0,length,1536):
        sl = slice(lo,lo+1536)
        h = band_centres(raw[sl])
        ref = rail.detector(board_raw[sl],True,rows["bottom"][sl]-rows["top"][sl])
        flag,delta = print_edge(print_raw[sl])
        results.append(dict(h, top_valid=ref["valid"]&board_clear[sl], blue=ref["values"][:,0],
                            thickness=ref["values"][:,2], print_valid=(flag==0)&print_clear[sl],
                            print_reason=flag, print_delta=delta))
    stats = {h:np.concatenate([r[h] for r in results]) for h in results[0]}
    stats["agree"] &= ice_clear
    # Reject adjacent wide-line projections that could explain the same dark band.
    same = frame*len(gr.X)+col
    conflict = np.zeros(length,bool)
    order = np.lexsort((y,same))
    pairs = (np.diff(same[order])==0)&(np.diff(y[order])<35.)
    conflict[order[:-1][pairs]] = True
    conflict[order[1:][pairs]] = True
    err = (stats["half"]+stats["gradient"]).mean(1)*.5
    coords = vertical(f,cam,unit,frame,path,s,np.c_[x,y+err],9,np.arange(length))
    save_arrays(dest,**meta,**rows,**stats,frame=frame,path=path,col=col,ice_clear=ice_clear,
                board_clear=board_clear,print_clear=print_clear,conflict=conflict,coords=coords,
                fields=np.array(FIELDS),luma=raw)
    return int(np.sum(stats["agree"] & ~conflict))


def design(f, unit, cam, a, z, names):
    """All selected line observations. Keep the normal or, for fixed positions, both axes."""
    row = []
    for material,label in enumerate(names):
        j, = [h for h,path in enumerate(f.paths.values()) if path["label"]==label and path["kind"]==0]
        ix = np.flatnonzero(a["path"]==j)
        if not len(ix):
            continue
        key = f.keys[j]
        position = f.exact(key,np.array([0.,1.]))
        delta = position[1,:2]-position[0,:2]
        across = np.r_[-delta[1],delta[0],0.]/np.linalg.norm(delta)
        frame = a["frame"][ix]
        s = z["station"][ix]
        xyz = f.exact(key,s)
        q = cam.project(f.core,frame,xyz,jac=True)
        require(not q["status"].any() and np.max(abs(a["uv"][ix]-q["uv"]-z["duv"][ix]))<1.e-6,
                "cannot reproduce line "+label)
        fixed = a["fixed"][ix]
        normal = z["normal"][ix].copy()
        normal[fixed] = [1.,0.]
        normal = np.vstack([normal, np.tile([0.,1.], (fixed.sum(),1))])
        i = np.r_[np.arange(len(frame)),np.flatnonzero(fixed)]
        signed = (z["duv"][ix[i]]*normal).sum(1)
        response = np.einsum("nij,ni->nj",q["jacobian_xyz"][i],normal)/(1000*unit)
        row.append(np.c_[np.full(len(i),material),frame[i],ix[i],s[i],signed,response@across,response[:,2],
                         fixed[i],a["weight"][ix[i]]])
    return np.vstack(row) if row else np.empty((0,9))


def estimate(points, group, n, *, depth=False):
    """Fit line-normal shifts of both ends, optionally allowing a shared apparent marking plane."""
    from scipy.optimize import lsq_linear
    label,fr,ix,s,e,jx,jz,fixed,mass = points.T
    col = label.astype(int)
    X = np.zeros((len(points),2*n+int(depth)))
    i = np.arange(len(points))
    X[i,2*col] = jx*(1.-s)
    X[i,2*col+1] = jx*s
    if depth:
        X[:,-1] = jz
    # Equalize shots for each material. Give duplicated rows in one exposure a single vote.
    block = group*n+col
    stamps = block*(int(fr.max())+1)+fr.astype(int)
    _,inv = np.unique(stamps,return_inverse=True)
    weight = mass**2
    require((weight>0).all() and np.isfinite(X).all(),"unusable line weight")
    weight /= np.bincount(inv,weight)[inv]
    weight /= np.bincount(block,weight)[block]
    coef = np.zeros(X.shape[1])
    lower = np.full(len(coef),-np.inf)
    upper = np.full(len(coef),np.inf)
    if depth:
        upper[-1]=0.
    for _ in range(40):
        mult = weight/np.maximum(1.,abs(e-X@coef)/2.)
        H = X.T @ (mult[:,None]*X)
        g = X.T @ (mult*e)
        require(np.linalg.matrix_rank(H)==len(coef),"unidentified line parameter")
        B = np.linalg.cholesky(H).T
        result = lsq_linear(B,np.linalg.solve(B.T,g),bounds=(lower,upper))
        require(result.success,"line solve")
        delta = max(abs(result.x-coef))
        coef = result.x
        if delta<1.e-5:
            break
    return coef


def displaced(f,unit,names,coef):
    """Isolated optical overlay. Never change the contact plane or the registered paths."""
    from copy import copy
    g = copy(f)
    g.paths,g.tables = f.paths.copy(),{}
    require(len(coef) in (2*len(names),2*len(names)+1) and np.isfinite(coef).all(),"line coefficients")
    for i,label in enumerate(names):
        key, = [h for h,p in f.paths.items() if p["label"]==label and p["kind"]==0]
        path = f.paths[key]
        pos = np.asarray(path["parameters"],float).reshape(2,3).copy()
        a,b = pos[1,:2]-pos[0,:2]
        dv = np.array([-b,a])/np.hypot(a,b)
        pos[:,:2] += np.array(coef[i*2:i*2+2])[:,None]*dv/(1000*unit)
        if len(coef)%2:
            pos[:,2] += coef[-1]/(1000*unit)
        g.paths[key] = dict(path,parameters=pos.ravel().tolist())
    return g


def compare_shot(w, root, f, k, item, names, variants):
    """Run every material revision on the identical selected rig and measured stations."""
    from . import ptz_batch as batch, ptz_motion_report as report, ptz_motion_trial as trial
    from .ptz_audit import save_json
    from .ptz_report import csv_file
    from ..session import ptz_autofit as auto, ptz_candidate as policy
    from ..session.ptz_local_zoom import station_replay

    a,seed,cam = replay.packet(w,k)
    source = w["out"]/"automatic"
    z = replay.arrays(auto.camera_path(w,k))
    require(str(z["data_sha256"])==item["data"] and digest(auto.camera_path(w,k))==item["final"]["camera"],
            "selected camera changed")
    old = batch.raw_values(source,k,item["selected"],item["final"],
                           (w.get("print_groups") or {}).get("alarm_px",4.),restore=True)
    old["r"].update(replay.motion(w,k,cam,f),final=z["err"])
    policy.restore(w,k,f,cam,old,item)
    original = auto.signals(old)
    baseline = auto.issues(w,{k:item})
    step = w["step"]
    rows = {}
    path_labels = np.asarray([v["label"] for v in f.paths.values()])
    outside = ~np.isin(a["path"],np.flatnonzero(np.isin(path_labels,names)))
    for name,coefficients in variants.items():
        dest = root/"automatic"/name
        dest.mkdir(exist_ok=True,parents=True)
        candidate = displaced(f,w["metres"],names,coefficients)
        current = station_replay(candidate,a,cam,z["station"])
        require(np.allclose(current["duv"][outside],z["duv"][outside],rtol=0.,atol=1.e-6),
                "unexpected change outside tested materials")
        trial.save_camera(dest,k,cam,z,item["final"]["camera"],current)
        after = auto.inspect(dict(w,solution=dest),k,candidate,a,seed,cam)
        require(np.array_equal(after["r"]["flow_median"],old["r"]["flow_median"],equal_nan=True),
                "unchanged camera changed raw motion")
        new = auto.signals(after)
        issues = trial.current_windows(w,k,item,root,name)
        fixed = batch.resolved_windows(trial.direct(baseline),original,new,step)
        status = {int(row["pts"]):row["status"] for row in after["tables"][0]}
        counts = report.burden(baseline,issues,status,fixed,step)
        ref = abs(z["err"])
        cur = abs(current["err"])
        crossed = (ref<4.) & (cur>=4.)
        severe = crossed & (ref<2.)
        returned = (ref>=4.) & (cur<4.)
        alarm = trial.signal_ticks(trial.direct(issues),step)-trial.signal_ticks(trial.direct(baseline),step)
        material = auto.material_guard(a,z["err"],current["err"],cam.pts)
        secondary = policy.replay_supplement(w,candidate,cam,old["supplement"])
        failures = dict(primary=trial.risk_rows(original,new), secondary=trial.risk_rows(old["secondary"],secondary),
                        material=material, direct=sorted(alarm), crossed=np.flatnonzero(crossed).tolist(),
                        severe=np.flatnonzero(severe).tolist(),
                        downgraded=[int(r["pts"]) for r in old["tables"][0] if r["status"]=="clear"
                                    and status[int(r["pts"])]!="clear"])
        save_json(dest/(k+".risks.json"),failures)
        csv_file(dest/(k+".repairs.csv"),fixed)
        rows[name] = dict(shot=k,arm=name,**counts,**{"risk_"+h:len(v) for h,v in failures.items()},
                          returned=int(returned.sum()), verification=after["info"], baseline=item["final"]["camera"],
                          trial=digest(root/"variants.json"), files=trial.measurements(dest,k))
        print(k,name,counts["exposures"],int(crossed.sum()),len(failures["primary"]),flush=True)
    save_json(root/(k+".json"),rows)
    return rows
