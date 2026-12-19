"""Return a confirmed depth conflict to a whole-installation bundle.

All cameras on a mount use the same physical increment. The per-shot blocks
come from the original source packet, including material stations outside the
alert. Additional measurements never replace the original rows.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from . import ptz_autofit as auto, ptz_bundle as bundle, ptz_candidate as policy
from . import ptz_joint_repair as joint, ptz_local_fit as local, ptz_recovery as recovery
from .ptz_local_zoom import station_replay
from ..review import ptz_dual_grid as dual, ptz_replay as replay, ptz_batch as batch
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_audit import save_json
from ..review.ptz_acceptance import table


def requests(item, step, horizon):
    """Paired contours and linked multi-grid windows. Never dispatch unpaired arcs."""
    evidence = item.get("corroborated", {})
    for row in evidence.get("routes", ()):
        if row["route"] != "projection_conflict":
            continue
        for name in row["materials"]:
            matched = [u for u in evidence["units"] if u["material"] == name
                       and u["reason"].startswith("ring_") and u["first_pts"]>=row["first_pts"]
                       and u["last_pts"]<=row["last_pts"]]
            if matched:
                ticks = sorted({t for u in matched for t in range(u["first_pts"],u["last_pts"]+1,step)})
                yield dict(reason="ring_tips", material=name, ticks=ticks, first_pts=ticks[0],
                           last_pts=ticks[-1], local_gap=row["domains"][-1]["capacity"]["station_gap"])
    rails = [u for u in item.get("joint",{}).get("units",())
             if u["reason"]=="rail_offset" and u.get("source")=="primary"
             and u["grid_count"]==2 and u["support"]>=2]
    for u in rails:
        if u.get("capacity",{}).get("station_gap",0.) <= 1.e-6:
            continue
        for other in rails:
            if other["material"]!=u["material"] or other["route"]!="joint":
                continue
            gap = max(u["first_pts"],other["first_pts"])-min(u["last_pts"],other["last_pts"])
            if 0 < gap <= horizon:
                for window in (u, other):
                    yield dict(reason="rail_offset",material=window["material"],first_pts=window["first_pts"],
                               last_pts=window["last_pts"],ticks=list(range(window["first_pts"],window["last_pts"]+1,step)),
                               local_gap=window.get("capacity",{}).get("station_gap",0.))


def targets(w, b, it, root, windows):
    """Re-establish signed physical targets and retain every reason a measurement was rejected."""
    f,c,k = b.f,b.c,b.k
    cold = root/"initial"/(k+".pixels.npz")
    require(digest(cold)==it["initial"]["ledger"],"modified original target packet")
    q = replay.arrays(cold)
    pairs = {(int(i), str(q["band_labels"][int(p)])): (int(p),l,r,x,y)
             for i,p,l,r,x,y in q.get("tip_pairs",())}
    groups = [dict(reason=r["reason"],material=r["material"],ids=np.searchsorted(c.pts,r["ticks"]))
              for r in windows]
    reread = joint.ring_repeat(w,f,c,dict(q=q),groups)
    src = root/"supplement"/(k+".npz")
    require(digest(src)==it["supplement"]["sha256"],"modified rail sites")
    with np.load(src) as z:
        fixed = {key:z[key] for key in ("frame","side","pid","station","uv","rings")}
    rail_ids = [i for g in groups if g["reason"]=="rail_offset" for i in g["ids"]]
    scans = dual.native_rails(w,f,c,rail_ids)
    details = dual.station_changes(fixed,scans) if scans is not None else {}
    ledgers = []
    if scans is not None:
        selected = root/it["selected"]/(k+".pixels.npz")
        require(digest(selected)==it["final"]["ledger"],"modified rail camera ledger")
        p = replay.arrays(selected)
        pos, side = np.divmod(p["rail_use"][p["rail_valid"]],2)
        xy = p["rail_uv"][pos,side].copy()
        xy[:,1] += joint.rail.SIGNS[side]*p["rail_values"][p["rail_valid"],0]
        ledgers = [dict(frame=p["rail_frame"][pos],side=side,pid=p["rail_path"][side],
                        station=p["rail_station"][pos],uv=xy),fixed,dual.valid_rails(scans)]
    samples, records = [], []
    for window,g in zip(windows,groups):
        name = window["material"]
        for i,t in zip(g["ids"],window["ticks"]):
            require(c.pts[i]==t,"unknown source tick")
            log = dict(pts=t,material=name,reason=g["reason"],status="unavailable")
            records.append(log)
            if g["reason"]=="ring_tips":
                entry = reread.get((name,i),{})
                log["profiles"] = entry
                if (i,name) not in pairs:
                    continue
                pid,l,r,x,y = pairs[i,name]
                contours = entry.get("measured")
                rows = np.asarray([row for row,flag in zip(q["tips"],q["tip_reason"])
                                   if flag=="direct" and int(row[0])==i and int(row[9])==pid])
                if len(rows)!=2:
                    continue
                uv = rows[:,3:5]+rows[:,10:12]
                xyz = f.at(f.keys[pid],rows[:,2])[0]
                proj = c.project(f.core,np.full(2,i),xyz)
                require(not proj["status"].any(),"lost original endpoint")
                shift = uv[:,0]-proj["uv"][:,0]
                dx = float(np.mean(shift))
                log.update(pair=dx,chord=float((x+y)/2),state=entry.get("state"))
                if contours is None or abs(dx-contours)>5. or (not getattr(b,"verification",False) and
                        auto.ring_disagreement(*shift,x,y,contours)):
                    log["status"]="identity_conflict"
                    continue
                normal = np.tile([1.,0.],(2,1))
                samples.append((i,xyz,uv,normal,log,8.,float(np.sign(dx)*max(abs(dx),abs(contours)))))
            else:
                j = ("top","bottom").index(name)
                detail = details.get((int(i),j),{})
                log.update(detail)
                members = []
                for ledger in ledgers:
                    use = (ledger["frame"]==i)&(ledger["side"]==j)
                    if use.sum()<3:
                        continue
                    args = [ledger[h][use] for h in ("frame","pid","station","uv")]
                    xyz,n,_,e = joint.rail.rail_projection(f,c,*args,0.,w["metres"])
                    y = float(np.median(e))
                    near = np.argsort(abs(e-y),kind="stable")[:max(2,int(sum(abs(e-y)<=.30)))]
                    members.append((i,xyz[near],args[3][near],n[near],log,4.,y))
                delta = [u[-1] for u in members]
                log.update(measured=delta)
                if (len(delta)!=3 or np.ptp(delta)>1.5 or min(delta)*max(delta)<=0 or
                        detail.get("identity") not in ("same_stations","membership_change")):
                    log["status"]="identity_conflict"
                    continue
                samples.extend(members)
            log["status"]="direct"
    return samples,records


def response(b, rows):
    """PTZ spline and shared head, in the same units as BundleShot.linearize."""
    B,err,_ = local.matrix(b.c,b.c,b.f,b.mag,rows)
    shared = []
    for vec in np.diag(b.units)*1.e-4:
        def project(sign):
            trial = replace(b.c,rig=bundle.mount(b.c.rig,sign*vec))
            p = trial.project(b.f.core,rows["frame"],rows["xyz"])
            require(not p["status"].any(),"bundle chart projection")
            return p["uv"]
        shared.append(np.sum((project(1.)-project(-1.))*rows["n"],axis=1)/2.e-4)
    return sparse.hstack([B,np.column_stack(shared)],format="csr"),err


def equations(b,samples,cold,opposed):
    rows = []
    for i,xyz,uv,n,_,limit,delta in samples:
        rows.append(dict(frame=np.full(len(xyz),i),xyz=xyz,n=n,uv=uv,
                         mass=np.ones(len(xyz)),base=np.zeros(len(xyz))))
    group = np.repeat(np.arange(len(rows)),[len(x["frame"]) for x in rows])
    B,_ = response(b,{k:np.concatenate([r[k] for r in rows]) for k in rows[0]})
    y = np.array([r[-1] for r in samples])
    limit = np.array([r[-2] for r in samples])
    pool = sparse.csr_matrix((np.sign(y[group])/np.bincount(group)[group],
                             (group,np.arange(len(group)))),shape=(len(rows),len(group)))
    active = np.unique([s[0] for s in samples])
    z = dict(cold,normal=b.normal,station=b.station)
    original = auto.anchors(b.f,b.a,z)
    ids = np.isin(original["frame"],active)
    keep = {k:v[ids] for k,v in original.items()}
    A,e = response(b,keep)
    old = abs(keep["base"])
    guard = np.r_[opposed,opposed[b.a["fixed"]]][ids]
    cap = np.where(guard,np.minimum(old,abs(e))+.243,np.minimum(old+.965,np.where(old<2.,3.97,np.inf)))
    return pool@B,abs(y)-limit,A,np.minimum(0.,-cap-e),np.maximum(0.,cap-e)

def condense(H,g,keep):
    """Eliminate exactly the off-window PTZ increments, keeping all head parameters."""
    free = np.setdiff1d(np.arange(len(g)), keep)
    a = H[keep][:,keep].toarray()
    if not len(free):
        return a,g[keep],free,np.empty((0,len(keep)+1))
    b = H[free][:,keep].toarray()
    cond = -splu(H[free][:,free].tocsc()).solve(np.c_[g[free],b])
    reduced = a+b.T@cond[:,1:]
    return (reduced+reduced.T)/2,g[keep]+b.T@cond[:,0],free,cond


def station_mask(w,k,f,a,pts):
    file = w["out"]/"automatic"/"response"/(k+".directions.csv")
    return recovery.disputed_stations(f,a,dict(r=dict(pts=pts),directions=table(file) if file.exists() else []))


def restart(w,root,k,it,windows,units):
    from ..review.ptz_comparison import replace_camera
    path = root/it["selected"]/(k+".npz")
    require(digest(path)==it["final"]["camera"],"changed pre-bundle winner")
    cam = replace_camera(path)
    b = bundle.BundleShot(w,k,restart=cam)
    b.f.core.motion_projection_threads = 1
    require((b.a["weight"]>0.).all() and b.a["keep"].all(),"bundle missing original observations")
    b.units = units
    z = replay.arrays(path)
    b.station,b.normal = z["station"],z["normal"]
    require(str(z["data_sha256"])==digest(b.file),"new upstream packet")
    n = cam.ctrl.size
    (H,g),cost = b.linearize(np.zeros(n),cam.rig,np.zeros(len(units)),reduce=False)
    raw = dict(shot=k,previous=it["selected"],observations=len(b.station),camera=it["final"]["camera"],
               normal_cost=float(cost),links=int(sum(b.flow_links)),windows=windows)
    heads = n+np.arange(len(units))
    retained = heads
    constraints = None
    if windows:
        samples,direct = targets(w,b,it,root,windows)
        raw["direct"] = direct
        if samples:
            cold = replay.arrays(root/"initial"/(k+".npz"))
            opp = station_mask(w,k,b.f,b.a,cam.pts)
            T,y,A,l,h = equations(b,samples,cold,opp)
            retained = np.unique(np.r_[T.indices,A.indices,heads])
            constraints = T[:,retained],y,A[:,retained],l,h
            for row in direct:
                pick = np.array([s[4] is row for s in samples])
                if pick.any():
                    row["need"] = float(y[pick].max())
                    row["addresses"] = np.flatnonzero(pick).tolist()
    reduced,grad,free,conditional = condense(H,g,retained)
    return dict(raw=raw,cam=cam,H=reduced,g=grad,free=free,held=retained,conditional=conditional,
                eq=constraints,mag=b.mag,units=units)


def solve_group(parts,units,*,protected=False):
    """Joint normal equations with one physical head and all exposure corrections."""
    m = len(units)
    n = m+sum(len(p["g"])-m for p in parts)
    H = np.zeros((n,n))
    g = np.zeros(n)
    H[:m,:m] = 240.*np.eye(m)
    bound = sparse.eye(n,format="csr")[:m]
    # The existing two-sigma installation trust region includes readout.
    lower,upper = [np.full(m,sign*2.) for sign in (-1.,1.)]
    offset = m
    targets,needs = [],[]
    for p in parts:
        length = len(p["g"])-m
        ix = np.r_[offset+np.arange(length),np.arange(m)]
        offset += length
        p["ix"] = ix
        H[np.ix_(ix,ix)] += p["H"]
        if not protected:
            g[ix] += p["g"]
        expand = sparse.csr_matrix((np.ones(len(ix)),(np.arange(len(ix)),ix)),shape=(len(ix),n))
        if protected and "guards" in p:
            J,left,right = p["guards"]
            bound = sparse.vstack((bound,J@expand),format="csr")
            lower,upper = np.r_[lower,left],np.r_[upper,right]
        if p["eq"] is None:
            continue
        T,y,A,l,h = p["eq"]
        targets.append(T@expand)
        needs.append(y)
        bound = sparse.vstack((bound,A@expand),format="csr")
        lower,upper = np.r_[lower,l], np.r_[upper,h]
    if not targets:
        return None,dict(decision="identity_review")
    T,need = sparse.vstack(targets,format="csr"),np.concatenate(needs)
    check = joint.capacity(bound,lower,upper,T,need)
    report = dict(required=float(need.max()),rows=len(need),active_controls=n-m,
                  linear_bound=check[0] if check else None,head_columns=m)
    dx = local.constraints_qp(sparse.csr_matrix(H),g,bound,lower,upper,T,np.maximum(0.,need+.10),
                              penalty=5000.)
    if dx is None:
        return None,dict(report,decision="incomplete_system")
    report.update(head=dx[:m].tolist(), predicted_shortfall=float(max(0.,np.max(need-T@dx))))
    change = units*dx[:m]
    rig = bundle.mount(parts[0]["cam"].rig,change)
    trials = {}
    for p in parts:
        x = dx[p["ix"]]
        q = p["raw"]
        old = p["cam"]
        full = np.empty(old.ctrl.size+m)
        full[p["held"]] = x
        full[p["free"]] = p["conditional"] @ np.r_[0. if protected else 1.,x]
        trials[q["shot"]] = replace(old,ctrl=old.ctrl+full[:-m].reshape(-1,3)/p["mag"],rig=rig)
        if p["eq"] is not None:
            A,y,*_ = p["eq"]
            resid = y-A@x
            for row in q["direct"]:
                if row.get("addresses"):
                    row["predicted_excess"] = float(np.max(resid[row["addresses"]]))
    return trials,report


def inspect_group(w,root,out,parts,items,trials,*,collect=False):
    """Evaluate the whole nonlinear projection, even after the first failed sibling."""
    f = auto.field(w)
    f.core.motion_projection_threads = 1
    risks = []
    save = {}
    for part in parts:
        entry = part["raw"]
        k = entry["shot"]
        it = items[k]
        parent,c = part["cam"],trials[k]
        sample = auto.model_samples(c,f)
        if sample["invalid"].any():
            risks.append((k,"invalid"))
            continue
        from .ptz_resection import lens_domain
        domain = lens_domain(c.rig,np.exp(sample["ptz"][:,:,2]).ravel())[0]
        entry["lens_margin"] = float(domain.min())
        if domain.min()<.35:
            risks.append((k,"lens_domain"))
            continue
        src = root/"initial"
        a,_,_ = replay.packet(dict(w,solution=src),k)
        z = replay.arrays(src/(k+".npz"))
        observed = station_replay(f,a,parent,z["station"])
        replayed = station_replay(f,a,c,z["station"])
        bad = recovery.window_guard(z["err"],observed["err"],replayed["err"],station_mask(w,k,f,a,c.pts))
        mv = replay.motion(w,k,c,f)
        prior = replay.motion(w,k,parent,f)
        peak = lambda x: float(np.nanmax(x["flow_median"])) if np.isfinite(x["flow_median"]).any() else None
        entry.update(crossings=int(bad.sum()),prior_flow=peak(prior),trial_flow=peak(mv),
                     original_p95=float(np.percentile(abs(observed["err"]),95)),
                     trial_p95=float(np.percentile(abs(replayed["err"]),95)))
        if bad.any():
            risks.append((k,"station"))
            if collect:
                # Add observed violating faces to the next solve. The columns
                # outside the active block follow their Schur conditional at
                # the incumbent. No gradient step is forced in this retry.
                mask = station_mask(w,k,f,a,c.pts)
                guard = np.r_[mask,mask[a["fixed"]]]
                rows = auto.anchors(f,a,dict(z,normal=observed["normal"]))
                ids = np.r_[bad,bad[a["fixed"]]]
                batch_rows = {h:val[ids] for h,val in rows.items()}
                b = SimpleNamespace(c=parent,f=f,mag=part["mag"],units=part["units"])
                A,e = response(b,batch_rows)
                reduced = A[:,part["held"]].toarray()+A[:,part["free"]]@part["conditional"][:,1:]
                orig = abs(batch_rows["base"])
                cap = np.where(guard[ids],np.minimum(orig,abs(e))+.243,
                               np.minimum(orig+.965,np.where(orig<2.,3.97,np.inf)))
                part["guards"] = sparse.csr_matrix(reduced),np.minimum(0.,-cap-e),np.maximum(0.,cap-e)
        if np.any(prior["flow_valid"]&~mv["flow_valid"]) or np.any(
                (mv["flow_median"]>1.5)&(mv["flow_median"]>prior["flow_median"])):
            risks.append((k,"motion"))
        save[k+"_rig"],save[k+"_ctrl"] = c.rig,c.ctrl
        save[k+"_crossed"] = np.flatnonzero(bad)
        if entry["windows"]:
            shot = SimpleNamespace(k=k,f=f,c=c,verification=True)
            _,records = targets(w,shot,it,root,entry["windows"])
            # For a rail retry, recompute primary grid colours at the trial too.
            if any(r["reason"]=="rail_offset" for r in records):
                from ..review.ptz_pixels import people
                from ..review.ptz_rail_profiles import scan,detect_rows,SIGNS
                boxes,clock = people(w,c.pts)
                require(np.array_equal(clock,c.pts),"group mask clock")
                cfg = joint.auto.visual.policy(w)
                grid = scan(w,f,c,boxes,cfg["hud"] if cfg else w["hud"])
                hit = detect_rows(grid)
                loc,side = np.divmod(grid["use"],2)
            for old,new in zip(entry["direct"],records,strict=True):
                require(old["pts"]==new["pts"] and old["material"]==new["material"],"group tick")
                if new["reason"]=="rail_offset":
                    j = ("top","bottom").index(new["material"])
                    take = (side==j)&hit["valid"]&(c.pts[grid["frame"][loc]]==new["pts"])
                    readings = new.get("measured",[])
                    if take.sum()>=3 and len(readings)==3:
                        readings[0] = float(np.median(SIGNS[j]*hit["values"][take,0]))
                    else:
                        new["status"]="missing"
                    excess = max(map(abs,readings),default=np.inf)-4.
                else:
                    v = new.get("profiles",{}).get("measured")
                    excess = max(abs(new.get("pair",np.inf)),abs(v) if v is not None else np.inf)-8.
                if not np.isfinite(excess) or new["status"]!="direct" or excess>=0.:
                    risks.append((k,"target"))
                old["trial_excess"] = float(excess) if np.isfinite(excess) else None
                old["trial"] = new
    file = out/("step.npz" if collect else "protected.npz")
    auto.save_arrays(file,**save)
    return sorted(set(risks)),digest(file)

def confirm(w,k,it,candidate,rig,label):
    """Only attempt publication after exact remeasurement and the ordinary full-shot gates."""
    root = w["out"]/"automatic"
    f,a,seed,c,before = joint.cold_context(w,k,it)
    z = replay.arrays(root/"initial"/(k+".npz"))
    z.update(station_replay(f,a,candidate,z["station"]))
    z.update(rig=candidate.rig,ctrl=candidate.ctrl,first=candidate.first,dt=candidate.dt,
             parent_camera=it["final"]["camera"])
    dest = auto.variant(w,label)
    auto.save_arrays(auto.camera_path(dest,k),**z)
    proposal,after = auto.check_trial(w,k,f,a,seed,c,before,dest,dict(parent=it["selected"]),shared_rig=rig)
    it["trials"][label] = proposal
    if proposal["decision"]!="accept":
        return None
    old = batch.raw_values(root,k,it["selected"],it["final"],before["alarm_px"])
    new = auto.signals(after)
    parent = replay.arrays(root/it["selected"]/(k+".pixels.npz"))
    region = local.direct_print(parent,c.pts,before["alarm_px"])
    current = local.direct_print(after["extra"],c.pts,before["alarm_px"])
    if (joint.harm(old,new)[1] or joint.harm(region,current)[1] or
            joint.harm(auto.signals(before),new)[1] or joint.blocked_intervals(before,after,c.pts)):
        proposal["decision"]="cohort_trade"
        return None
    if not policy.audit_secondary(w,k,f,before,proposal,root,label):
        return None
    from ..review.ptz_comparison import replace_camera
    base = replace_camera(root/it["selected"]/(k+".npz"))
    fixed = before["supplement"]
    second,extra = [policy.replay_supplement(w,f,p,fixed) for p in (base,candidate)]
    path = root/"supplement"/(k+".disagreement.ice.npz")
    additions = {}
    if it["joint"].get("grid"):
        require(digest(path)==it["joint"]["grid"],"changed paired ice")
        grid = replay.arrays(path)
        for prior in (False,True):
            v = joint.physical_columns(f,a,grid,legacy_grid=prior)
            initial,final = [dual.ice_values(f,p,grid,v) for p in (base,candidate)]
            if not policy.nontrading(initial,final):
                proposal["decision"]="cohort_ice"
                return None
            if not prior:
                second.update(initial)
                extra.update(final)
            label_grid = "legacy" if prior else "ice"
            if it["joint"].get(label_grid):
                file = root/"supplement"/(k+".disagreement."+label_grid+".csv")
                require(digest(file)==it["joint"][label_grid],"changed paired readings")
                additions[label_grid] = table(file)
                for row in additions[label_grid]:
                    key = row["reason"],row["material"],int(row["pts"])
                    if key not in final:
                        proposal["decision"]="cohort_missing"
                        return None
                    row["final"] = final[key][0]
                    if prior:
                        row["corrected"] = extra.get(key,(None,))[0]
    windows = joint.probe_windows(local.intervals(before),old,second,c.pts)
    left = joint.probe_native(w,f,a,base,parent,fixed,windows)[0]
    right = joint.probe_native(w,f,a,candidate,after["q"],fixed,windows)[0]
    previous = joint.confirmation(windows,old,second,left)
    updated = joint.confirmation(windows,new,extra,right)
    if (not policy.nontrading(second,extra) or not policy.nontrading(left,right) or
            any(x-y for x,y in zip(previous,updated))):
        proposal["decision"]="cohort_grid"
        return None
    return before,additions


def publish(w,items,parts,trials,label):
    root = w["out"]/"automatic"
    rig = parts[0]["cam"].rig
    candidate = next(iter(trials.values())).rig
    require(all(np.array_equal(cam.rig,candidate) for cam in trials.values())
            and len(candidate)==len(rig),"inconsistent installation")
    updates = {k:confirm(w,k,items[k],cam,candidate,label) for k,cam in trials.items()}
    if any(r is None for r in updates.values()):
        for k,v in updates.items():
            if v is not None:
                items[k]["trials"][label]["decision"]="sibling_regression"
        return False
    for k,(before,additions) in updates.items():
        it = items[k]
        it["selected"] = label
        it["final"] = it["trials"][label]["verification"]
        for grid,rows in additions.items():
            file = root/"supplement"/(k+".disagreement."+grid+".csv")
            file.replace(file.with_suffix(".incumbent.csv"))
            auto.csv_file(file,rows)
            it["joint"][grid]=digest(file)
        if "ice" in additions:
            it["joint"]["ice_version"]=label
        policy.publish_guards(before,label,it,root,k,before["alarm_px"])
        policy.final_secondary(w,k,f=auto.field(w),before=before,root=root,result=it)
    return True


def retry(w,items,*,audit=None):
    """A single common step per installation, then a guarded solve at the previous winner."""
    from ..review.ptz_comparison import replace_camera
    root = w["out"]/"automatic"
    by_mount = defaultdict(dict)
    step = w["step"]
    horizon = step*max(1,round(.1*w["tb"][1]/(step*w["tb"][0])))
    for k,it in items.items():
        spans = {(u["reason"],u["material"],u["first_pts"],u["last_pts"]):u
                 for u in requests(it,step,horizon)}
        by_mount[it["mount"]][k] = list(spans.values())
    for mount,roster in by_mount.items():
        if not any(roster.values()):
            continue
        dest = (audit if audit is not None else root/"rebundle")/mount
        dest.mkdir(exist_ok=True,parents=True)
        entry = dict(mount=mount,requests=roster,attempts=[],decision="keep")
        first = next(iter(roster))
        rig = replace_camera(root/items[first]["selected"]/(first+".npz")).rig
        if len(rig)!=43 or not all("joint" in items[k] for k in roster):
            entry["reason"]="other_lens_chart_or_unverified_sibling"
        else:
            units = bundle.head_scales(w["metres"])
            units[13] = min(units[13],(.018-abs(rig[37]))*.5)
            require(units[13]>0.,"head timing support")
            parts = [restart(w,root,k,items[k],spans,units) for k,spans in roster.items()]
            require(all(np.array_equal(p["cam"].rig,rig) for p in parts),"inconsistent restart")
            for guarded in (False,True):
                trials,check = solve_group(parts,units,protected=guarded)
                name = "joint_protected_head" if guarded else "joint_head"
                check["name"] = name
                entry["attempts"].append(check)
                if trials is None:
                    break
                risks,sha = inspect_group(w,root,dest,parts,items,trials,collect=not guarded)
                check.update(step_sha256=sha,risks=risks)
                save_json(dest/(name+".json"),dict(check=check,shots=[p["raw"] for p in parts]))
                check["record"] = digest(dest/(name+".json"))
                print(mount,name,"bound",check["linear_bound"],"vetoes",len(risks),flush=True)
                if not risks and audit is None and publish(w,items,parts,trials,name):
                    entry["decision"] = name
                    break
                if not any("guards" in p for p in parts):
                    break
        save_json(dest/"result.json",entry)
        for k in roster:
            items[k]["rebundle"] = dict(mount=mount,decision=entry["decision"],sha256=digest(dest/"result.json"))
