"""Evaluate isolated trial cameras against the original review queue and fixed addresses."""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from ..session import ptz_autofit as auto, ptz_motion_fit as fit
from ..session.ptz_reconstruct import prepare
from . import ptz_batch as batch, ptz_motion_trial as trial, ptz_replay as replay, ptz_transfer_check as transfer
from .ptz_acceptance import table
from .ptz_audit import save_json
from .ptz_comparison import replace_camera
from .ptz_geometry import field
from .ptz_inputs import digest, read, require
from .ptz_report import csv_file
from .ptz_ring_audit import audit_root
from .ptz_ring_replay import exposure_set, visits


def source(w, k, item):
    return batch.raw_values(w["out"]/"automatic", k, item["selected"], item["final"],
                            (w.get("print_groups") or {}).get("alarm_px", 4.))


def burden(old, now, status, repairs, step):
    """Compare both the operational queue and a queue retaining every incomplete window."""
    def keys(rows):
        return exposure_set(trial.direct(rows), step)

    orig, current = keys(old), keys(now)
    unpaid = keys([r for r in repairs if r["status"] != "resolved"])
    exits = Counter(status[t] for _,_,t in orig-current)
    total = auto.workload(now,step)[0]
    fixed = visits(current | unpaid, step)
    return dict(**visits(current,step), checks=total["review_exposures"], intervals=total["review_intervals"],
                added=len(current-orig), removed=len(orig-current), retained_exposures=fixed["exposures"],
                retained_visits=fixed["visits"], resolved=sum(r["status"]=="resolved" for r in repairs),
                to_clear=exits["clear"], to_weak=exits["weak"], to_check=exits["check"],
                weak=sum(s=="weak" for s in status.values()), clear=sum(s=="clear" for s in status.values()))


def patch_checks(f, cam, patches, events, intervals):
    """Reuse the actual observed displacements, with fixed identities even when a refit moves the search."""
    observations = fit.patch_rows(cam, f, patches)
    err = fit.patch_residual(cam, f, observations)
    group = defaultdict(list)
    for r, (x,y) in zip(patches,err,strict=True):
        if r["selection"]!="contrast" and float(r["axis_ratio"])>=.01:
            group[int(r["pts"])].append(dict(x=float(r["x"]),dx=-x,dy=-y))
    result = []
    for event, interval in zip(events,intervals,strict=True):
        t = int(event["pts"])
        require(t==int(interval["pts"]) and int(event["next_pts"])==int(interval["next_pts"]),
                "patch interval changed")
        state = transfer.motion_state(group[t])
        result.append(dict(shot=event["shot"], pts=t, next_pts=int(interval["next_pts"]),
                           flow_px=interval["flow_px"], curvature_px=interval["curvature_px"],
                           matches=len(group[t]), baseline=event["preferred_state"],
                           baseline_px=event["preferred_median_px"], state=state["state"],
                           median_px=state.get("median_px"), alarm=int(interval["alarm"])))
    return result


def dual_changes(old, new, step):
    def indexed(rows):
        out = {}
        for r in rows:
            addr = r["reason"],r["material"],int(r["pts"])
            out[addr] = dict(r, limit=float(r["limit"]), pts=addr[2],
                             **{h:float(r[h]) if r[h] not in ("",None) else np.nan for h in ("first","second")})
        return out

    a, b = indexed(old), indexed(new)
    past, present = [trial.signal_ticks(transfer.paired_windows(x.values(),step),step) for x in (a,b)]
    missing = {key for key in past if key not in b or not np.isfinite([b[key]["first"],b[key]["second"]]).all()}
    crossings = set()
    for key in a.keys() & b.keys():
        for h in ("first","second"):
            if abs(a[key][h]) < a[key]["limit"] <= abs(b[key][h]):
                crossings.add((*key,h))
    return dict(new=sorted(present-past), missing=sorted(missing), crossings=sorted(crossings))


def fresh(w, k, item, f, cam, folder, old_grid, events, fixed):
    _, grid = transfer.grid_measurements(w, f, k, item)
    alarms = dual_changes(old_grid,grid,w["step"])
    transfer.transitions({}, [], [], fixed, grid, w["step"])
    alarms["unconfirmed"] = [r["first_pts"] for r in fixed if r.get("grid_verdict","supported")!="supported"]
    motion, patches = transfer.ad_motion(w,k,item,f,cam,fit.advertisements(f))
    alarms["motion"] = []
    for u,v in zip(events,motion,strict=True):
        if (u["preferred_state"]!="repeat" and v["preferred_state"]=="repeat" or
                u["preferred_state"]=="repeat" and v["preferred_state"]=="sparse"):
            alarms["motion"].append(int(v["pts"]))
    save_json(folder/(k+".secondary.json"),alarms)
    for name, rows in (("grids",grid),("motion",motion),("patches",patches)):
        csv_file(folder/(k+"."+name+".csv"),rows)
    return sum(map(len,alarms.values()))


def eligible(base, row):
    return (row["safe"] and not row["crossed"] and not row["new_motion"] and
            all(row[h]<=base[h] for h in ("exposures","visits","checks","intervals","retained_exposures","retained_visits"))
            and row["exposures"]<base["exposures"])


def assess(arg):
    w, out, k, item, grid, patches, events = arg
    cv2.setNumThreads(1)
    f = field(w)
    f.core.motion_projection_threads = 1
    step = w["step"]
    old = auto.issues(w,{k:item})
    original = source(w,k,item)
    records = read(out/(k+".json"))
    rows, repairs, details = {}, [], []
    for name in ["baseline", *records]:
        record = records.get(name, {})
        root = out/"automatic"/name
        active = "verification" in record
        version = dict(item, selected=str(root), final=record["verification"]) if active else item
        folder = w["out"]/"automatic"/version["selected"]
        path = folder/(k+".npz")
        if active:
            require(trial.measurements(root,k)==record["files"] and digest(path)==record["verification"]["camera"],
                    "changed candidate "+k)
        observations = source(w,k,version) if active else original
        windows = auto.issues(w,{k:version}) if active else old
        status = {int(r["pts"]):r["status"] for r in table(folder/(k+".exposures.csv"))}
        fixed = batch.resolved_windows(trial.direct(old),original,observations,step)
        metrics = burden(old,windows,status,fixed,step)
        cam = replace_camera(path)
        require(list(status)==cam.pts.tolist(),"trial exposure ledger")
        results = patch_checks(f,cam,patches,events,table(folder/(k+".intervals.csv")))
        details.extend(dict(r,arm=name) for r in results)
        change = sum(r["state"]=="repeat" and r["baseline"]!="repeat" for r in results)
        if name=="baseline":
            require(all(r["state"]==r["baseline"] for r in results),"patch replay disagreement")
        row = rows[name] = dict(shot=k, arm=name, **metrics, decision=record.get("decision","baseline"),
                                safe=record.get("safe",False), new_motion=change,
                                motion=sum(r["alarm"] for r in results), repeat=sum(r["state"]=="repeat" for r in results),
                                crossed=record.get("crossed",0), restored=record.get("restored",0),
                                **{"risk_"+h:v for h,v in record.get("risks",{}).items()},
                                review_pass=False, fresh_risks=None)
        if row["decision"]=="accept" and not row["crossed"]:
            row["fresh_risks"] = fresh(w,k,version,f,cam,root,grid,events,fixed)
            row["review_pass"] = eligible(rows["baseline"], row) and row["fresh_risks"]==0
        repairs.extend(dict(r, arm=name) for r in fixed)
    print(k, [name for name,r in rows.items() if r["review_pass"]], flush=True)
    return k, rows, repairs, details


def sum_rows(rows):
    keys = ("visits","exposures","checks","intervals","added","removed","retained_exposures",
            "retained_visits","resolved","to_clear","to_weak","to_check","weak","clear","motion","repeat",
            "new_motion","crossed","restored","risk_trajectory","risk_station","risk_primary","risk_clear")
    return {h:sum(row.get(h,0) for row in rows) for h in keys}


def choose(rows):
    passing = [r for r in rows.values() if r["review_pass"]]
    if not passing:
        return "baseline"
    return min(passing,key=lambda r:(r["retained_exposures"], r["exposures"], r["visits"],
                                     r["checks"], -r["clear"], r["motion"]))["arm"]


def assemble(w, out, selected, info):
    package = replay.arrays(w["out"]/"export/camera.npz")
    for k,name in selected.items():
        item = info["shots"][k]
        if name=="baseline":
            continue
        folder = out/"automatic"/name
        record = read(out/(k+".json"))[name]
        require(record["verification"]["camera"]==digest(folder/(k+".npz")), "changed selection "+k)
        with np.load(folder/(k+".npz")) as data:
            require(str(data["parent_camera"])==item["final"]["camera"], "foreign parent "+k)
            for target,source_key in (("pts","pts"),("times","time"),("rig","rig")):
                require(np.array_equal(package[k+"_"+target],data[source_key]),"rig or clock changed "+k)
            for target,source_key in (("controls","ctrl"),("first","first"),("dt","dt")):
                package[k+"_"+target] = data[source_key]
    path = out/"candidate.npz"
    auto.save_arrays(path, **package)
    with np.load(path) as saved:
        require(all(np.array_equal(saved[h],v) for h,v in package.items()),"candidate archive mismatch")
    return digest(path)


def report(out, data):
    totals = data["totals"]
    labels = {"baseline":"当前工作版", "control":"不加广告图块", "joint":"联合求解",
              "protected":"保护后重算", "flow":"仅针对运动报警联合求解", "selected":"仅通过投影保护的候选",
              "native":"空间增权，原曝光间距", "fine":"空间增权，四分之一曝光间距"}
    lines = ["# "+data["programme"]+" 全片联合求解对照", "",
             "## 待复核工作量", "",
             "| 方案 | 实测段 | 实测曝光 | 全部段 | 全部曝光 | 低可信 | 正常 | 运动报警 | 原窗完整恢复 | 保留未清原窗后的曝光 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in totals.items():
        lines.append(f"| {labels[name]} | {r['visits']} | {r['exposures']} | {r['intervals']} | {r['checks']} | "
                     f"{r['weak']} | {r['clear']} | {r['motion']} | {r['resolved']} | {r['retained_exposures']} |")
    lines += ["", "## 原来正确的投影与退出复核的去向", "",
              "| 方案 | 退出 | 新增 | 转正常 | 转低可信 | 仍有其他报警 | 正常降级 | 原读点 <2→≥4 | 原读点 <4→≥4 | ≥4→<4 | 帧间弯折风险 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in totals.items():
        lines.append(f"| {labels[name]} | {r['removed']} | {r['added']} | {r['to_clear']} | {r['to_weak']} | "
                     f"{r['to_check']} | {r['risk_clear']} | {r['risk_station']} | {r['crossed']} | "
                     f"{r['restored']} | {r['risk_trajectory']} |")
    lines += ["", "实测报警按同一镜内相邻的原片曝光合并。全部报警还包括拟合残差和笔画。"
              "原窗按原材料和原 PTS 重新读取，缺读、部分恢复和无法逐点核对的原窗都保留。",
              "", "同一基线起算，固定物理机位、镜头、场地和原生时钟。其余各行仅改变连续相机轨迹。"
              "原读点按材料位置固定投影。帧间弯折取相机中点相对两端线性插值的像素等效偏差，"
              "高于 2 px 且比基线上升超过 0.25 px 时记风险。",
              "", "运动及空间信号全部用于本片估计与检查，零留出。只消除运动、漂移和反转报警时，"
              f"最多能单独释放 {data['motion_only_ceiling']} 个实测报警曝光。",
              "", "每镜保留结果为 "+", ".join(k+" "+v for k,v in data["selected"].items())+"。",
              "", "详细记录见 [逐镜](shots.csv)、[原窗复测](repairs.csv)、[同一批广告图块帧间残差](intervals.csv) 和 [汇总](summary.json)。"
              "相机参数和原验收清单均未回写。"]
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def run(args):
    path = args.job.resolve()
    dest, _ = audit_root(path,args.output)
    w = prepare(path,args.output)
    w.update(closed=True, verified=True, solution="solution", source_ice=True,
             calibrate_head=True, marking_depth_mm=0.)
    info,_ = batch.read_programme(w)
    out = dest/"motion_fit"/args.trial_id
    base = dest/"transfer"
    groups = []
    for filename in ("grids.csv","patches.csv","motion.csv"):
        shots = defaultdict(list)
        for r in table(base/filename):
            shots[r["shot"]].append(r)
        groups.append(shots)
    jobs = [(w,out,k,item,*(g[k] for g in groups)) for k,item in info["shots"].items()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(assess,jobs))
    selected = {k:choose(rows) for k,rows,_,_ in results}
    totals = {name:sum_rows([r[name] for _,r,_,_ in results]) for name in results[0][1]}
    totals["selected"] = sum_rows([r[selected[k]] for k,r,_,_ in results])
    current = trial.direct(auto.issues(w,info["shots"]))
    rest = [r for r in current if r["reason"] not in ("flow","drift","reversal")]
    ceiling = totals["baseline"]["exposures"]-len(exposure_set(rest,w["step"]))
    data = dict(programme=info["programme"], binding=digest(out/"binding.json"), reader=digest(__file__),
                shots=len(jobs), observations=sum(it["final"]["observations"] for it in info["shots"].values()),
                profile=args.motion_profile, held_out=0, motion_only_ceiling=ceiling, selected=selected, totals=totals)
    if any(name!="baseline" for name in selected.values()):
        data["candidate"] = assemble(w,out,selected,info)
    csv_file(out/"shots.csv",[row for _,r,_,_ in results for row in r.values()])
    csv_file(out/"repairs.csv",[row for _,_,fixed,_ in results for row in fixed])
    csv_file(out/"intervals.csv",[row for _,_,_,details in results for row in details])
    data["files"] = {h:digest(out/h) for h in ("shots.csv","repairs.csv","intervals.csv")}
    save_json(out/"summary.json",data)
    report(out,data)
    print(out/"report.md",totals["selected"],flush=True)
    return 0
