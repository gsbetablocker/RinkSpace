"""Compare candidate source scans on fixed addresses and count newly exposed work."""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from ..session import ptz_autofit as auto
from . import ptz_visual_check as visual
from .ptz_audit import save_json
from .ptz_acceptance import table
from .ptz_batch import repair_counts, resolved_windows
from .ptz_inputs import digest, read, require
from .ptz_report import csv_file
from .ptz_ring_check import contour_signals
from .ptz_ring_model import float_rows, subset


def visits(ticks, step):
    return dict(exposures=len(ticks), visits=sum((n,k,t-step) not in ticks for n,k,t in ticks))


def address(row):
    return row["programme"], row["shot"], row["pts"], row["material"]


def source_root(dest, run, tag):
    root = dest.parents[2]/"programmes"/run["programme"]/tag
    path = root/"automatic/summary.json"
    require(digest(path)==run["summary"], "changed automatic input")
    return root


def direct_rows(dest, inputs, tag):
    rows = []
    for run in inputs["runs"]:
        root = source_root(dest, run, tag)
        info = read(root/"automatic/summary.json")
        original = auto.issues(dict(out=root, scope=dict(programme_id=run["programme"])), info["shots"])
        rows.extend(r for r in original if r["evidence"]=="measured" and r["level"]=="check")
    return rows


def span(row, step):
    return range(int(row["first_pts"]), int(row["last_pts"])+step, step)


def exposure_set(rows, step):
    return {(r["programme"],r["shot"],t) for r in rows for t in span(r,step)}


def supported_windows(rows, step, *, width=False):
    """Two signed native measurements must both persist. Never fill an unsupported address."""
    result = []
    for (n,k,label), part in subset(rows, "programme","shot","material").items():
        part.sort(key=lambda r:r["pts"])
        ticks = np.array([r["pts"] for r in part])
        require((np.diff(ticks)>0).all() and (np.diff(ticks)%step==0).all(), "duplicate or off-grid reading")
        first, second = ("pair_width","tip_width") if width else ("pair_dx","chord_dx")
        x, y = [np.array([r.get(field, np.nan) for r in part]) for field in (first,second)]
        limit = 12. if width else 8.
        valid = (np.sign(x)*y>=limit) & (abs(x)>=limit)
        if width:
            valid &= abs(x-y)<=6.
        ids = np.flatnonzero(valid)
        split = (np.diff(ticks[ids])!=step) | (np.diff(np.sign(x[ids]))!=0)
        for indices in np.split(ids, np.flatnonzero(split)+1):
            if len(indices)<3:
                continue
            group = [part[i] for i in indices]
            result.append(dict(programme=n, shot=k, mount=group[0]["mount"], material=label,
                               reason="width_review" if width else "centre_review", first_pts=ticks[indices[0]],
                               last_pts=ticks[indices[-1]], exposures=len(group),
                               first_median_px=np.median(x[indices]), second_median_px=np.median(y[indices]),
                               contour_hits=sum(r["alarm"] for r in group)))
    return result


def classify(r):
    sign = np.sign(r["original_dx"])
    pair, arc = [sign*r.get(key, np.nan) for key in ("pair_dx","chord_dx")]
    if pair >= 8 and arc >= 8:
        return "both_support"
    if pair <= -8 or arc <= -8:
        return "opposed"
    if abs(pair) < 4 and abs(arc) < 4:
        return "quiet_recheck"
    if pair >= 8:
        return "pair_only"
    if arc >= 8:
        return "arc_only"
    return "pending"


def control_counts(dest, step):
    base = dest/"controls"
    if not (base/"summary.json").exists():
        return None
    report = read(base/"summary.json")
    require(not report["failed"] and report["readings"]==digest(base/"readings.csv")
            and report["labels"]==digest(base/"labels.csv"), "historical controls changed")
    labels = table(base/"labels.csv")
    rows = list(float_rows(base/"readings.csv"))
    result = dict(production=report["totals"])
    for name in ("centre","width"):
        check = supported_windows(rows, step, width=name=="width")
        ticks = {(r["shot"],r["material"],int(t)) for r in check for t in span(r,step)}
        hits = Counter(r["positive"] for r in labels if (r["shot"],r["material"],int(r["pts"])) in ticks)
        result[name] = dict(positive=hits["True"], negative=hits["False"])
    return result


def audit_report(dest, inputs, tag):
    steps = {r["step"] for r in inputs["runs"]}
    require(len(steps)==1, "mixed frame steps")
    step = steps.pop()
    rows, blur, stations = [], [], []
    for run in inputs["runs"]:
        folder = dest/run["programme"]
        rows.extend(float_rows(folder/"readings.csv"))
        blur.extend(float_rows(folder/"blur.csv"))
        stations.extend(float_rows(folder/"stations.csv"))
    direct = direct_rows(dest, inputs, tag)
    before = exposure_set(direct, step)
    checked = {(r["programme"],r["shot"],t,r["material"]) for r in direct
               if r["reason"]=="ring_contour" for t in span(r,step)}
    alarms = [r for r in rows if r["alarm"]]
    require({address(r) for r in alarms}==checked and len(alarms)==len(checked), "contour inventory mismatch")
    for r in alarms:
        r["corroboration"] = classify(r)
    csv_file(dest/"alarms.csv", alarms)
    groups = []
    for (label,), part in subset(alarms, "material").items():
        groups.append(dict(material=label, alarms=len(part), pairs=sum("pair_dx" in r for r in part),
                           arcs=sum("chord_dx" in r for r in part),
                           width_over_12=sum(abs(r.get("pair_width",0))>=12 for r in part),
                           **Counter(r["corroboration"] for r in part)))
    csv_file(dest/"materials.csv", sorted(groups,key=lambda r:-r["alarms"]))
    comparisons = []
    for (label,mount), part in subset(blur, "material","mount").items():
        usable = [r for r in part if r["fixed_ok"]]
        if usable:
            comparisons.append(dict(material=label,mount=mount, total=len(part), converged=len(usable),
                                    **{key:np.median([r[key] for r in usable]) for key in
                                       ("free_dx","fixed_dx","pair_dx","free_sigma","sigma_left","sigma_right")}))
    csv_file(dest/"blur_comparison.csv", comparisons)
    evidence = []
    summary = dict(attempts=len(rows), alarms=len(alarms), direct=visits(before,step),
                   controls=control_counts(dest,step))
    for width in (False,True):
        found = supported_windows(rows, step, width=width)
        for r in found:
            r["outside_direct"] = len(exposure_set([r],step)-before)
        evidence.extend(found)
        extra = exposure_set(found,step)-before
        summary["width" if width else "centre"] = dict(windows=len(found), additional=visits(extra,step),
                                                       union=visits(before|extra,step))
    csv_file(dest/"independent_windows.csv", evidence)
    impacts = []
    for r in stations:
        r["house"] = r["material"].partition(":")[0]
    for (model,house), part in subset(stations,"model","house").items():
        total = {k:int(sum(r[k] for r in part)) for k in ("observations","degraded","severe","lost","gained")}
        count = total["observations"]
        programs = subset(part, "programme")
        impacts.append(dict(model=model,house=house,programmes=len(programs),
                            improved=sum(sum(r["before_sum"]-r["after_sum"] for r in g)>0 for g in programs.values()),
                            before_mae=sum(r["before_sum"] for r in part)/count,
                            after_mae=sum(r["after_sum"] for r in part)/count,**total))
    csv_file(dest/"station_effects.csv", impacts)
    save_json(dest/"summary.json", summary)
    return summary


def measurements(path, houses):
    """Rebuild the four affected production signals from each full native ledger."""
    with np.load(path) as z:
        keys = ("pts","tip_pairs","band_labels","bands","flags","frame","labels","pid","edges","y","stripes")
        q = {k:z[k] for k in keys if k in z}
        rail = {k:z["rail_"+k] for k in ("valid","use","frame","values")}
    ticks = q["pts"]
    values, active = {}, set()
    def insert(reason, label, series, limit, minimum):
        if label.partition(":")[0] not in houses:
            return
        for i in np.flatnonzero(np.isfinite(series)):
            values[reason,label,int(ticks[i])] = (series[i],limit)
        for ids in visual.runs(series, limit, minimum):
            active.update((reason,label,int(ticks[i])) for i in ids)
    for label, series in contour_signals(q["bands"], q["band_labels"], len(ticks)).items():
        insert("ring_contour",label,series,8.,3)
    for i,p,l,r,*_ in q["tip_pairs"]:
        label = str(q["band_labels"][int(p)])
        if label.partition(":")[0] in houses:
            values["ring_tips",label,int(ticks[int(i)])] = (.5*(l+r),8.)
    for i,label,_ in visual.confirmed_tips(q):
        if label.partition(":")[0] in houses:
            active.add(("ring_tips",label,int(ticks[i])))
    top = visual.rails_by_frame(rail,len(ticks))["top"]
    for label,branch,_,bias,rel in visual.ice_by_frame(q,top, {})[-1]:
        insert("ice_offset",str(label)+"/"+branch,bias,4.,5)
        insert("ice_vs_blue",str(label)+"/"+branch,rel,4.,5)
    return values, active


def compare_signals(before, after, old, new):
    """A missing reading is always a loss, even if no new alarm fires."""
    changes = []
    for key in sorted(set(before)|set(after)):
        a = before.get(key)
        b = after.get(key)
        limit = (a or b)[1]
        opened = bool(b and abs(b[0])>=limit)
        label = ("lost" if b is None else "new" if a is None else
                 "restored" if abs(a[0])>=limit and not opened else
                 "worse" if abs(a[0])<limit and opened else "same")
        if label!="same" or key in old or key in new:
            changes.append(dict(reason=key[0], material=key[1], pts=key[2], limit=limit,
                                before=a[0] if a else None, after=b[0] if b else None,
                                original_alarm=int(key in old), trial_alarm=int(key in new), change=label))
    return changes


def corroborate(row, step, ledger, projection):
    """Check both the old image coordinates and the new search. Neither can fill a gap."""
    keys = [(row["programme"],row["shot"],t,row["material"]) for t in span(row,step)]
    points = [ledger.get(k,{}) for k in keys]
    original = [projection[k] for k in keys]
    source = "tip_dx" if row["reason"]=="ring_tips" else "original_dx"
    row["fixed_pixel_peak"] = max(abs(r[source]-r["joint_dx"]) for r in original)
    if any("pair_dx" not in r or "chord_dx" not in r for r in points):
        return "incomplete"
    if any(max(abs(r["pair_dx"]),abs(r["chord_dx"]))>=8 for r in points):
        return "centre_over"
    if any(abs(r["pair_width"])>=12 for r in points):
        return "width_over"
    if row["fixed_pixel_peak"]>=8:
        return "sampling_sensitive"
    return "supported"


def corresponding(old_readings, ledger, projection):
    """Always report the original denominator, including unsupported new searches."""
    for (material,), rows in subset([r for r in old_readings if r["alarm"]],"material").items():
        for key in ("original_dx","pair_dx","chord_dx"):
            old = [r for r in rows if key in r]
            common = [r for r in old if key in ledger.get(address(r),{})]
            if not common:
                yield dict(material=material, signal=key, original=len(old), common=0, missing=len(old))
                continue
            x = np.array([r[key] for r in common])
            y = np.array([ledger[address(r)][key] for r in common])
            z = x-np.array([projection[address(r)]["joint_dx"] for r in common])
            yield dict(material=material, signal=key, original=len(old), common=len(common),
                       missing=len(old)-len(common), before_mae=np.mean(abs(x)), after_mae=np.mean(abs(y)),
                       fixed_pixel_mae=np.mean(abs(z)), before_over=int((abs(x)>=8).sum()),
                       after_over=int((abs(y)>=8).sum()), sampling_crossings=int(((abs(z)<8)!=(abs(y)<8)).sum()))


def trial_report(dest, inputs, tag):
    out = dest/"trial"
    spec = read(out/"trial.json")
    checks = read(out/"sources.json")["runs"]
    houses = set(spec["houses"])
    step = inputs["runs"][0]["step"]
    require(len(checks)==len(inputs["runs"]) and spec["inputs"]==digest(dest/"inputs.json")
            and all(g["step"]==step for g in inputs["runs"]), "incomplete trial")
    original = direct_rows(dest, inputs, tag)
    groups = subset(original, "programme","shot")
    baseline = exposure_set(original, step)
    unaffected, updated, missing = set(), set(), set()
    fixed, changes, readings, old_readings = [], [], [], []
    reasons = ("ring_tips","ring_contour","ice_offset","ice_vs_blue")
    for run,check in zip(inputs["runs"],checks):
        n = run["programme"]
        folder = out/n
        require(n==check["programme"] and digest(folder/"readings.csv")==check["readings"]
                and digest(dest/n/"readings.csv")==run["readings"], "changed trial readings")
        readings.extend(float_rows(folder/"readings.csv"))
        old_readings.extend(r for r in float_rows(dest/n/"readings.csv") if r["material"].partition(":")[0] in houses)
        root = source_root(dest, run, tag)/"automatic"
        for k,item in read(root/"summary.json")["shots"].items():
            path = root/item["selected"]/(k+".pixels.npz")
            other = folder/(k+".pixels.npz")
            require(digest(path)==item["final"]["ledger"] and digest(other)==check["ledgers"][k],
                    "changed pixel ledger")
            before, old = measurements(path, houses)
            after, new = measurements(other, houses)
            affected = []
            for x in groups.get((n,k),()):
                if x["reason"] in reasons and x["material"].partition(":")[0] in houses:
                    affected.append(x)
                else:
                    unaffected.update(exposure_set([x],step))
            require(old=={(x["reason"],x["material"],t) for x in affected for t in span(x,step)},
                    "incomplete reconstruction of original alarms "+n+"/"+k)
            variants = resolved_windows(affected, before, after, step)
            fixed.extend(variants)
            changes.extend(dict(programme=n,shot=k,**r) for r in compare_signals(before,after,old,new))
            updated.update((n,k,t) for _,_,t in new)
            missing.update((n,k,t) for reason,label,t in old if (reason,label,t) not in after)
    csv_file(out/"changes.csv",changes)
    retained = exposure_set([r for r in fixed if r["status"]!="resolved"],step)
    prior, candidate = [supported_windows(g, step) for g in (old_readings,readings)]
    csv_file(out/"independent_windows.csv",candidate)
    ledger = {address(r):r for r in readings}
    projection = {address(r):r for check in checks
                  for r in float_rows(dest/check["programme"]/"hypotheses.csv")}
    csv_file(out/"corresponding.csv",list(corresponding(old_readings,ledger,projection)))
    open_independent = {address(r) for r in old_readings if "pair_dx" in r and abs(r["pair_dx"])>=8.}
    visible = {address(r) for r in readings if "pair_dx" in r}
    stable = []
    for row in fixed:
        if row["status"]!="resolved" or row["reason"] not in ("ring_tips","ring_contour"):
            continue
        row["verification"] = corroborate(row,step,ledger,projection)
        if row["verification"]=="supported":
            stable.append(row)
    csv_file(out/"fixed_windows.csv",fixed)
    csv_file(out/"corroborated.csv",stable)
    summary = dict(baseline=visits(baseline,step), measured=visits(unaffected|updated,step),
                   with_missing=visits(unaffected|updated|missing,step),
                   full_windows_only=visits(unaffected|updated|retained,step),
                   independent_before=visits(exposure_set(prior,step),step),
                   independent_after=visits(exposure_set(candidate,step),step),
                   original_pair_over=len(open_independent), unmeasured_pairs=len(open_independent-visible),
                   resolved=repair_counts(fixed), corroborated=len(stable), missing=visits(missing,step),
                   verification=dict(Counter(r["verification"] for r in fixed if "verification" in r)),
                   crosses_from_half_limit=int(sum(r["change"]=="worse" and abs(r["before"])<r["limit"]/2 for r in changes)),
                   by_reason={key[0]:repair_counts(g) for key,g in subset(fixed,"reason").items()},
                   changes=dict(Counter(r["change"] for r in changes if r["change"]!="same")))
    save_json(out/"summary.json",summary)
    report_text(dest,spec,summary,changes)
    return summary


def report_text(dest, spec, result, changes):
    out = dest/"trial"
    base = read(dest/"summary.json")
    fixed = result["resolved"]
    check = result["verification"]
    lines = ["# 靶圈共同参数试算", "",
             "原工作版保持不动。候选仅改变列出的靶圈，逐镜使用原版连续相机、原片及原始整数 PTS。",
             "", "## 原片复核负担", "",
             "| 口径 | 复核区间 | 曝光数 |", "|---|---:|---:|"]
    for name, key in (("原工作版","baseline"),("仅统计重测报警，含其他未改项","measured"),
                      ("保留缺读","with_missing"),("未完整恢复的窗口全部保留","full_windows_only")):
        r = result[key]
        lines.append(f'| {name} | {r["visits"]:,} | {r["exposures"]:,} |')
    lines += ["", "相邻报警可以合并成更长的区间。判断实际负担时要同时看曝光数。",
              "", "## 固定窗口", "",
              f'{fixed["scored"]} 个可比窗口中，原规则完整恢复 {fixed["resolved"]} 个，部分恢复 {fixed["partial"]} 个，'
              f'缺读 {fixed["lost"]} 个，仍超限 {fixed["unresolved"]} 个。',
              f'针对其中恢复的整圈与端点窗口，双端加竖弦复核通过 {result["corroborated"]} 个，'
              f'证据不全 {check.get("incomplete",0)} 个，中心仍超限 {check.get("centre_over",0)} 个，'
              f'宽度仍超限 {check.get("width_over",0)} 个，固定像素复验超限 {check.get("sampling_sensitive",0)} 个。',
              "", "[逐窗证据](fixed_windows.csv) · [逐点变化](changes.csv) · [复验通过](corroborated.csv)",
              "", "## 旧报警位置的独立测量", "",
              "| 材料 | 原报警 | 双端可读 | 上下弧可读 | 两种读法同向超限 | 双端宽差 ≥12 px |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in table(dest/"materials.csv"):
        if r["material"].partition(":")[0] in spec["houses"]:
            lines.append(f'| {r["material"]} | {r["alarms"]} | {r["pairs"]} | {r["arcs"]} | '
                         f'{r.get("both_support") or 0} | {r["width_over_12"]} |')
    lines += ["", "每个材料和原片曝光单独计数。两种读法均使用原画，信号不足的地址继续保留。",
              "", "| 同址双端 | 原可读 | 共同可读 | 失读 | 原平均绝对偏差 px | 重测平均绝对偏差 px |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in table(out/"corresponding.csv"):
        if r["signal"]=="pair_dx" and int(r["common"]):
            lines.append(f'| {r["material"]} | {r["original"]} | {r["common"]} | {r["missing"]} | '
                         f'{float(r["before_mae"]):.2f} | {float(r["after_mae"]):.2f} |')
    lines += ["", "[原报警](../alarms.csv) · [双端和竖弦](../independent_windows.csv) · [同址对照](corresponding.csv)",
              "", "## 原始读点回投", "",
              "| 靶圈 | 原始读点 | 平均绝对误差降低的节目 | 回到 4 px 内 | 新越过 4 px | 从 <2 到 ≥4 px |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in table(dest/"station_effects.csv"):
        if r["model"]=="joint" and r["house"] in spec["houses"]:
            lines.append(f'| {r["house"]} | {r["observations"]} | {r["improved"]}/{r["programmes"]} | '
                         f'{r["gained"]} | {r["lost"]} | {r["degraded"]} |')
    lines += ["", "[场地参数增量](trial.json) · [五组试算](../station_effects.csv)",
              "", "场地参数依次为 X、Y、内圈半径和外圈半径的毫米增量。逐点回投固定原始材料站位。"
              "此轮复测只替换指定靶圈的整带、双端、冰面绝对偏差和相对蓝条偏差，其余原报警保留。",
              "", "## 原片对照", ""]
    if base["controls"]:
        production = base["controls"]["production"]
        lines.append(f'原规则检出 {production["hits"]}/{production["positives"]} 个历史错误，'
                     f'{production["controls"]} 个对照中误报 {production["false_positives"]} 个。'
                     f'新增的中心连续复核线索覆盖原清单外 {base["centre"]["additional"]["exposures"]} 次曝光。'
                     f'宽度线索触及 {base["controls"]["width"]["negative"]} 个历史对照，只作诊断。')
    for r in changes:
        if r["change"]=="worse" and abs(r["before"])<r["limit"]/2:
            lines.append(f'\n- {r["programme"]} {r["shot"]}，PTS {r["pts"]}，{r["material"]} '
                         f'{r["before"]:.2f} → {r["after"]:.2f} px，连续报警标记 {r["trial_alarm"]}。')
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
