"""Programme spin holds, posture classification and axis estimates."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d


def _auto_segment_spin_holds(
    t: np.ndarray,
    m_spin: np.ndarray,
    joints: np.ndarray,
    be: np.ndarray,
    hip_yaw: np.ndarray,
    stature_m: float = 1.60,
) -> list[dict[str, Any]]:
    """Fallback hold segmentation when body_events lacks explicit spin_holds."""
    idx = np.flatnonzero(m_spin)
    if len(idx) < 25:
        return []
    z_l = be[idx, 0, :, 2].min(axis=-1)
    z_r = be[idx, 1, :, 2].min(axis=-1)
    # Smoothed support side: 0=left, 1=right
    diff_z = gaussian_filter1d(z_l - z_r, sigma=4.0)
    sup = (diff_z > 0.0).astype(int)

    # Physics-first posture class: check SIT first (deep skating-knee bend or low height-normalized pelvis,
    # so folded/pancake sit spins with horizontal trunks are never merged into camel), then CAMEL, then UPRIGHT/LAYBACK.
    def _kflex(hip_j: int, knee_j: int, ank_j: int) -> np.ndarray:
        v1 = joints[idx, hip_j] - joints[idx, knee_j]
        v2 = joints[idx, ank_j] - joints[idx, knee_j]
        cos_a = (v1 * v2).sum(-1) / np.maximum(np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1), 1e-6)
        return 180.0 - np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))

    kf_sup = gaussian_filter1d(np.where(sup == 0, _kflex(1, 4, 7), _kflex(2, 5, 8)), sigma=4.0)
    z_sup = np.where(sup == 0, z_l, z_r)
    pelvis_z_rel = gaussian_filter1d(joints[idx, 0, 2] - z_sup, sigma=5.0) / max(float(stature_m), 1.0)
    trunk = joints[idx, 9] - joints[idx, 0]
    trunk_u = trunk / np.maximum(np.linalg.norm(trunk, axis=-1, keepdims=True), 1e-6)
    trunk_z = gaussian_filter1d(trunk_u[:, 2], sigma=5.0)
    free_ank_z = gaussian_filter1d(np.where(sup == 0, joints[idx, 8, 2], joints[idx, 7, 2]), sigma=4.0)
    is_sit = (kf_sup >= 60.0) | (pelvis_z_rel < 0.44)
    # Exclude overhead Biellmann/I-spin arches (free ankle > 90% stature above ice) from camel
    is_overhead_leg = (free_ank_z - z_sup) >= 0.90 * max(float(stature_m), 1.0)
    is_camel = (~is_sit) & (~is_overhead_leg) & (trunk_z < 0.55)
    form_code = np.where(is_sit, 1, np.where(is_camel, 0, 2))
    state = sup * 3 + form_code

    # Run-length merge short segments (< 0.8s)
    runs: list[list[int]] = []
    cur_s = 0
    for k in range(1, len(state) + 1):
        if k == len(state) or state[k] != state[cur_s]:
            runs.append([cur_s, k - 1, int(state[cur_s])])
            cur_s = k
    # Absorb short transitions
    cleaned: list[list[int]] = []
    for r in runs:
        dur = float(t[idx[r[1]]] - t[idx[r[0]]])
        if dur < 0.75:
            continue
        if cleaned and cleaned[-1][2] == r[2] and float(t[idx[r[0]]] - t[idx[cleaned[-1][1]]]) < 0.6:
            cleaned[-1][1] = r[1]
        else:
            cleaned.append(r)

    form_names = {0: "camel_like", 1: "sit_like", 2: "upright_or_layback"}
    out = []
    for r_i, (a, b, st) in enumerate(cleaned):
        f_id = st // 3
        f_cls = st % 3
        out.append({
            "name": f"auto_{form_names[f_cls]}_{'L' if f_id == 0 else 'R'}_{r_i + 1}",
            "form": form_names[f_cls],
            "support": "left" if f_id == 0 else "right",
            "range": [float(t[idx[a]]), float(t[idx[b]])],
            "source": "auto_segmented",
        })
    return out


def _fmt_signed_cm(cm: float) -> str:
    val = int(round(float(cm)))
    if val == 0:
        return "0 cm"
    return f"{val:+d} cm"


def _resolve_spin_hold_posture(
    *,
    form_str: str,
    variation_str: str,
    hold_name: str,
    grasp_str: str,
    spin_code: str | None,
    sit_ang_deg: float,
    sup_knee_flex_deg: float,
    camel_knee_dz_cm: float,
    free_ank_hip_cm: float,
    free_ank_head_cm: float,
    trunk_tilt_deg: float,
    trunk_std_deg: float,
    upper_arch_deg: float | None = None,
    upper_arch_std_deg: float | None = None,
    sit_com_z_cm: float | None = None,
    sit_drop_pct: float | None = None,
) -> dict[str, str]:
    """Map spin hold form/variation + 3D skeleton geometry to bilingual labels & posture-specific metrics."""
    key = (variation_str or form_str or "").strip().lower()
    hlow = hold_name.lower()
    if key in ("", "catch", "unknown"):
        if "donut" in hlow:
            key = "donut_catch"
        elif "biellmann" in hlow:
            key = "biellmann"
        elif "catch_i" in hlow or "i_spin" in hlow:
            key = "i_spin"
        elif "fcsp" in hlow or trunk_tilt_deg >= 58.0:
            key = "camel_catch"
        elif free_ank_head_cm >= -12.0:
            key = "biellmann" if (spin_code == "LSp" or grasp_str == "both") else "i_spin"
        else:
            key = "side_catch"

    hip_s = _fmt_signed_cm(free_ank_hip_cm)
    head_s = _fmt_signed_cm(free_ank_head_cm)
    knee_s = _fmt_signed_cm(camel_knee_dz_cm)

    if key in ("extended_camel", "camel", "camel_like", "extension"):
        family = "camel"
        l_zh, l_en = "燕式", "Camel"
        d_zh = f"躯干倾角 {trunk_tilt_deg:.1f}° · 浮足相对髋部 {hip_s}"
        d_en = f"Trunk tilt {trunk_tilt_deg:.1f}° · Free foot vs hip {hip_s}"
    elif key in ("side_camel", "high_camel"):
        family = "camel"
        l_zh, l_en = (("侧向燕式", "Sideways Camel") if key == "side_camel" else
                      ("高浮腿燕式", "High Camel"))
        d_zh = f"躯干倾角 {trunk_tilt_deg:.1f}° · 浮足相对髋部 {hip_s}"
        d_en = f"Trunk tilt {trunk_tilt_deg:.1f}° · Free foot vs hip {hip_s}"
    elif key in ("windmill", "leg_raise"):
        family = "transition"
        l_zh, l_en = (("风车转", "Windmill") if key == "windmill" else ("提腿过渡", "Leg raise"))
        d_zh = f"躯干倾角 {trunk_tilt_deg:.1f}° · 浮足相对髋部 {hip_s}"
        d_en = f"Trunk tilt {trunk_tilt_deg:.1f}° · Free foot vs hip {hip_s}"
    elif key == "bent_camel":
        family = "camel"
        l_zh, l_en = "屈膝燕式", "Bent-Knee Camel"
        d_zh = f"躯干倾角 {trunk_tilt_deg:.1f}° · 浮膝相对髋部 {knee_s}"
        d_en = f"Trunk tilt {trunk_tilt_deg:.1f}° · Free knee vs hip {knee_s}"
    elif key == "camel_catch":
        family = "camel_catch"
        l_zh, l_en = "提刀燕式", "Catch-Foot Camel"
        d_zh = f"躯干倾角 {trunk_tilt_deg:.1f}° · 浮足相对髋部 {hip_s}"
        d_en = f"Trunk tilt {trunk_tilt_deg:.1f}° · Catch vs hip {hip_s}"
    elif key == "donut_catch":
        family = "camel_catch"
        l_zh, l_en = "甜甜圈", "Donut Catch-Foot"
        d_zh = f"躯干倾角 {trunk_tilt_deg:.1f}° · 浮足相对髋部 {hip_s}"
        d_en = f"Trunk tilt {trunk_tilt_deg:.1f}° · Catch vs hip {hip_s}"
    elif key in ("sit", "sit_like"):
        family = "sit"
        l_zh, l_en = "蹲踞", "Sit"
        if sit_com_z_cm is not None and sit_drop_pct is not None:
            if trunk_tilt_deg >= 55.0 and (sit_ang_deg < -28.0 or sup_knee_flex_deg < 92.0):
                d_zh = f"折叠蹲 · 重心高 {sit_com_z_cm:.0f} cm（较直立降 {sit_drop_pct:.0f}%）"
                d_en = f"Folded sit · CoM {sit_com_z_cm:.0f} cm (−{sit_drop_pct:.0f}% vs upright)"
            else:
                d_zh = f"重心高 {sit_com_z_cm:.0f} cm（降 {sit_drop_pct:.0f}%）· 屈膝 {sup_knee_flex_deg:.0f}°"
                d_en = f"CoM {sit_com_z_cm:.0f} cm (−{sit_drop_pct:.0f}%) · Knee bend {sup_knee_flex_deg:.0f}°"
        else:
            d_zh = f"支撑大腿倾角 {sit_ang_deg:+.1f}° · 屈膝 {sup_knee_flex_deg:.0f}°"
            d_en = f"Skating thigh {sit_ang_deg:+.1f}° · Knee bend {sup_knee_flex_deg:.0f}°"
    elif key in ("layback", "side_layback"):
        family = "layback"
        l_zh, l_en = (("侧躬身", "Sideways Layback") if key == "side_layback" else ("躬身", "Layback"))
        arch_d = upper_arch_deg if upper_arch_deg is not None else trunk_tilt_deg
        arch_s = upper_arch_std_deg if upper_arch_std_deg is not None else trunk_std_deg
        d_zh = f"后仰角 {arch_d:.1f}° · 波动 ±{arch_s:.1f}°"
        d_en = f"Upper-back arch {arch_d:.1f}° · ±{arch_s:.1f}°"
    elif key == "haircutter":
        family = "catch_layback"
        l_zh, l_en = "Haircutter", "Haircutter"
        arch_d = upper_arch_deg if upper_arch_deg is not None else trunk_tilt_deg
        d_zh = f"浮足相对髋部 {hip_s} · 后仰角 {arch_d:.1f}°"
        d_en = f"Catch {hip_s} vs hip · Arch {arch_d:.1f}°"
    elif key == "side_catch":
        family = "catch_layback"
        l_zh, l_en = "提刀躬身", "Catch-Foot Layback"
        arch_d = upper_arch_deg if upper_arch_deg is not None else trunk_tilt_deg
        d_zh = f"浮足相对髋部 {hip_s} · 后仰角 {arch_d:.1f}°"
        d_en = f"Catch {hip_s} vs hip · Arch {arch_d:.1f}°"
    elif key == "biellmann":
        family = "biellmann"
        l_zh, l_en = "贝尔曼", "Biellmann"
        d_zh = f"双手过顶（浮足相对髋部 {hip_s} · 相对头顶 {head_s}）"
        d_en = f"Overhead ({hip_s} vs hip · {head_s} vs head)"
    elif key in ("i_spin", "upright_catch"):
        family = "i_spin"
        l_zh, l_en = "I 字转", "I-Spin"
        d_zh = f"前举抓刀（浮足相对髋部 {hip_s} · 相对头顶 {head_s}）"
        d_en = f"Upright split ({hip_s} vs hip · {head_s} vs head)"
    else:
        family = "upright"
        l_zh, l_en = "直立", "Upright"
        d_zh = f"躯干倾角 {trunk_tilt_deg:.1f}° · 波动 ±{trunk_std_deg:.1f}°"
        d_en = f"Axis tilt {trunk_tilt_deg:.1f}° · ±{trunk_std_deg:.1f}°"

    return {
        "variation": key,
        "posture_family": family,
        "label_zh": l_zh,
        "label_en": l_en,
        "posture_display_zh": d_zh,
        "posture_display_en": d_en,
    }


def _analyze_spin_hold(
    hold: dict[str, Any],
    t: np.ndarray,
    t0: float,
    joints: np.ndarray,
    be: np.ndarray,
    hip_yaw: np.ndarray,
    omega_hip_rps: np.ndarray,
    camera_centers_m: np.ndarray | None,
    t_phys: np.ndarray | None = None,
    spin_code: str | None = None,
    com: np.ndarray | None = None,
    standing_com_z_m: float | None = None,
) -> dict[str, Any] | None:
    m = (t >= float(hold["range"][0])) & (t <= float(hold["range"][1]))
    if int(m.sum()) < 15:
        return None
    m_idx = np.flatnonzero(m)
    ts = t[m]
    ts_phys = t_phys[m] if t_phys is not None else ts
    dur = float(ts[-1] - ts[0])
    dur_phys = float(ts_phys[-1] - ts_phys[0])
    sup_name = str(hold.get("support", "left")).lower()
    sup = 0 if sup_name.startswith("l") else 1
    free = 1 - sup
    revs = abs(float(hip_yaw[m][-1] - hip_yaw[m][0])) / (2.0 * np.pi)
    rps_arr = np.abs(omega_hip_rps[m])
    mean_rps = revs / max(dur_phys, 1e-6)
    peak_rps = max(mean_rps, float(np.percentile(rps_arr, 97)))

    # Spin contact sweet spot on figure-skating rocker: 65% B_front + 35% B_mid
    b_rocker = 0.65 * be[m, sup, 2, :2] + 0.35 * be[m, sup, 1, :2]
    n_h = len(b_rocker)
    dt_h = np.maximum(np.diff(ts), 1e-4)
    fps_h = 1.0 / float(np.median(dt_h)) if len(dt_h) else 50.0
    # Velocity-gated steady-state core trimming: at least 0.20s at each edge, and up to 25% per edge
    # while smoothed rocker XY travel speed exceeds 0.45 m/s (entry deceleration, transition glide, exit glide).
    min_trim = min(max(int(round(0.20 * fps_h)), 1), n_h // 5)
    max_trim = max(min_trim, n_h // 4)
    min_keep = max(10, n_h // 2)
    if n_h > 2 * min_trim + 8:
        sig_f = max(1.0, 0.08 * fps_h)
        rk_sm = np.column_stack([
            gaussian_filter1d(b_rocker[:, 0], sigma=sig_f, mode="nearest"),
            gaussian_filter1d(b_rocker[:, 1], sigma=sig_f, mode="nearest"),
        ])
        v_rk = np.linalg.norm(np.gradient(rk_sm, ts_phys, axis=0), axis=-1)
        i0 = min_trim
        i1 = n_h - min_trim
        while i0 < max_trim and (i1 - i0) > min_keep and v_rk[i0] > 0.45:
            i0 += 1
        while i1 > (n_h - max_trim) and (i1 - i0) > min_keep and v_rk[i1 - 1] > 0.45:
            i1 -= 1
    else:
        i0, i1 = 0, n_h
    b_core = b_rocker[i0:i1]
    t_core = ts[i0:i1]
    ctr = np.median(b_core, axis=0)
    dists = np.linalg.norm(b_core - ctr, axis=-1)
    rad_p50_cm = float(np.median(dists) * 100.0)
    rad_p90_cm = float(np.percentile(dists, 90) * 100.0)

    # Separate cyclic loop radius (detrended linear travel) vs net travel per revolution
    t_c = t_core - t_core.mean()
    A = np.column_stack([np.ones_like(t_c), t_c])
    coef, *_ = np.linalg.lstsq(A, b_core, rcond=None)
    detrended = b_core - (A @ coef)
    loop_rad_p50_cm = float(np.median(np.linalg.norm(detrended, axis=-1)) * 100.0)
    net_drift_cm = float(np.linalg.norm(b_core[-1] - b_core[0]) * 100.0)
    core_revs = max(revs * (len(b_core) / max(n_h, 1)), 0.5)
    travel_cm_per_rev = net_drift_cm / core_revs

    cov = np.cov((b_core - b_core.mean(axis=0)).T)
    evals = np.sort(np.linalg.eigvalsh(cov))[::-1]
    pca_std = [round(float(np.sqrt(max(evals[0], 0.0)) * 100.0), 1), round(float(np.sqrt(max(evals[1], 0.0)) * 100.0), 1)]

    # Camera LOS vs transverse decomposition if calibrated camera centres exist
    los_info: dict[str, Any] | None = None
    centering_tier = "T2"
    if camera_centers_m is not None:
        cam_sub = camera_centers_m[m]
        cam_core = cam_sub[i0:i1]
        los_vec = b_core - cam_core[:, :2]
        los_n = np.linalg.norm(los_vec, axis=-1, keepdims=True)
        valid_los = los_n[:, 0] > 1.0
        if valid_los.sum() >= 5:
            u_los = np.median(los_vec[valid_los] / los_n[valid_los], axis=0)
            u_los /= max(float(np.linalg.norm(u_los)), 1e-6)
            u_perp = np.array([-u_los[1], u_los[0]])
            rel = b_core - b_core.mean(axis=0)
            los_std = float(np.std(rel @ u_los) * 100.0)
            trans_std = float(np.std(rel @ u_perp) * 100.0)
            aniso = los_std / max(trans_std, 0.5)
            los_info = {
                "transverse_std_cm": round(trans_std, 1),
                "los_std_cm": round(los_std, 1),
                "los_to_transverse_ratio": round(aniso, 2),
            }
            if (
                (aniso >= 1.8 and los_std >= 12.0)
                or los_std >= 18.0
                or rad_p50_cm >= 25.0
                or net_drift_cm >= 55.0
            ):
                centering_tier = "T3"
    elif (
        (pca_std[1] > 0.1 and (pca_std[0] / pca_std[1]) >= 2.3 and pca_std[0] >= 14.0)
        or pca_std[0] >= 18.0
        or rad_p50_cm >= 25.0
        or net_drift_cm >= 55.0
    ):
        centering_tier = "T3"

    # Posture biomechanics from 3D skeleton
    sup_hip, sup_knee, sup_ank = (1, 4, 7) if sup == 0 else (2, 5, 8)
    free_hip, free_knee, free_ank = (2, 5, 8) if sup == 0 else (1, 4, 7)
    thigh_sup = joints[m, sup_knee] - joints[m, sup_hip]
    thigh_horiz = np.hypot(thigh_sup[:, 0], thigh_sup[:, 1])
    # Positive means knee is above hip (deep sit below parallel); negative means thigh slopes down
    sit_thigh_angle = np.degrees(np.arctan2(thigh_sup[:, 2], np.maximum(thigh_horiz, 1e-6)))
    v_sh1 = joints[m, sup_hip] - joints[m, sup_knee]
    v_sh2 = joints[m, sup_ank] - joints[m, sup_knee]
    cos_sk = (v_sh1 * v_sh2).sum(-1) / np.maximum(np.linalg.norm(v_sh1, axis=-1) * np.linalg.norm(v_sh2, axis=-1), 1e-6)
    sup_knee_flex = 180.0 - np.degrees(np.arccos(np.clip(cos_sk, -1.0, 1.0)))
    camel_free_dz_cm = (joints[m, free_knee, 2] - joints[m, free_hip, 2]) * 100.0
    free_ank_minus_hip_cm = (joints[m, free_ank, 2] - joints[m, free_hip, 2]) * 100.0
    free_ank_minus_head_cm = (joints[m, free_ank, 2] - joints[m, 15, 2]) * 100.0
    trunk_v = joints[m, 9] - joints[m, 0]
    trunk_tilt_from_vert = np.degrees(
        np.arccos(np.clip(trunk_v[:, 2] / np.maximum(np.linalg.norm(trunk_v, axis=-1), 1e-6), -1.0, 1.0))
    )
    posture_std = float(np.std(trunk_tilt_from_vert))

    # Upper-thoracic/neck arch vector (spine2 -> neck) avoids forward-hip counterbalance cancellation in Layback spins
    upper_arch_v = joints[m, 12] - joints[m, 6]
    if float(np.mean(np.linalg.norm(upper_arch_v, axis=-1))) < 0.12:
        upper_arch_v = trunk_v
    upper_arch_from_vert = np.degrees(
        np.arccos(np.clip(upper_arch_v[:, 2] / np.maximum(np.linalg.norm(upper_arch_v, axis=-1), 1e-6), -1.0, 1.0))
    )
    upper_arch_p50 = round(float(np.median(upper_arch_from_vert)), 1)
    upper_arch_std_r = round(float(np.std(upper_arch_from_vert)), 1)

    z_sup_blade = be[m, sup, :, 2].min(axis=-1)
    com_z_rel = (com[m, 2] if com is not None else joints[m, 0, 2]) - z_sup_blade
    sit_com_z_cm = round(float(np.median(com_z_rel) * 100.0), 1)
    ref_stand_m = standing_com_z_m if (standing_com_z_m is not None and standing_com_z_m > 0.40) else 0.94
    sit_drop_pct = round(max(0.0, (1.0 - (sit_com_z_cm / 100.0) / ref_stand_m) * 100.0), 1)

    sit_ang_p50 = round(float(np.median(sit_thigh_angle)), 1)
    sup_kf_p50 = round(float(np.median(sup_knee_flex)), 1)
    camel_dz_p50 = round(float(np.median(camel_free_dz_cm)), 1)
    ank_hip_p50 = round(float(np.median(free_ank_minus_hip_cm)), 1)
    ank_head_p50 = round(float(np.median(free_ank_minus_head_cm)), 1)
    trunk_tilt_p50 = round(float(np.median(trunk_tilt_from_vert)), 1)
    trunk_std_r = round(posture_std, 1)

    raw_src = hold.get("source")
    is_auto = raw_src == "auto_segmented"
    hold_source = "auto_segmented" if is_auto else "registered"
    hold_ev = hold.get("evidence") or (
        str(raw_src) if (raw_src and str(raw_src) not in ("registered", "auto_segmented")) else None
    )
    form_str = str(hold.get("form", "unknown"))
    variation_str = str(hold.get("variation") or "").strip()
    grasp_str = str(hold.get("grasp", "")).strip()
    fallback_name = f"{form_str}_{grasp_str}" if (grasp_str and form_str == "catch") else form_str
    resolved_name = str(hold.get("name") or fallback_name)
    posture_meta = _resolve_spin_hold_posture(
        form_str=form_str,
        variation_str=variation_str,
        hold_name=resolved_name,
        grasp_str=grasp_str,
        spin_code=spin_code,
        sit_ang_deg=sit_ang_p50,
        sup_knee_flex_deg=sup_kf_p50,
        camel_knee_dz_cm=camel_dz_p50,
        free_ank_hip_cm=ank_hip_p50,
        free_ank_head_cm=ank_head_p50,
        trunk_tilt_deg=trunk_tilt_p50,
        trunk_std_deg=trunk_std_r,
        upper_arch_deg=upper_arch_p50,
        upper_arch_std_deg=upper_arch_std_r,
        sit_com_z_cm=sit_com_z_cm,
        sit_drop_pct=sit_drop_pct,
    )
    out_hold: dict[str, Any] = {
        "name": resolved_name,
        "form": form_str,
        "variation": posture_meta["variation"],
        "posture_family": posture_meta["posture_family"],
        "label_zh": posture_meta["label_zh"],
        "label_en": posture_meta["label_en"],
        "posture_display_zh": posture_meta["posture_display_zh"],
        "posture_display_en": posture_meta["posture_display_en"],
        "source": hold_source,
        "support_foot": "left" if sup == 0 else "right",
        "frame_range": [int(m_idx[0]), int(m_idx[-1])],
        "t_prog_range": [round(float(ts[0] - t0), 2), round(float(ts[-1] - t0), 2)],
        "duration_s": round(dur, 2),
        "steady_core_frame_range": [int(m_idx[i0]), int(m_idx[max(i0, i1 - 1)])],
        "steady_core_t_prog_range": [round(float(t_core[0] - t0), 2), round(float(t_core[-1] - t0), 2)],
        "steady_core_duration_s": round(float(t_core[-1] - t_core[0]), 2),
        "steady_center_xy_m": [round(float(ctr[0]), 4), round(float(ctr[1]), 4)],
        "centering_point": "B_rocker (0.65*B_front + 0.35*B_mid)",
        "revolutions": round(revs, 2),
        "mean_rps": round(mean_rps, 2),
        "peak_rps": round(peak_rps, 2),
        "centering_p50_cm": round(rad_p50_cm, 1),
        "centering_p90_cm": round(rad_p90_cm, 1),
        "loop_radius_p50_cm": round(loop_rad_p50_cm, 1),
        "travel_cm_per_rev": round(travel_cm_per_rev, 1),
        "net_drift_cm": round(net_drift_cm, 1),
        "pca_std_cm": pca_std,
        "los_decomposition_cm": los_info,
        "centering_tier": centering_tier,
        "posture_metrics": {
            "sit_thigh_angle_p50_deg": sit_ang_p50,
            "skating_knee_flex_p50_deg": sup_kf_p50,
            "camel_free_knee_minus_hip_p50_cm": camel_dz_p50,
            "free_ankle_minus_hip_p50_cm": ank_hip_p50,
            "free_ankle_minus_head_p50_cm": ank_head_p50,
            "trunk_tilt_from_vertical_p50_deg": trunk_tilt_p50,
            "trunk_stability_std_deg": trunk_std_r,
            "upper_arch_from_vertical_p50_deg": upper_arch_p50,
            "upper_arch_stability_std_deg": upper_arch_std_r,
            "com_height_above_blade_p50_cm": sit_com_z_cm,
            "com_lowering_vs_standing_pct": sit_drop_pct,
        },
    }
    if hold_ev:
        out_hold["evidence"] = str(hold_ev)
    return out_hold
