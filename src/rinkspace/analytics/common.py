"""Shared constants, ISU naming helpers, contact utilities, and exposure provenance mapping."""
from __future__ import annotations

from copy import deepcopy
import re
from typing import Any

import numpy as np

SCHEMA_VERSION = "rinkspace.programme-analysis-report.v1"
GRAVITY_M_S2 = 9.80665

_ISU_JUMP_RE = re.compile(r"^\s*([1-4])\s*(Lz|Lo|A|T|S|F|Eu)(?:\b|$|[^A-Za-z])", re.IGNORECASE)
_ISU_SPIN_CODE_RE = re.compile(
    r"^\s*(FCSp|FSSp|FUSp|CCoSp|CoSp|CSSp|CCSp|CUSp|LSp|CSp|SSp|USp|ChSp)(?:[1-4BVbv]*)\s*$",
    re.IGNORECASE,
)
_CANON_JUMP_KIND = {"LZ": "Lz", "LO": "Lo", "A": "A", "T": "T", "S": "S", "F": "F", "EU": "Eu"}
_CANON_SPIN_CODE = {
    "FCSP": "FCSp",
    "FSSP": "FSSp",
    "FUSP": "FUSp",
    "CCOSP": "CCoSp",
    "COSP": "CoSp",
    "CSSP": "CSSp",
    "CCSP": "CCSp",
    "CUSP": "CUSp",
    "LSP": "LSp",
    "CSP": "CSp",
    "SSP": "SSp",
    "USP": "USp",
    "CHSP": "ChSp",
}
_SPIN_TITLES: dict[str, tuple[str, str]] = {
    "FCSp": ("跳进燕式旋转", "Flying Camel Spin"),
    "FSSp": ("跳进蹲踞旋转", "Flying Sit Spin"),
    "FUSp": ("跳进直立旋转", "Flying Upright Spin"),
    "LSp": ("躬身旋转", "Layback Spin"),
    "CCoSp": ("换足联合旋转", "Change-Foot Combination Spin"),
    "CoSp": ("联合旋转", "Combination Spin"),
    "CSSp": ("换足蹲踞旋转", "Change-Foot Sit Spin"),
    "CCSp": ("换足燕式旋转", "Change-Foot Camel Spin"),
    "CUSp": ("换足直立旋转", "Change-Foot Upright Spin"),
    "CSp": ("燕式旋转", "Camel Spin"),
    "SSp": ("蹲踞旋转", "Sit Spin"),
    "USp": ("直立旋转", "Upright Spin"),
    "ChSp": ("编排旋转", "Choreographic Spin"),
}
_JUMP_KIND_NAMES: dict[str, tuple[str, str]] = {
    "T": ("后外点冰", "Toeloop"),
    "S": ("后内结环", "Salchow"),
    "Lo": ("后外结环", "Loop"),
    "F": ("后内点冰", "Flip"),
    "Lz": ("勾手", "Lutz"),
    "A": ("阿克塞尔", "Axel"),
    "Eu": ("Euler", "Euler"),
}
_JUMP_REV_ZH = {1: "一周", 2: "两周", 3: "三周", 4: "四周"}
_AXEL_REV_ZH = {1: "一周半", 2: "两周半", 3: "三周半", 4: "四周半"}
_JUMP_REV_EN = {1: "Single", 2: "Double", 3: "Triple", 4: "Quadruple"}
_CHOREO_FLIGHT_TOKENS = (
    "旋转", "换足", "小跳", "分腿", "劈叉", "fly", "spin", "hop", "split", "leap", "stag", "waltz",
)

TIER_DEFINITIONS = {
    "T1": dict(label_zh="条件稳健", label_en="Conditional",
               summary_zh="在给定尺度、分段和滤波口径下较稳定。没有标定绝对误差。",
               summary_en="Stable under stated assumptions. Absolute accuracy is uncalibrated."),
    "T2": dict(label_zh="模型反演", label_en="Modeled", summary_zh="依赖三维模型、标定或接触假设。",
               summary_en="Depends on the fitted model, calibration or contact assumptions."),
    "T3": dict(label_zh="实验探索", label_en="Exploratory", summary_zh="对视角、局部轨迹或分段敏感。",
               summary_en="Sensitive to viewing angle, local pose or segmentation."),
    "T4": dict(label_zh="边界探针", label_en="Probe", summary_zh="只供定位复看，不作技术判定。",
               summary_en="For review only. No technical calls."),
}


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) < 3 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return 0.0
    val = float(np.corrcoef(a, b)[0, 1])
    return val if np.isfinite(val) else 0.0


def _round(val: float | None, ndigits: int = 2) -> float | None:
    if val is None or not np.isfinite(val):
        return None
    return round(float(val), ndigits)


def _refine_flight_boundary_time(
    t: np.ndarray,
    z_min: np.ndarray,
    ta: float,
    tb: float,
    *,
    rising: bool,
    z_thr: float = 0.010,
) -> tuple[float, bool]:
    """Refine liftoff/touchdown time via sub-frame blade_min_z crossing clamped to [ta, tb]."""
    t_mid = 0.5 * (ta + tb)
    if tb - ta <= 1e-4:
        return t_mid, False
    idx = np.flatnonzero((t >= ta - 0.025) & (t <= tb + 0.025))
    if len(idx) < 2:
        return t_mid, False
    crossings: list[float] = []
    for k in range(len(idx) - 1):
        i0, i1 = int(idx[k]), int(idx[k + 1])
        z0, z1 = float(z_min[i0]), float(z_min[i1])
        if rising and z0 <= z_thr < z1:
            frac = (z_thr - z0) / max(z1 - z0, 1e-9)
            tc = float(t[i0] + frac * (t[i1] - t[i0]))
            if ta - 0.015 <= tc <= tb + 0.015:
                crossings.append(float(np.clip(tc, ta, tb)))
        elif (not rising) and z0 > z_thr >= z1:
            frac = (z0 - z_thr) / max(z0 - z1, 1e-9)
            tc = float(t[i0] + frac * (t[i1] - t[i0]))
            if ta - 0.015 <= tc <= tb + 0.015:
                crossings.append(float(np.clip(tc, ta, tb)))
    if not crossings:
        return t_mid, False
    return (crossings[-1] if rising else crossings[0]), True


def _interp_vec(t_q: float, t: np.ndarray, arr: np.ndarray) -> np.ndarray:
    """Linearly interpolate a (N, D) vector trajectory at continuous time t_q."""
    return np.array([float(np.interp(t_q, t, arr[:, d])) for d in range(arr.shape[1])], dtype=np.float64)


def _metric(
    value: Any,
    unit: str,
    tier: str,
    *,
    uncertainty: str,
    definition: str,
    inputs_priors: str,
    uncertainty_basis: str,
    upgrade_path: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    obj: dict[str, Any] = {
        "value": value,
        "unit": unit,
        "tier": tier,
        "uncertainty": uncertainty,
        "uncertainty_type": "assumptions_or_sensitivity",
        "statistically_calibrated": False,
        "method_card": {
            "definition": definition,
            "inputs_priors": inputs_priors,
            "uncertainty_basis": uncertainty_basis,
            "upgrade_path": upgrade_path,
        },
    }
    if extra:
        obj.update(extra)
    return obj


def _parse_isu_jump(name: str) -> tuple[int, str] | None:
    m = _ISU_JUMP_RE.match(str(name).strip())
    if not m:
        return None
    return int(m.group(1)), m.group(2).upper()


def _neutral_single_jump_code(name: str) -> str:
    parsed = _parse_isu_jump(name)
    if parsed is None:
        return str(name).strip()
    revs, kind_up = parsed
    return f"{revs}{_CANON_JUMP_KIND.get(kind_up, kind_up)}"


def _neutral_jump_code(raw: str) -> str:
    parts = [p.strip() for p in str(raw).split("+") if p.strip()]
    if not parts:
        return str(raw).strip()
    cleaned: list[str] = []
    for p in parts:
        if p.upper() in ("SEQ", "COMBO"):
            continue
        cleaned.append(_neutral_single_jump_code(p))
    return "+".join(cleaned) if cleaned else str(raw).strip()


def _single_jump_titles(code: str) -> tuple[str, str]:
    parsed = _parse_isu_jump(code)
    if parsed is None:
        s = str(code).strip()
        return s, s
    revs, kind_up = parsed
    canon = _CANON_JUMP_KIND.get(kind_up, kind_up)
    zh_kind, en_kind = _JUMP_KIND_NAMES.get(canon, (canon, canon))
    if canon == "Eu":
        return zh_kind, en_kind
    if canon == "A":
        zh_rev = _AXEL_REV_ZH.get(revs, f"{revs}周半")
        zh = f"{zh_kind}{zh_rev}跳"
    else:
        zh_rev = _JUMP_REV_ZH.get(revs, f"{revs}周")
        zh = f"{zh_kind}{zh_rev}跳"
    en = f"{_JUMP_REV_EN.get(revs, str(revs))} {en_kind}"
    return zh, en


def _jump_element_titles(neutral_codes: list[str]) -> tuple[str, str]:
    if not neutral_codes:
        return "跳跃", "Jump"
    if len(neutral_codes) == 1:
        c = neutral_codes[0]
        zh, en = _single_jump_titles(c)
        return f"{zh} · {c}", f"{en} · {c}"
    joined_code = "+".join(neutral_codes)
    zh_parts = []
    en_parts = []
    for c in neutral_codes:
        zh_s, en_s = _single_jump_titles(c)
        zh_parts.append(zh_s[:-1] if zh_s.endswith("跳") else zh_s)
        en_parts.append(en_s)
    return f"{'接'.join(zh_parts)}连跳 · {joined_code}", f"{' – '.join(en_parts)} Combination · {joined_code}"


def _normalize_spin_code(raw_code: str | None, raw_name: str = "") -> str | None:
    for candidate in (raw_code, raw_name):
        if not candidate:
            continue
        m = _ISU_SPIN_CODE_RE.match(str(candidate).strip())
        if m:
            return _CANON_SPIN_CODE.get(m.group(1).upper(), m.group(1))
    low = f"{raw_code or ''} {raw_name or ''}".lower()
    if any(k in low for k in ("飞燕", "跳进燕式", "flying camel")):
        return "FCSp"
    if any(k in low for k in ("躬身", "layback")):
        return "LSp"
    if any(k in low for k in ("换足联合", "末段组合", "组合旋转", "final combination", "change-foot combination")):
        return "CCoSp"
    return None


def _spin_titles(spin_code: str | None, fallback_name: str) -> tuple[str, str]:
    if spin_code and spin_code in _SPIN_TITLES:
        zh, en = _SPIN_TITLES[spin_code]
        return f"{zh} · {spin_code}", f"{en} · {spin_code}"
    clean = str(fallback_name or "Spin").strip()
    return clean, clean


def _nominal_jump_revolutions(name: str) -> float | None:
    parsed = _parse_isu_jump(name)
    if parsed is None:
        return None
    revs, kind = parsed
    return float(revs) + (0.5 if kind == "A" else 0.0)


def _classify_flight(name: str) -> str:
    if _parse_isu_jump(name) is not None:
        return "scored_jump"
    low = str(name).lower()
    if any(tok in low for tok in ("旋转", "spin", "fly", "ccosp", "fcsp", "fcssp", "fssp")):
        return "spin_entry_or_hop"
    return "choreo_leap_or_hop"


def _tilt_resolved_phase(rotation, previous):
    """Azimuth of a fitted SMPL-X frame with its tilt removed.

    The left and anterior axes are orthogonal in the body. Combining the
    horizontal left axis and the forward projection rotated by +90 degrees
    computes the nearest in-plane rotation, even when one axis goes vertical.
    Its amplitude equals 1 + R[2,1]. Only a fully inverted *up* axis is
    singular. Preserve the previous estimate if the frame is unobservable.
    """
    r = np.asarray(rotation, dtype=float)
    lateral = r[:, 0, 0] + 1j * r[:, 1, 0]
    forward = r[:, 0, 2] + 1j * r[:, 1, 2]
    axes = lateral + 1j * forward
    valid = np.abs(axes) > 0.16
    if valid.sum() < 2:
        return previous.copy(), valid
    a = np.unwrap(np.angle(axes[valid]))
    result = np.interp(np.arange(len(r)), np.flatnonzero(valid), a)
    return result, valid


def _turn_support(blade_z, clear, times, start, end):
    """Classify the observed contact pattern, independent of which blade turns.

    A leg can be the faster turning leg throughout a two-blade step. A
    near-ice blade alone is insufficient evidence for a load split.
    """
    m = (start + end) // 2
    q = slice(start, end + 1)
    z = blade_z[q]
    dt = np.diff(times[q])
    if len(dt) and np.any(dt <= 0):
        raise ValueError("Turn interval must run in physical motion order")
    near = (z <= 0.006).all(axis=1)
    both_s = float(np.dot(dt, 0.5 * (near[:-1].astype(float) + near[1:])))
    # Weight by physical time. A pitch excursion at the fastest instant is
    # common, even with the other blade well above the ice throughout.
    single = (clear[q] & ~near).astype(float)
    single_s = float(np.dot(dt, 0.5 * (single[:-1] + single[1:])))
    duration = float(dt.sum())
    fraction = single_s / duration if duration > 0 else 0.0
    central = np.abs(times[q] - 0.5 * (times[start] + times[end])) <= max(0.06, 0.20 * duration)
    # One isolated low point cannot establish a second support. Separate
    # contradictory input (a 'clear' sample with two blades on the ice).
    brush = bool(np.any(near & central))
    sustained = bool((near[1:] & near[:-1] & (central[1:] | central[:-1])).any())
    inconsistent = bool((near & central & clear[q]).any())
    if both_s >= max(0.12, 0.60 * duration):
        mode = "both_near_ice"
    elif fraction >= 0.55 and not sustained and not inconsistent:
        mode = "one_foot"
    else:
        mode = "uncertain_support"
    return dict(
        foot_mode=mode,
        both_near_ice_s=round(both_s, 5),
        clear_support_fraction=round(fraction, 3),
        central_both_near_ice=brush,
        blade_height_mid_mm=np.round(blade_z[m] * 1000.0, 3).tolist(),
        state_range=[int(start), int(end)],
    )


def _exposure_events(events, camera):
    """Translate integer source brackets to motion time, without inventing source ticks."""
    out = deepcopy(events)
    axis = camera.motion_axis()
    intervals = (("range", "pts_range"), ("takeoff", "takeoff_pts"), ("landing", "landing_pts"))
    for group in ("flights", "rotations", "spin_holds", "step_sequences"):
        for event in out.get(group, ()):
            for key, pair in intervals:
                if key not in event and pair not in event:
                    continue
                if pair not in event:
                    raise ValueError(f"Layered events need original {pair}")
                ends = []
                for pts in event[pair]:
                    rows = camera.rows_at(pts)
                    row = rows[np.argmax(camera.weight[rows])]
                    ends.append(float(axis.seconds[axis.row_to_state[row]]))
                if ends[1] < ends[0]:
                    raise ValueError("Event crosses reversed camera times; resolve the endpoint layers")
                event[key] = ends
    return out


def mounted_blade_axes(basis):
    """Ground tangent and upward in-plane direction of a rigid runner.

    The origin of a storage frame may be an ankle centre several cm lateral
    to the steel. Roll is a plane property, independent of that translation.
    Columns of the calibrated basis point to the toe, left, and dorsum.
    """
    basis = np.asarray(basis, float)
    if basis.shape[-2:] != (3, 3) or not np.isfinite(basis).all():
        raise ValueError("Need mounted blade rotations")
    normal = basis[..., 1]
    line = np.cross(normal, [0.0, 0.0, 1.0])
    length = np.linalg.norm(line, axis=-1, keepdims=True)
    tangent = np.where(length > 1.0e-6, line / np.maximum(length, 1.0e-6), basis[..., 0])
    return tangent, np.cross(tangent, normal)


def _exposure_provenance(report, camera, rows):
    """Keep report dynamics on the capture axis and return video lookups in original PTS."""
    axis = camera.motion_axis()
    ticks = camera.pts[rows]
    tb = camera.time_base
    raw = np.unique(camera.pts)
    prov = report["provenance"]
    prov.update(
        clock_policy="layered_exposure_motion_ns",
        frames=len(raw),
        motion_states=len(rows),
        exposure_layers=len(camera.frame),
        motion_rate=camera.motion_rate.tolist(),
        camera_delays_ms={
            str(k): int(camera.delay_ms[np.flatnonzero(camera.shot == k)[0]])
            for k in np.unique(camera.shot)
        },
        motion_seconds_range=axis.seconds[[0, -1]].tolist(),
        source_seconds_range=(raw[[0, -1]] * tb[0] / tb[1]).tolist(),
        source_pts_range=raw[[0, -1]].tolist(),
        motion_hz=prov["native_fps"],
        native_fps=round((len(raw) - 1) * tb[1] / (tb[0] * (raw[-1] - raw[0])), 4),
    )
    report["speed_series"].update(
        motion_ns=axis.time_ns.tolist(),
        source_pts=ticks.tolist(),
        source_frame=camera.frame[rows].tolist(),
    )

    def visit(item):
        if isinstance(item, list):
            for x in item:
                if isinstance(x, (list, dict)):
                    visit(x)
        elif isinstance(item, dict):
            for key, value in list(item.items()):
                if key in (
                    "source_range_s",
                    "source_takeoff_s",
                    "source_landing_s",
                    "source_takeoff_bracket_s",
                    "source_landing_bracket_s",
                ):
                    item[key.replace("source_", "motion_")] = value
                    idx = np.abs(np.asarray(value)[..., None] - axis.seconds).argmin(-1)
                    item[key[:-2] + "_pts"] = ticks[idx].tolist()
                    item[key] = (ticks[idx] * tb[0] / tb[1]).tolist()
                elif isinstance(value, (list, dict)):
                    visit(value)

    visit(report)

    def locator(index):
        state = np.asarray(index, dtype=int)
        if np.any((state < 0) | (state >= len(rows))):
            raise ValueError("Report event points outside motion clock")
        f = rows[state]
        return dict(
            state=state.tolist(),
            frame=camera.frame[f].tolist(),
            pts=camera.pts[f].tolist(),
            shot=camera.shot[f].tolist(),
            motion_ns=axis.time_ns[state].tolist(),
        )

    timeline = report["timeline"]
    timeline["exposures"] = locator(timeline["frame_idx"])
    for event in report["skating_quality"]["footwork_and_turns"]["events"]:
        event["source"] = locator(event["frame"])
    for hop in report["skating_quality"]["footwork_and_turns"].get("hops_and_leaps", []):
        hop["source"] = locator(hop["frame"])
    peak = report["overview"]["peak_speed"]
    if peak.get("frame") is not None:
        peak["source"] = locator(peak["frame"])
    for j in report.get("jumps", []):
        for k in ("takeoff", "landing"):
            if k + "_frame" in j:
                j[k + "_exposure"] = locator(j[k + "_frame"])
    for sp in report.get("spins", []):
        for h in [sp] + sp["holds"]:
            h["exposures"] = locator(h["frame_range"])
            if h.get("steady_core_frame_range") is not None:
                h["core_exposures"] = locator(h["steady_core_frame_range"])
    return report
