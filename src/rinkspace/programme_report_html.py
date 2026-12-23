"""Self-contained offline HTML renderer for a single-programme analysis report.

Consumes the standardized `rinkspace.programme-analysis-report.v1` JSON dict and
produces an interactive, single-programme-only visual review page with:
  - Tier 1..4 transparency badges & expandable 4-part methodology cards
  - Interactive 2D rink map (Speed / Foot Support / Edge Lean / Dwell Heatmap)
  - Synchronized full-programme speed, phase, support, and edge timeline
  - Clickable Jump / Spin / Skating-Quality & Footwork inspection panels
  - Explicit Tier 4 continuous boundary probes (no discrete judging calls)
"""
from __future__ import annotations

import json
from typing import Any


from .analytics.footwork_terms import (
    DETAILS, GRADES, HOPS, NAMES, REASONS, TECHNICAL, TRANSFERS, display_identity, evidence,
)


def _public_footwork(fw):
    """Allow-list the panel payload, including when opening an older report."""
    source = fw.get("actions")
    if source is None:
        source = sorted([*fw.get("events", []), *fw.get("hops_and_leaps", [])],
                        key=lambda e: e.get("source_pts", 0))
    details = {e["source_pts"]: e for group in ("events", "context_candidates", "hops_and_leaps")
               for e in fw.get(group, []) if "source_pts" in e}
    rows = []
    for action in source:
        name = display_identity(action.get("identity", action.get("kind")))
        execution = action.get("execution") or evidence(action)
        reasons = [REASONS[k] for k in execution["reasons"] if k in REASONS]
        if execution["grade"] == "limited" and not reasons:
            reasons = [REASONS["unavailable"]]
        anchor = action.get("parent_pts", action.get("source_pts"))
        event = details.get(anchor, {})
        body = event.get("body_motion", {})
        arcs = event.get("edge_evidence", {})
        foot = action.get("foot")
        rows.append(dict(
            name=NAMES[name], technical=name in TECHNICAL, transfer=name in TRANSFERS,
            hop=name in HOPS, twizzle=name == "twizzle",
            foot=foot if foot in ("L", "R", "L→R", "R→L", "both") else "",
            direction=action.get("direction") if action.get("direction") in ("CW", "CCW") else "",
            pts=action.get("source_pts"), start=action.get("start_pts"), end=action.get("end_pts"),
            t_prog_s=event.get("t_prog_s", action.get("t_prog_s")),
            sequence=bool(action.get("in_registered_step_sequence")),
            difficult=bool(action.get("is_difficult_candidate")),
            grade=GRADES.get(execution["grade"], GRADES["limited"]), reasons=reasons,
            limited=execution["grade"] == "limited",
            hip=body.get("hip_deg"), shoulder=body.get("shoulder_deg"),
            support=DETAILS.get(event.get("foot_mode")),
            edges=[(a.get("edge", "").replace("f", "?"), a.get("samples"), DETAILS.get(a.get("method")))
                   for a in (arcs[k] for k in ("entry", "exit") if k in arcs)],
        ))
    sequences = []
    for review in fw.get("step_sequence_reviews", []):
        sequences.append(dict(
            count=review["candidate_count"], capped=review["capped_count"],
            both=[NAMES[k] for k in review["both_directions"] if k in TECHNICAL],
            pairs=len(review["pairs"]),
            attempts=[dict(foot=a["foot"], names=[NAMES[display_identity(k)] for k in a["kinds"]],
                           issues=[REASONS[k] for k in a["issues"] if k in REASONS])
                      for a in review["attempts"]],
        ))
    return dict(rows=rows, sequences=sequences)


def render_report_html(report: dict[str, Any]) -> str:
    """Render a standalone single-programme HTML report from a report dictionary."""
    sq = report["skating_quality"]
    raw = sq["footwork_and_turns"]
    # Keep internal classifications, model hypotheses and rejected items
    # out of both the table and its embedded data.
    compact = {k: raw[k] for k in ("tier", "method_card") if k in raw}
    compact.update(_public_footwork(raw))
    compact.update(value=len(compact["rows"]), unit="次", uncertainty="动作身份与执行证据分列")
    public = dict(report, skating_quality=dict(sq, footwork_and_turns=compact),
                  jumps=[j for j in report.get("jumps", []) if j["category"] == "scored_jump"])
    safe_json = json.dumps(public, ensure_ascii=False).replace("</", "<\\/")
    pid = str(report.get("provenance", {}).get("programme_id", "programme"))
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>RinkSpace 单节目运动学报告 · {pid}</title>
<style>
  :root {{
    --bg: #0b1018; --panel: #131a26; --panel2: #182233; --border: #25334a;
    --text: #e6edf7; --muted: #8ea0b8; --accent: #38bdf8;
    --t1: #10b981; --t2: #3b82f6; --t3: #f59e0b; --t4: #94a3b8;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
  }}
  .wrap {{ max-width: 1380px; margin: 0 auto; padding: 20px 24px 56px; }}
  header {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
    gap: 12px; border-bottom: 1px solid var(--border); padding-bottom: 14px; margin-bottom: 20px;
  }}
  h1 {{ margin: 0; font-size: 24px; letter-spacing: 0.2px; }}
  .sub {{ color: var(--muted); font-size: 13px; margin-top: 4px; }}
  .policy-pill {{
    font-size: 12px; color: #cbd5e1; background: #172336; border: 1px solid var(--border);
    padding: 6px 10px; border-radius: 999px;
  }}
  .tier-legend {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 10px; margin-bottom: 20px;
  }}
  .tier-box {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 10px 12px; font-size: 12px; color: var(--muted);
  }}
  .badge {{
    display: inline-flex; align-items: center; gap: 4px; font-size: 11px; font-weight: 600;
    padding: 2px 8px; border-radius: 999px; vertical-align: middle; white-space: nowrap;
  }}
  .b-T1 {{ background: rgba(16,185,129,.18); color: #34d399; border: 1px solid rgba(16,185,129,.45); }}
  .b-T2 {{ background: rgba(59,130,246,.18); color: #60a5fa; border: 1px solid rgba(59,130,246,.45); }}
  .b-T3 {{ background: rgba(245,158,11,.15); color: #fbbf24; border: 1px dashed rgba(245,158,11,.65); }}
  .b-T4 {{ background: rgba(148,163,184,.10); color: #cbd5e1; border: 1px dotted rgba(148,163,184,.65); }}
  .section-title {{
    font-size: 17px; font-weight: 650; margin: 26px 0 12px; display: flex; align-items: center; gap: 10px;
  }}
  .cards {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px;
  }}
  .card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 14px 15px; position: relative;
  }}
  .card-top {{ display: flex; justify-content: space-between; align-items: center; gap: 6px; }}
  .card-label {{ font-size: 12px; color: var(--muted); }}
  .card-val {{ font-size: 26px; font-weight: 700; margin: 6px 0 2px; font-variant-numeric: tabular-nums; }}
  .card-unit {{ font-size: 13px; font-weight: 500; color: var(--muted); margin-left: 3px; }}
  .card-unc {{ font-size: 12px; color: #9fb3cc; }}
  .card-note {{ font-size: 11.5px; color: var(--muted); margin-top: 5px; }}
  .info-btn {{
    background: transparent; border: 1px solid var(--border); color: var(--muted);
    width: 20px; height: 20px; border-radius: 999px; cursor: pointer; font-size: 11px; line-height: 18px;
    text-align: center; padding: 0;
  }}
  .info-btn:hover {{ color: var(--text); border-color: var(--accent); }}
  .method-drawer {{
    display: none; margin-top: 10px; padding: 10px; border-radius: 8px;
    background: #0d1420; border: 1px solid #223047; font-size: 11.5px; color: #b9c8dc;
  }}
  .method-drawer.open {{ display: block; }}
  .method-drawer div {{ margin-bottom: 4px; }}
  .method-drawer b {{ color: #e2e8f0; }}
  .stage-grid {{
    display: grid; grid-template-columns: 1.15fr 1fr; gap: 14px; align-items: start;
  }}
  @media (max-width: 980px) {{ .stage-grid {{ grid-template-columns: 1fr; }} }}
  .panel {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px;
  }}
  .toolbar {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; align-items: center; justify-content: space-between; }}
  .btn-group {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .tab-btn {{
    background: var(--panel2); color: #cbd5e1; border: 1px solid var(--border);
    padding: 5px 11px; border-radius: 8px; cursor: pointer; font-size: 12px;
  }}
  .tab-btn.active {{ background: #1e3a5f; border-color: var(--accent); color: #fff; font-weight: 600; }}
  canvas {{ display: block; width: 100%; border-radius: 8px; background: #0c121c; }}
  .readout {{
    display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: #cbd5e1;
    margin-top: 8px; padding: 8px 10px; background: #0e1624; border-radius: 8px; border: 1px solid #1e2c42;
    font-variant-numeric: tabular-nums;
  }}
  .bar-stack {{
    display: flex; height: 22px; border-radius: 8px; overflow: hidden; background: #0d1420;
    border: 1px solid var(--border); margin: 8px 0;
  }}
  .bar-seg {{ height: 100%; display: flex; align-items: center; justify-content: center; font-size: 11px; font-weight: 600; color: #08101a; overflow: hidden; white-space: nowrap; }}
  .legend-row {{ display: flex; flex-wrap: wrap; gap: 12px; font-size: 12px; color: var(--muted); margin-top: 6px; }}
  .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 5px; vertical-align: middle; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; font-variant-numeric: tabular-nums; }}
  th, td {{ padding: 7px 8px; border-bottom: 1px solid #1f2c40; text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; background: #101826; }}
  .elem-pills {{ display: flex; flex-wrap: wrap; gap: 7px; margin-bottom: 12px; }}
  .elem-pill {{
    padding: 6px 12px; border-radius: 999px; font-size: 12.5px; cursor: pointer;
    background: var(--panel2); border: 1px solid var(--border); color: var(--text);
  }}
  .elem-pill.active {{ background: #1d4ed8; border-color: #60a5fa; color: #fff; font-weight: 600; }}
  .probe-box {{
    margin-top: 12px; padding: 12px; border-radius: 10px;
    background: #0d131d; border: 1px dotted #475569;
  }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
  @media (max-width: 860px) {{ .two-col {{ grid-template-columns: 1fr; }} }}
  .small-muted {{ font-size: 12px; color: var(--muted); }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1 id="title">RinkSpace 单节目详细运动学报告</h1>
      <div class="sub" id="subtitle"></div>
      <div class="sub" id="source-scope"></div>
    </div>
    <div class="policy-pill">严格单节目独立分析 · 不含跨节目对比 · 附 Tier 1–4 透明口径</div>
  </header>

  <div class="tier-legend" id="tier-legend"></div>

  <div class="section-title">一、核心滑行指标（含腾空的行进段：已排除旋转及明确原地静止/站立舞蹈段）</div>
  <div class="cards" id="overview-cards"></div>
  <div class="panel" style="margin-top:12px;">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
      <div style="font-size:13px;font-weight:600;">时间构成拆解（总时长 = 有效滑行 + 旋转 + 明确静止/原地舞蹈）</div>
      <div class="small-muted" id="seg-summary"></div>
    </div>
    <div class="bar-stack" id="seg-bar"></div>
    <div class="legend-row" id="seg-list"></div>
  </div>

  <div class="section-title">二、阶段 1 · 2D 互动战术冰场 & 联动多轨时间轴</div>
  <div class="stage-grid">
    <div class="panel">
      <div class="toolbar">
        <div class="btn-group" id="map-layers">
          <button class="tab-btn active" data-layer="speed">速度着色 (T1)</button>
          <button class="tab-btn" data-layer="support">平刃四态支撑</button>
          <button class="tab-btn" data-layer="edge">用刃深度 (T2)</button>
          <button class="tab-btn" data-layer="dwell">停留热力 (T1)</button>
        </div>
        <span class="small-muted" id="map-legend"></span>
      </div>
      <canvas id="rink-canvas" width="760" height="400"></canvas>
      <div class="readout" id="cursor-readout">在右侧时间轴滑动鼠标或点击，可实时联动查看冰面坐标、速度、支撑态与用刃倾角。</div>
    </div>
    <div class="panel">
      <div class="toolbar">
        <span style="font-size:13px;font-weight:600;">全片速度 + 支撑态 + 用刃深度联动轴</span>
        <span class="small-muted">紫灰=旋转 · 深灰=原地静止 · 橙点=单足急转</span>
      </div>
      <canvas id="tl-canvas" width="660" height="400"></canvas>
      <div class="legend-row" id="pacing-summary"></div>
    </div>
  </div>

  <div class="section-title">三、阶段 2 · 跳跃专项剖析卡（含抛物线、惯量收紧及 Tier 4 边界探针）</div>
  <div class="panel">
    <div class="elem-pills" id="jump-pills"></div>
    <div id="jump-detail"></div>
  </div>

  <div class="section-title">四、阶段 2 · 旋转专项剖析卡（分姿态转速、姿态角及 Centering 视线轴分解）</div>
  <div class="panel">
    <div class="elem-pills" id="spin-pills"></div>
    <div id="spin-detail"></div>
  </div>

  <div class="section-title">五、整体滑行质量、步法转体与 3D 立体空间画像</div>
  <div class="two-col" id="quality-grid"></div>
  <div class="panel" id="footwork-panel" style="margin-top:14px;"></div>
</div>

<script id="report-data" type="application/json">{safe_json}</script>
<script>
const R = JSON.parse(document.getElementById("report-data").textContent);

function badge(t) {{
  const d = R.policy.tier_definitions[t] || {{label_zh: t}};
  return `<span class="badge b-${{t}}">${{t}} · ${{d.label_zh}}</span>`;
}}

function renderMethodCard(id, m) {{
  if (!m || !m.method_card) return "";
  const c = m.method_card;
  return `<div class="method-drawer" id="mc-${{id}}">
    <div><b>定义：</b>${{c.definition}}</div>
    <div><b>输入与先验：</b>${{c.inputs_priors}}</div>
    <div><b>本节目误差界：</b>${{c.uncertainty_basis}}</div>
    <div><b>升阶条件：</b>${{c.upgrade_path}}</div>
  </div>`;
}}

function metricCard(id, title, m, extraNote="") {{
  const val = (m.value === null || m.value === undefined) ? "—" : m.value;
  return `<div class="card">
    <div class="card-top">
      <span class="card-label">${{title}}</span>
      <span style="display:flex;gap:5px;align-items:center;">
        ${{badge(m.tier)}}
        <button class="info-btn" onclick="document.getElementById('mc-${{id}}').classList.toggle('open')" title="查看定义与误差界">?</button>
      </span>
    </div>
    <div class="card-val">${{val}}<span class="card-unit">${{m.unit || ""}}</span></div>
    <div class="card-unc">${{m.uncertainty || ""}}</div>
    ${{extraNote ? `<div class="card-note">${{extraNote}}</div>` : ""}}
    ${{renderMethodCard(id, m)}}
  </div>`;
}}

// Header & Legend
document.getElementById("title").textContent = `RinkSpace 单节目运动学报告 · ${{R.provenance.programme_id}}`;
document.getElementById("subtitle").textContent =
  `原片 ${{R.provenance.frames}} 帧 @ ${{R.provenance.native_fps}} fps · ` +
  (R.provenance.motion_states ? `动作 ${{R.provenance.motion_states}} 个时刻 @ ${{R.provenance.motion_hz}} Hz · ` : "") +
  `时长 ${{R.provenance.duration_s}} s · ` +
  `裸足模型高 ${{(R.provenance.stature_barefoot_m * 100).toFixed(1)}} cm · ` +
  `相机视线分解: ${{R.provenance.has_camera_los ? "已绑定标定相机" : "无相机光心（仅 PCA）"}} · 参数哈希 ${{R.provenance.parameter_sha256.slice(0, 12)}}`;

const prov = R.provenance;
function sourceLabel(point, i) {{
  if (!point) return "";
  const pts = (i === undefined) ? point.pts : point.pts[i];
  const frame = (i === undefined) ? point.frame : point.frame[i];
  const ms = Math.round(pts * prov.time_base[0] * 1000 / prov.time_base[1]);
  const pad = (v,n) => String(v).padStart(n,"0");
  return pad(Math.floor(ms/60000),2) + ":" + pad(Math.floor(ms/1000)%60,2)
    + "." + pad(ms%1000,3) + " · F" + frame;
}}
function sourceRange(x) {{
  return x ? sourceLabel(x,0) + " ～ " + sourceLabel(x,1) : "";
}}
document.getElementById("source-scope").textContent = [
  `原片 PTS ${{prov.source_pts_range.join("–")}} · 时基 ${{prov.time_base.join("/")}}`,
  `下半身推断 ${{prov.lower_body_inferred_count}} 帧 · 身份存疑 ${{prov.identity_suspect_count}} 帧 · 几何复核 ${{prov.geometry_review_count}} 帧`,
  !prov.metric_scale_verified && "绝对尺度待校准",
  !prov.accuracy_accepted && "轨迹精度待验收"
].filter(Boolean).join(" · ");

document.getElementById("tier-legend").innerHTML = Object.entries(R.policy.tier_definitions)
  .map(([k, v]) => `<div class="tier-box">${{badge(k)}} <span style="margin-left:4px;color:#cbd5e1;font-weight:600;">${{v.label_en}}</span><div style="margin-top:5px;">${{v.summary_zh}}</div></div>`).join("");

// Overview cards
const ov = R.overview;
document.getElementById("overview-cards").innerHTML = [
  metricCard("ov_avg", "行进段均速（主指标）", ov.active_average_speed, `全片均速（含旋转/原地）: ${{ov.active_average_speed.all_programme_mean_kmh}} km/h`),
  metricCard("ov_pk", "峰值滑行速度", ov.peak_speed, ov.peak_speed.source ? "原片 " + sourceLabel(ov.peak_speed.source) : `出现在节目第 ${{ov.peak_speed.t_prog_s}} s`),
  metricCard("ov_dist", "有效滑行距离", ov.active_distance, `全片总路径长: ${{ov.active_distance.total_distance_m}} m`),
  metricCard("ov_cov", "几何冰面覆盖 (r=1.5m)", ov.ice_coverage_geometric, `高速(≥18 km/h)覆盖 ${{ov.ice_coverage_geometric.high_speed_sweep_r15_pct}}% · 近围挡3m ${{ov.ice_coverage_geometric.near_board_3m_pct}}%`),
  metricCard("ov_hs", "高速滑行占比 (≥18 km/h)", ov.high_speed_ratio, `四象限极差 ${{ov.ice_coverage_geometric.quadrant_max_minus_min_pp ?? "—"}} pp · 均衡熵 ${{ov.ice_coverage_geometric.quadrant_balance_entropy}}`),
].join("");

// Segmentation bar
const seg = R.segmentation;
const pAct = seg.active_skating_duration_s / seg.total_duration_s * 100;
const pSp = seg.spin_duration_s / seg.total_duration_s * 100;
const pSt = seg.stationary_duration_s / seg.total_duration_s * 100;
document.getElementById("seg-summary").textContent =
  `总时长 ${{seg.total_duration_s}}s = 有效滑行 ${{seg.active_skating_duration_s}}s (${{pAct.toFixed(1)}}%) + 旋转 ${{seg.spin_duration_s}}s (${{pSp.toFixed(1)}}%) + 原地静止/舞蹈 ${{seg.stationary_duration_s}}s (${{pSt.toFixed(1)}}%)`;
document.getElementById("seg-bar").innerHTML = `
  <div class="bar-seg" style="width:${{pAct}}%;background:#38bdf8;">有效滑行 ${{seg.active_skating_duration_s}}s</div>
  <div class="bar-seg" style="width:${{pSp}}%;background:#a78bfa;">旋转 ${{seg.spin_duration_s}}s</div>
  <div class="bar-seg" style="width:${{pSt}}%;background:#94a3b8;">原地 ${{seg.stationary_duration_s}}s</div>`;
const STAT_ROLE_ZH = {{
  opening_hold_or_dance: "开场定格",
  mid_in_place_dance: "原地造型",
  post_spin_exit_hold: "旋转退出停顿",
  closing_hold: "收尾定格"
}};
document.getElementById("seg-list").innerHTML = seg.stationary_intervals.length
  ? "已自动排除原地段：" + seg.stationary_intervals.map(s => `<span>${{STAT_ROLE_ZH[s.role] || s.role}} [${{s.t_prog_range[0]}}–${{s.t_prog_range[1]}}s, ${{s.duration_s}}s, 净移${{s.net_displacement_m}}m]</span>`).join(" · ")
  : "本节目未检出 ≥0.5s 原地静止段。";

// ---- Stage 1: Interactive 2D Rink Map + Synchronized Timeline ----
const tl = R.timeline;
let curLayer = "speed";
let curIdx = -1;

function speedColor(v) {{
  const t = Math.max(0, Math.min(1, (v - 4) / 22));
  const r = Math.round(56 + t * 194);
  const g = Math.round(189 - Math.abs(t - 0.5) * 120 + (t < 0.5 ? 40 : -80));
  const b = Math.round(248 - t * 210);
  return `rgb(${{r}},${{Math.max(40, Math.min(235, g))}},${{b}})`;
}}
const SUP_COLORS = ["#f97316", "#38bdf8", "#fb7185", "#94a3b8", "#34d399", "#fbbf24"];
const SUP_NAMES = ["腾空", "明确左足", "明确右足", "换足低浮过渡", "稳态共滑双足", "贴冰存疑/压步"];
const PHASE_NAMES = ["有效滑行", "旋转", "原地静止/舞蹈", "跳跃腾空"];

function edgeColor(deg) {{
  const a = Math.min(1, Math.abs(deg) / 30);
  if (Math.abs(deg) < 8) return "rgba(148,163,184,0.45)";
  return deg > 0 ? `rgba(56,189,248,${{0.35 + 0.65 * a}})` : `rgba(244,114,182,${{0.35 + 0.65 * a}})`;
}}

function drawRink() {{
  const cv = document.getElementById("rink-canvas");
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  const pad = 26;
  const L = R.provenance.rink_geometry_m.length || 60;
  const B = R.provenance.rink_geometry_m.width || 30;
  const cr = R.provenance.rink_geometry_m.corner_radius || 8.5;
  const sc = Math.min((W - 2 * pad) / L, (H - 2 * pad) / B);
  const ox = W / 2, oy = H / 2;
  const X = x => ox + x * sc;
  const Y = y => oy - y * sc;

  // Rink outline
  const rx = L / 2 * sc, ry = B / 2 * sc, rr = cr * sc;
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(ox - rx + rr, oy - ry);
  ctx.lineTo(ox + rx - rr, oy - ry);
  ctx.quadraticCurveTo(ox + rx, oy - ry, ox + rx, oy - ry + rr);
  ctx.lineTo(ox + rx, oy + ry - rr);
  ctx.quadraticCurveTo(ox + rx, oy + ry, ox + rx - rr, oy + ry);
  ctx.lineTo(ox - rx + rr, oy + ry);
  ctx.quadraticCurveTo(ox - rx, oy + ry, ox - rx, oy + ry - rr);
  ctx.lineTo(ox - rx, oy - ry + rr);
  ctx.quadraticCurveTo(ox - rx, oy - ry, ox - rx + rr, oy - ry);
  ctx.closePath();
  ctx.fillStyle = "#101b2c";
  ctx.fill();
  ctx.clip();

  // Optional dwell heatmap
  if (curLayer === "dwell") {{
    const g = R.overview.ice_coverage_geometric.dwell_grid_6x12_s;
    const maxV = Math.max(1e-3, ...g.flat());
    for (let r = 0; r < 6; r++) {{
      for (let c = 0; c < 12; c++) {{
        const v = g[r][c];
        if (v <= 0) continue;
        const a = Math.min(0.85, Math.sqrt(v / maxV) * 0.85);
        ctx.fillStyle = `rgba(56,189,248,${{a}})`;
        const x0 = -L / 2 + c * 5, y0 = -B / 2 + r * 5;
        ctx.fillRect(X(x0), Y(y0 + 5), 5 * sc, 5 * sc);
      }}
    }}
  }}

  // Subtle ice markings (center line, blue lines, center circle)
  ctx.strokeStyle = "rgba(148,163,184,0.18)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(X(0), Y(-B / 2)); ctx.lineTo(X(0), Y(B / 2));
  ctx.moveTo(X(-7.5), Y(-B / 2)); ctx.lineTo(X(-7.5), Y(B / 2));
  ctx.moveTo(X(7.5), Y(-B / 2)); ctx.lineTo(X(7.5), Y(B / 2));
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(X(0), Y(0), 4.5 * sc, 0, Math.PI * 2);
  ctx.stroke();

  // Trajectory segments
  ctx.lineWidth = curLayer === "dwell" ? 1.5 : 2.6;
  ctx.lineCap = "round";
  for (let i = 1; i < tl.count; i++) {{
    ctx.beginPath();
    ctx.moveTo(X(tl.com_x_m[i - 1]), Y(tl.com_y_m[i - 1]));
    ctx.lineTo(X(tl.com_x_m[i]), Y(tl.com_y_m[i]));
    if (curLayer === "speed") ctx.strokeStyle = speedColor(tl.speed_kmh[i]);
    else if (curLayer === "support") ctx.strokeStyle = SUP_COLORS[tl.support_tri_state[i]] || "#94a3b8";
    else if (curLayer === "edge") ctx.strokeStyle = edgeColor(tl.signed_lean_deg[i]);
    else ctx.strokeStyle = "rgba(226,232,240,0.45)";
    ctx.stroke();
  }}

  // Jump & Spin markers
  R.jumps.filter(j => j.category === "scored_jump").forEach(j => {{
    const idx = tl.t_prog_s.findIndex(t => t >= j.t_prog_takeoff_s);
    if (idx < 0) return;
    ctx.fillStyle = "#fbbf24";
    ctx.beginPath(); ctx.arc(X(tl.com_x_m[idx]), Y(tl.com_y_m[idx]), 5, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#fef3c7"; ctx.font = "bold 11px sans-serif";
    ctx.fillText(j.name, X(tl.com_x_m[idx]) + 7, Y(tl.com_y_m[idx]) + 4);
  }});
  R.spins.forEach(s => {{
    const midT = 0.5 * (s.t_prog_range[0] + s.t_prog_range[1]);
    const idx = tl.t_prog_s.findIndex(t => t >= midT);
    if (idx < 0) return;
    ctx.strokeStyle = "#c084fc"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(X(tl.com_x_m[idx]), Y(tl.com_y_m[idx]), 7, 0, Math.PI * 2); ctx.stroke();
  }});

  // Active cursor
  if (curIdx >= 0 && curIdx < tl.count) {{
    ctx.fillStyle = "#ffffff";
    ctx.beginPath(); ctx.arc(X(tl.com_x_m[curIdx]), Y(tl.com_y_m[curIdx]), 6, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = "#0ea5e9"; ctx.lineWidth = 2.5; ctx.stroke();
  }}
  ctx.restore();

  // Rink border stroke
  ctx.strokeStyle = "#475569"; ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(ox - rx + rr, oy - ry); ctx.lineTo(ox + rx - rr, oy - ry);
  ctx.quadraticCurveTo(ox + rx, oy - ry, ox + rx, oy - ry + rr);
  ctx.lineTo(ox + rx, oy + ry - rr); ctx.quadraticCurveTo(ox + rx, oy + ry, ox + rx - rr, oy + ry);
  ctx.lineTo(ox - rx + rr, oy + ry); ctx.quadraticCurveTo(ox - rx, oy + ry, ox - rx, oy + ry - rr);
  ctx.lineTo(ox - rx, oy - ry + rr); ctx.quadraticCurveTo(ox - rx, oy - ry, ox - rx + rr, oy - ry);
  ctx.stroke();

  const legends = {{
    speed: "蓝 5 km/h → 黄 15 → 红 25+ km/h · 黄点=计分跳 · 紫圈=旋转",
    support: "青=明确左足 · 粉=明确右足 · 灰=换足过渡 · 黄=贴冰存疑/压步 · 绿=稳态双足 · 橙=腾空",
    edge: "青=左倾/逆时针弧 · 粉=右倾/顺时针弧 · 灰=浅刃(<8°)",
    dwell: "亮青=有效滑行高频停留区 (5×5 m 网格)"
  }};
  document.getElementById("map-legend").textContent = legends[curLayer];
}}

function drawTimeline() {{
  const cv = document.getElementById("tl-canvas");
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  const pl = 42, pr = 14, pt = 22, speedH = 215, gap = 16, supH = 26, edgeH = 82;
  const plotW = W - pl - pr;
  const dur = R.provenance.duration_s;
  const tx = t => pl + (t / Math.max(dur, 1e-3)) * plotW;
  const maxV = Math.max(28, Math.ceil(Math.max(...tl.speed_kmh) / 5) * 5);
  const vy = v => pt + speedH - (v / maxV) * speedH;

  // Phase shaded regions (spins & stationary)
  R.segmentation.spin_intervals.forEach(s => {{
    ctx.fillStyle = "rgba(167,139,250,0.16)";
    ctx.fillRect(tx(s.t_prog_range[0]), pt, tx(s.t_prog_range[1]) - tx(s.t_prog_range[0]), speedH);
  }});
  R.segmentation.stationary_intervals.forEach(s => {{
    ctx.fillStyle = "rgba(148,163,184,0.20)";
    ctx.fillRect(tx(s.t_prog_range[0]), pt, tx(s.t_prog_range[1]) - tx(s.t_prog_range[0]), speedH);
  }});

  // Grid lines
  ctx.strokeStyle = "#1e293b"; ctx.lineWidth = 1; ctx.fillStyle = "#64748b"; ctx.font = "11px sans-serif";
  for (let v = 0; v <= maxV; v += 5) {{
    const y = vy(v);
    ctx.beginPath(); ctx.moveTo(pl, y); ctx.lineTo(W - pr, y); ctx.stroke();
    ctx.fillText(v, 10, y + 4);
  }}
  // Active average speed dashed line
  const avgY = vy(R.overview.active_average_speed.value);
  ctx.save(); ctx.setLineDash([5, 4]); ctx.strokeStyle = "rgba(16,185,129,0.75)";
  ctx.beginPath(); ctx.moveTo(pl, avgY); ctx.lineTo(W - pr, avgY); ctx.stroke(); ctx.restore();

  // Review is a statistical qualifier. The speed curve covers every interval.
  ctx.fillStyle = "rgba(251,191,36,.15)";
  for (let i = 1; i < tl.count; i++) {{
    if (!tl.speed_review[i-1] && !tl.speed_review[i]) continue;
    const a = tx(tl.t_prog_s[i-1]), b = tx(tl.t_prog_s[i]);
    ctx.fillRect(a, pt, b-a, speedH);
  }}
  // Speed polyline
  ctx.beginPath();
  for (let i = 0; i < tl.count; i++) {{
    const x = tx(tl.t_prog_s[i]), y = vy(tl.speed_kmh[i]);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }}
  ctx.strokeStyle = "#38bdf8"; ctx.lineWidth = 2; ctx.stroke();

  // Scored jumps markers on speed curve
  R.jumps.filter(j => j.category === "scored_jump").forEach(j => {{
    const x = tx(j.t_prog_takeoff_s);
    ctx.strokeStyle = "rgba(251,191,36,0.7)"; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(x, pt); ctx.lineTo(x, pt + speedH); ctx.stroke();
    ctx.fillStyle = "#fbbf24"; ctx.font = "bold 10px sans-serif";
    ctx.fillText(j.name, x + 2, pt + 11);
  }});

  // Turn dots along bottom of speed track
  R.skating_quality.footwork_and_turns.rows.forEach(ev => {{
    if (ev.t_prog_s == null || ev.hop) return;
    ctx.fillStyle = ev.twizzle ? "#f43f5e" : "#fb923c";
    ctx.beginPath(); ctx.arc(tx(ev.t_prog_s), pt + speedH - 4, ev.twizzle ? 3.5 : 2.2, 0, Math.PI * 2); ctx.fill();
  }});

  // Track 2: Support tri-state ribbon
  const supY = pt + speedH + gap;
  ctx.fillStyle = "#94a3b8"; ctx.font = "10.5px sans-serif"; ctx.fillText("支撑", 6, supY + 16);
  const segW = Math.max(1.2, plotW / Math.max(tl.count, 1));
  for (let i = 0; i < tl.count; i++) {{
    ctx.fillStyle = tl.phase[i] === 1 ? "#7c3aed" : (tl.phase[i] === 2 ? "#475569" : SUP_COLORS[tl.support_tri_state[i]]);
    ctx.fillRect(tx(tl.t_prog_s[i]), supY, segW + 0.5, supH);
  }}

  // Track 3: Signed edge lean track (-40..+40 deg)
  const edY = supY + supH + gap;
  const edMid = edY + edgeH / 2;
  ctx.fillStyle = "#94a3b8"; ctx.fillText("刃倾", 6, edMid + 4);
  ctx.strokeStyle = "#334155"; ctx.beginPath(); ctx.moveTo(pl, edMid); ctx.lineTo(W - pr, edMid); ctx.stroke();
  for (let i = 0; i < tl.count; i++) {{
    const d = Math.max(-42, Math.min(42, tl.signed_lean_deg[i]));
    const bh = (d / 42) * (edgeH / 2);
    ctx.fillStyle = d >= 0 ? "rgba(56,189,248,0.75)" : "rgba(244,114,182,0.75)";
    ctx.fillRect(tx(tl.t_prog_s[i]), d >= 0 ? edMid - bh : edMid, segW + 0.4, Math.abs(bh));
  }}

  // Cursor vertical line
  if (curIdx >= 0 && curIdx < tl.count) {{
    const cx = tx(tl.t_prog_s[curIdx]);
    ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(cx, pt); ctx.lineTo(cx, edY + edgeH); ctx.stroke();
  }}
}}

document.getElementById("map-layers").addEventListener("click", e => {{
  const btn = e.target.closest(".tab-btn");
  if (!btn) return;
  document.querySelectorAll("#map-layers .tab-btn").forEach(b => b.classList.remove("active"));
  btn.classList.add("active");
  curLayer = btn.dataset.layer;
  drawRink();
}});

const tlCanvas = document.getElementById("tl-canvas");
function handleTimelinePointer(e) {{
  const rect = tlCanvas.getBoundingClientRect();
  const xPx = (e.clientX - rect.left) * (tlCanvas.width / rect.width);
  const frac = Math.max(0, Math.min(1, (xPx - 42) / (tlCanvas.width - 56)));
  const tTarget = frac * R.provenance.duration_s;
  let best = 0;
  for (let i = 0; i < tl.count; i++) {{
    if (Math.abs(tl.t_prog_s[i] - tTarget) < Math.abs(tl.t_prog_s[best] - tTarget)) best = i;
  }}
  curIdx = best;
  drawTimeline();
  drawRink();
  const ec = ["中性/平刃", "FO 前外", "FI 前内", "BO 后外", "BI 后内"][tl.edge_code[best]];
  document.getElementById("cursor-readout").innerHTML =
    `<span>节目 ${{tl.t_prog_s[best].toFixed(2)}} s</span>` +
    (tl.exposures ? "<span><b>原片 " + sourceLabel(tl.exposures,best) + "</b></span>" : "") +
    `<span><b>速度：</b>${{tl.speed_kmh[best].toFixed(1)}} km/h${{tl.speed_review[best] ? " · 存疑" : ""}}</span>` +
    `<span><b>阶段：</b>${{PHASE_NAMES[tl.phase[best]]}}</span>` +
    `<span><b>支撑：</b>${{SUP_NAMES[tl.support_tri_state[best]]}}</span>` +
    `<span><b>向心/鞋刀倾角：</b>${{tl.signed_lean_deg[best]}}° / ${{tl.skate_roll_deg ? tl.skate_roll_deg[best] + "°" : "—"}} (${{ec}})</span>` +
    `<span><b>XYZ：</b>(${{tl.com_x_m[best]}}, ${{tl.com_y_m[best]}}, ${{tl.com_z_m[best]}}) m</span>`;
}}
tlCanvas.addEventListener("mousemove", handleTimelinePointer);
tlCanvas.addEventListener("click", handleTimelinePointer);

const hp = R.pacing_and_distribution.halves_profile;
const oip = R.pacing_and_distribution.open_ice_pacing || {{}};
const fzw = oip.dense_footwork_window;
document.getElementById("pacing-summary").innerHTML =
  `<span><b>全有效滑行前/后半程：</b>${{hp.first_half.active_mean_kmh}} → ${{hp.second_half.active_mean_kmh}} km/h (${{(hp.second_to_first_speed_ratio * 100).toFixed(1)}}%)</span>` +
  (oip.open_ice_second_to_first_ratio ? `<span><b>开放冰面巡航前/后半程：</b>${{oip.open_ice_halves_kmh[0]}} → ${{oip.open_ice_halves_kmh[1]}} km/h (${{(oip.open_ice_second_to_first_ratio * 100).toFixed(1)}}% · 时长 ${{oip.open_ice_halves_duration_s[0]}}s / ${{oip.open_ice_halves_duration_s[1]}}s · P75 ${{oip.cruising_p75_halves_kmh[0]}}→${{oip.cruising_p75_halves_kmh[1]}})</span>` : "") +
  (fzw ? `<span><b>高密转体步法窗：</b>[${{fzw.t_prog_range[0]}}–${{fzw.t_prog_range[1]}}s, ${{fzw.turn_count}} 转, 均速 ${{fzw.active_mean_kmh}} km/h]</span>` : "");

// ---- Stage 2: Jump Inspector (strictly scored technical jumps) ----
let selJump = 0;
const SCORED_JUMPS = R.jumps.filter(j => j.category === "scored_jump");
function renderJumps() {{
  const pills = document.getElementById("jump-pills");
  if (!SCORED_JUMPS.length) {{ document.getElementById("jump-detail").innerHTML = "<div class='small-muted'>无已登记计分跳跃。</div>"; return; }}
  pills.innerHTML = SCORED_JUMPS.map((j, i) => {{
    const tag = j.combo_group ? " · " + j.combo_group : "";
    const codeLbl = j.neutral_code || j.name;
    return `<button class="elem-pill ${{i === selJump ? "active" : ""}}" onclick="selJump=${{i}};renderJumps();">${{codeLbl}} (${{j.t_prog_takeoff_s}}s)${{tag}}</button>`;
  }}).join("");
  const j = SCORED_JUMPS[selJump];
  const m = j.metrics;
  const hSub = `理论 1/8gT²=${{m.com_height_rise.theoretical_gT2_cm}}cm · 冰刀离冰峰=${{m.com_height_rise.lowest_blade_peak_cm}}cm`;
  const losTxt = m.horizontal_distance.flight_vs_los_deg !== undefined ? ` · 视线夹角 ${{m.horizontal_distance.flight_vs_los_deg}}°` : "";
  const angTxt = m.takeoff_angle_deg.value !== null ? ` · 仰角 ${{m.takeoff_angle_deg.value}}°` : "";
  const prepTxt = m.prep_telegraphing_time.combo_transition_s !== undefined && m.prep_telegraphing_time.combo_transition_s !== null
    ? ` · 连跳衔接 ${{m.prep_telegraphing_time.combo_transition_s}}s`
    : (m.prep_telegraphing_time.value !== null ? ` · 助滑 ${{m.prep_telegraphing_time.value}}s` : "");
  const toProbe = j.profile.takeoff_blade_roll_probe;
  const toSeq = (toProbe.signed_edge_deg || toProbe.boot_lean_deg || []).join(", ");
  const toFootZh = toProbe.gliding_foot === "left" ? "左" : (toProbe.gliding_foot === "right" ? "右" : "支撑");
  const laProbe = j.profile.landing_yaw_probe;
  const tdTxt = laProbe.touchdown_blade_vs_exit_deg !== undefined ? `触冰时刻 ${{laProbe.touchdown_blade_vs_exit_deg}}° · 序列 ` : "";
  const cushCm = m.landing_equiv_g_force.com_cushion_cm ?? "—";
  const cushDeg = m.landing_equiv_g_force.knee_cushion_deg ?? "—";
  document.getElementById("jump-detail").innerHTML = `
    ${{j.takeoff_exposure ? "<p>原片起跳附近 " + sourceLabel(j.takeoff_exposure) + "　落冰附近 " + sourceLabel(j.landing_exposure) + "</p>" : ""}}
    <div class="cards">
      ${{metricCard("jh", "质心抬升高度", m.com_height_rise, hSub)}}
      ${{metricCard("jd", "水平跨越远度", m.horizontal_distance, `腾空 ${{m.flight_time.value}} s (${{m.flight_time.uncertainty}})${{angTxt}}${{losTxt}}`)}}
      ${{metricCard("jv", "滑出速度保持率", m.entry_exit_speed, `进速 ${{m.entry_exit_speed.entry_kmh ?? m.entry_exit_speed.approach_window_kmh ?? "—"}} → 出速 ${{m.entry_exit_speed.exit_kmh ?? m.entry_exit_speed.landing_window_kmh ?? "—"}} km/h${{m.entry_exit_speed.exit_kmh == null || m.entry_exit_speed.entry_kmh == null ? "（缺少合格样本的一侧显示时间窗质心均速，存疑）" : ""}}${{prepTxt}}`)}}
      ${{metricCard("jr", "空中峰值转速", m.peak_rotational_speed, m.inertia_compression_ratio.value !== null ? `均速 ${{m.peak_rotational_speed.mean_rps}} rev/s · 惯量压缩 ${{m.inertia_compression_ratio.value}}× (收紧 ${{m.inertia_compression_ratio.time_to_tight_air_ms}}ms)` : `均速 ${{m.peak_rotational_speed.mean_rps}} rev/s`)}}
      ${{metricCard("ja", "离冰至触冰空中实转", m.air_revolutions, `约 ${{Math.round(m.air_revolutions.value * 360)}}° · 肩转 ${{m.air_revolutions.shoulder_rev}} 圈（物理腾空段，非裁判周数判定）`)}}
      ${{metricCard("jg", "空中轴倾 & 落冰缓冲", m.air_axis_tilt, `最大轴倾 ${{m.air_axis_tilt.max_deg}}° · 落冰质心缓冲下沉 ${{cushCm}} cm（屈膝 +${{cushDeg}}°）`)}}
    </div>
    <div class="two-col" style="margin-top:12px;">
      <div>
        <div class="small-muted" style="margin-bottom:6px;">侧视弹道剖面：模型质心(青) vs 重力抛物线(绿虚线，RMS=${{j.ballistic_rms_mm}}mm) vs 最低钢刃(橙)</div>
        <canvas id="jump-parabola" width="560" height="220"></canvas>
      </div>
      <div><div class="small-muted" style="margin-bottom:6px;">空中转体转速 (rev/s, 青) 与比转动惯量 k_zz² = I_zz/M (m², 粉)</div>
        <canvas id="jump-spin-chart" width="560" height="220"></canvas>
      </div>
    </div>
    <div class="probe-box">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
        <span style="font-size:12.5px;font-weight:600;">边界探针：连续物理信号（绝不给出 e/! 或 q/&lt; 裁判式判定）</span>
        ${{badge("T4")}}
      </div>
      <div class="small-muted">
        <b>起跳滑行${{toFootZh}}脚连续刃倾角（外刃+ / 内刃−，±${{toProbe.uncertainty_half_band_deg}}° 带）：</b>
        [${{toSeq}}]° · ${{toProbe.note_zh}}<br/>
        <b>落冰前后冰刀相对滑出轴偏角（单帧量化 ≈ ${{laProbe.single_frame_quantization_deg}}°）：</b>
        ${{tdTxt}}[${{laProbe.blade_vs_exit_axis_deg.join(", ")}}]° · ${{laProbe.note_zh}}
      </div>
    </div>`;
  drawJumpCharts(j);
}}

function drawJumpCharts(j) {{
  const p = j.profile;
  // Parabola
  const c1 = document.getElementById("jump-parabola"), ctx = c1.getContext("2d");
  const W = c1.width, H = c1.height, pl = 38, pr = 12, pt = 14, pb = 22;
  const sMin = Math.min(...p.s_horiz_m), sMax = Math.max(...p.s_horiz_m, sMin + 0.5);
  const zMax = Math.max(1.5, ...p.com_z_m) + 0.1;
  const X = s => pl + (s - sMin) / (sMax - sMin) * (W - pl - pr);
  const Y = z => H - pb - (z / zMax) * (H - pt - pb);
  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = "#1e293b"; ctx.beginPath(); ctx.moveTo(pl, Y(0)); ctx.lineTo(W - pr, Y(0)); ctx.stroke();
  const drawLine = (ys, col, dash=[]) => {{
    ctx.save(); ctx.setLineDash(dash); ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath();
    let penDown = false;
    p.s_horiz_m.forEach((s, i) => {{
      if (ys[i] === null || ys[i] === undefined) {{ penDown = false; return; }}
      if (!penDown) {{ ctx.moveTo(X(s), Y(ys[i])); penDown = true; }} else ctx.lineTo(X(s), Y(ys[i]));
    }});
    ctx.stroke(); ctx.restore();
  }};
  drawLine(p.com_z_m, "#38bdf8");
  drawLine(p.ballistic_air_z_m || p.ballistic_z_m, "#10b981", [5, 4]);
  drawLine(p.blade_min_z_m, "#fb923c");
  ctx.fillStyle = "#94a3b8"; ctx.font = "11px sans-serif";
  ctx.fillText("0m", 8, Y(0) + 4); ctx.fillText(zMax.toFixed(1) + "m", 4, pt + 6);

  // Spin + I_zz
  const c2 = document.getElementById("jump-spin-chart"), ctx2 = c2.getContext("2d");
  const tMin = p.t_rel_s[0], tMax = p.t_rel_s[p.t_rel_s.length - 1];
  const oMax = Math.max(6, ...p.omega_hip_rps) * 1.1;
  const iMax = Math.max(0.03, ...p.I_zz_m2) * 1.1;
  const X2 = t => pl + (t - tMin) / Math.max(tMax - tMin, 1e-3) * (W - pl - pr);
  ctx2.clearRect(0, 0, W, H);
  ctx2.strokeStyle = "#38bdf8"; ctx2.lineWidth = 2; ctx2.beginPath();
  p.t_rel_s.forEach((t, i) => {{ const y = H - pb - (p.omega_hip_rps[i] / oMax) * (H - pt - pb); if (i === 0) ctx2.moveTo(X2(t), y); else ctx2.lineTo(X2(t), y); }});
  ctx2.stroke();
  ctx2.strokeStyle = "#f472b6"; ctx2.lineWidth = 2; ctx2.beginPath();
  p.t_rel_s.forEach((t, i) => {{ const y = H - pb - (p.I_zz_m2[i] / iMax) * (H - pt - pb); if (i === 0) ctx2.moveTo(X2(t), y); else ctx2.lineTo(X2(t), y); }});
  ctx2.stroke();
  ctx2.fillStyle = "#38bdf8"; ctx2.font = "11px sans-serif"; ctx2.fillText(oMax.toFixed(1) + " rps", 4, pt + 8);
  ctx2.fillStyle = "#f472b6"; ctx2.fillText("I_zz", W - 32, pt + 8);
}}

// ---- Stage 2: Spin Inspector ----
let selSpin = 0;
const HOLD_PALETTE = ["#38bdf8", "#a78bfa", "#34d399", "#fbbf24"];
function renderSpins() {{
  const pills = document.getElementById("spin-pills");
  if (!R.spins.length) {{ document.getElementById("spin-detail").innerHTML = "<div class='small-muted'>无已登记旋转。</div>"; return; }}
  pills.innerHTML = R.spins.map((s, i) =>
    `<button class="elem-pill ${{i === selSpin ? "active" : ""}}" onclick="selSpin=${{i}};renderSpins();">${{s.title_zh || s.name}} (${{s.t_prog_range[0]}}–${{s.t_prog_range[1]}}s)</button>`
  ).join("");
  const s = R.spins[selSpin];
  const m = s.metrics;
  const holdsRows = s.holds.map((h, hi) => `<tr>
    <td><span class="dot" style="background:${{HOLD_PALETTE[hi % HOLD_PALETTE.length]}};"></span><b>${{h.label_zh || h.name}}</b> <span class="small-muted">(${{h.source !== "auto_segmented" ? "登记" : "自动分段"}})</span></td>
    <td>${{h.support_foot === "left" ? "左足" : "右足"}}${{h.exposures ? '<br><small>'+sourceRange(h.exposures)+'</small>' : ''}}</td>
    <td>${{h.duration_s}}s / <b>${{h.revolutions}}</b> 圈</td>
    <td><b>${{h.mean_rps}}</b> (峰 ${{h.peak_rps}})</td>
    <td>${{h.centering_p50_cm}} / ${{h.centering_p90_cm}} cm <span class="small-muted">(环径 ${{h.loop_radius_p50_cm}} cm)</span></td>
    <td>${{h.los_decomposition_cm ? `横 ${{h.los_decomposition_cm.transverse_std_cm}} / 景深 ${{h.los_decomposition_cm.los_std_cm}} cm` : `PCA ${{h.pca_std_cm.join("/")}} cm`}} ${{badge(h.centering_tier)}}</td>
    <td>${{h.posture_display_zh || ("躯干倾角 " + h.posture_metrics.trunk_tilt_from_vertical_p50_deg + "°")}}</td>
  </tr>`).join("");
  document.getElementById("spin-detail").innerHTML = `
    <div class="cards">
      ${{metricCard("sp_rev", "物理总圈数（入转至出转）", m.total_revolutions, `总时长 ${{s.duration_s}} s · 稳态姿态累计 ${{m.total_revolutions.holds_sum_revolutions ?? "—"}} 圈 · 核心(≥1.2 rps) ${{m.total_revolutions.sustained_gt1p2rps_revolutions ?? "—"}} 圈`)}}
      ${{metricCard("sp_rps", "平均转速", m.mean_rps, `峰值 ${{m.mean_rps.peak_rps}} rev/s · 姿间顺时提速比 ${{m.mean_rps.acceleration_ratio}}×${{m.mean_rps.last_to_first_rps_ratio !== undefined ? " (末/初 " + m.mean_rps.last_to_first_rps_ratio + "×)" : ""}}`)}}
      ${{metricCard("sp_ctr", "稳态 Centering 中位半径", m.steady_centering_p50, `按速度门控稳态核前掌旋转弧（B_rocker）计算`)}}
    </div>
    <div class="two-col" style="margin-top:12px;">
      <div><div class="small-muted" style="margin-bottom:6px;">旋转瞬时转速曲线 (rev/s)</div><canvas id="spin-rps-cv" width="560" height="200"></canvas></div>
      <div><div class="small-muted" style="margin-bottom:6px;">前掌旋转弧（B_rocker）相对各姿态稳态轴心定心轨迹（15 / 30 / 50 cm 环）</div><canvas id="spin-xy-cv" width="560" height="200"></canvas></div>
    </div>
    <div style="overflow-x:auto;margin-top:12px;">
      <table><thead><tr><th>姿态段</th><th>支撑脚</th><th>时长 / 圈数</th><th>均/峰 RPS</th><th>稳态半径 P50/P90</th><th>横向 vs 景深轴</th><th>3D 姿态角 (T2)</th></tr></thead>
      <tbody>${{holdsRows || "<tr><td colspan='7'>无独立稳态段</td></tr>"}}</tbody></table>
    </div>`;
  drawSpinCharts(s);
}}

function drawSpinCharts(s) {{
  const p = s.profile;
  const c1 = document.getElementById("spin-rps-cv"), ctx = c1.getContext("2d");
  const W = c1.width, H = c1.height, pl = 36, pr = 12, pt = 12, pb = 20;
  const tMax = Math.max(1, ...p.t_rel_s), rMax = Math.max(3.5, ...p.rps) * 1.1;
  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = "#a78bfa"; ctx.lineWidth = 2; ctx.beginPath();
  p.t_rel_s.forEach((t, i) => {{
    const x = pl + (t / tMax) * (W - pl - pr), y = H - pb - (p.rps[i] / rMax) * (H - pt - pb);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }});
  ctx.stroke();
  ctx.fillStyle = "#94a3b8"; ctx.font = "11px sans-serif"; ctx.fillText(rMax.toFixed(1) + " rps", 4, pt + 8);

  const c2 = document.getElementById("spin-xy-cv"), ctx2 = c2.getContext("2d");
  ctx2.clearRect(0, 0, W, H);
  const pts = p.blade_xy_rel_cm;
  const hIdx = p.hold_index || pts.map(() => 0);
  const cFlg = p.is_steady_core || pts.map(() => 1);
  const sFoot = p.support_foot_idx || pts.map(() => 0);
  const corePts = pts.filter((_, i) => cFlg[i] === 1);
  const refPts = corePts.length >= 5 ? corePts : pts;
  const maxR = Math.min(75, Math.max(35, ...refPts.map(q => Math.max(Math.abs(q[0]), Math.abs(q[1])))) * 1.35);
  const sc = (H - 24) / (2 * maxR);
  const ox = W / 2, oy = H / 2;
  ctx2.strokeStyle = "#1e293b";
  [15, 30, 50].forEach(r => {{ if (r < maxR) {{ ctx2.beginPath(); ctx2.arc(ox, oy, r * sc, 0, Math.PI * 2); ctx2.stroke(); }} }});
  for (let i = 1; i < pts.length; i++) {{
    if (sFoot[i] !== sFoot[i - 1] || (hIdx[i] !== hIdx[i - 1] && hIdx[i] >= 0 && hIdx[i - 1] >= 0)) continue;
    const x0 = ox + pts[i - 1][0] * sc, y0 = oy - pts[i - 1][1] * sc;
    const x1 = ox + pts[i][0] * sc, y1 = oy - pts[i][1] * sc;
    const hi = hIdx[i];
    const isCore = cFlg[i] === 1 && hi >= 0;
    ctx2.save();
    if (!isCore) {{ ctx2.setLineDash([3, 3]); ctx2.strokeStyle = "rgba(148,163,184,0.35)"; ctx2.lineWidth = 1.2; }}
    else {{ ctx2.strokeStyle = HOLD_PALETTE[hi % HOLD_PALETTE.length]; ctx2.lineWidth = 2.0; }}
    ctx2.beginPath(); ctx2.moveTo(x0, y0); ctx2.lineTo(x1, y1); ctx2.stroke();
    ctx2.restore();
  }}
}}

// ---- Section 5: Skating Quality, Footwork & 3D Space ----
const sq = R.skating_quality;
const fs = sq.foot_support;
const ed = sq.edgework;
const ef = sq.efficiency;
const fw = sq.footwork_and_turns;
const sp3 = R.spatial_and_3d_expression;
const fs4 = fs.four_state_active_pct || Object.assign({{unverified_near_ice_two_foot: 0}}, fs.tri_state_active_pct);
const fe = ed.four_edges_pct;
const ob = fs.one_foot_scenario_pct || [fs.value, fs.value];

const cr = ef.crossover_ratio_t3 || {{}};
const fg = ef.free_glide_decel_t3 || null;
const ca = ed.carving_alignment_t3 || null;
const sr = ed.skate_geometric_roll || null;
const srHtml = sr
  ? `<div style="margin-top:10px;">${{metricCard("q_sr", "模型鞋刀横滚占比 (≥ 20°)", sr, `0% 曲率融合 · 鞋刀 P95 ${{sr.boot_lean_p95_deg}}° · 3D 体倾≥20° 占 ${{sr.body_deep_edge_gt20_pct}}% · 上身额外内倾 ${{sr.body_minus_boot_lean_p50_deg}}°`)}}</div>`
  : "";
const feTurn = fe.in_turn_transition || 0;
const kb = ef.knee_bend_p10_p90_deg || [0, 0];
const crNote = cr.forward_strokes_count !== undefined
  ? `正压步 ${{cr.forward_strokes_count}} / 倒压步 ${{cr.backward_strokes_count}} 次 · 同向连续串 ${{cr.multi_stroke_runs_count ?? "—"}} 组 · 核心交叉 ${{cr.core_crossing_pct ?? "—"}}% · 均速 ${{cr.mean_crossover_kmh ?? "—"}} km/h`
  : `检出 ${{cr.crossover_strokes_count ?? "—"}} 次 · 连续串 ${{cr.multi_stroke_runs_count ?? "—"}} 组 · 均速 ${{cr.mean_crossover_kmh ?? "—"}} km/h`;
const fgHtml = fg
  ? metricCard("q_fg", "单足无推自由滑行减速", fg, fg.segments_count ? `干净同足长滑 ${{fg.segments_count}} 段（共 ${{fg.total_sample_duration_s}} s）` : "干净长滑段不足 3 段")
  : "";
const caHtml = ca
  ? `<div style="margin-top:10px;">${{metricCard("q_ca", "冰刀—质心方向对齐角（非转体）", ca, `非转体 <15° 占比 ${{ca.clean_carve_lt15deg_pct ?? ed.clean_carve_lt15deg_pct}}% · 含弯道质心视差，不等同真侧滑`)}}</div>`
  : "";

document.getElementById("quality-grid").innerHTML = `
  <div class="panel">
    ${{metricCard("q_fs", "明确单足滑行占比（平刃四态口径）", fs, `单足分类情景 [${{ob[0]}}%, ${{ob[1]}}%] · 左/右 ${{fs.left_share_of_clear_one_foot_pct}}%/${{(100-fs.left_share_of_clear_one_foot_pct).toFixed(1)}}% · 最长单足 ${{fs.longest_one_foot_glide ? fs.longest_one_foot_glide.distance_m + "m (" + fs.longest_one_foot_glide.duration_s + "s, " + fs.longest_one_foot_glide.foot + ")" : "—"}}`)}}
    <div class="bar-stack">
      <div class="bar-seg" style="width:${{fs4.clear_one_foot_left}}%;background:#38bdf8;">左 ${{fs4.clear_one_foot_left}}%</div>
      <div class="bar-seg" style="width:${{fs4.clear_one_foot_right}}%;background:#fb7185;">右 ${{fs4.clear_one_foot_right}}%</div>
      <div class="bar-seg" style="width:${{fs4.transition_low_free_foot}}%;background:#94a3b8;">过渡 ${{fs4.transition_low_free_foot}}%</div>
      <div class="bar-seg" style="width:${{fs4.unverified_near_ice_two_foot}}%;background:#fbbf24;">压步/双刀近冰 ${{fs4.unverified_near_ice_two_foot}}%</div>
      <div class="bar-seg" style="width:${{fs4.sustained_two_foot}}%;background:#34d399;">双足 ${{fs4.sustained_two_foot}}%</div>
    </div>
    <div style="margin-top:12px;">
      ${{metricCard("q_ef", "滑行效率（单次冰刀验证推冰距离）", ef, `推冰 ${{ef.pushes_count}} 次 (${{ef.pushes_per_100m}}/百米${{ef.crossover_pushes_count !== undefined ? ` · 压步内 ${{ef.crossover_pushes_count}} 次` : ""}}) · 滑行压膝 ${{kb[0]}}°–${{kb[1]}}°（幅 ${{ef.knee_action_range_deg}}°）`)}}
    </div>
    <div class="two-col" style="margin-top:10px;gap:10px;">
      ${{metricCard("q_cr", "几何压步时间占比", cr, crNote)}}
      ${{fgHtml}}
    </div>
  </div>
  <div class="panel">
    ${{metricCard("q_ed", "轨迹向心等效深刃占比 (≥ 20°)", ed, `纯动力学 arctan(v²κ/g) · P95 ${{ed.lean_p95_deg}}° · ≥25° 占 ${{ed.deep_edge_gt25_pct}}% · 前/后滑 ${{ed.forward_vs_backward_pct.forward}}%/${{ed.forward_vs_backward_pct.backward}}%`)}}
    ${{srHtml}}
    <div class="bar-stack">
      <div class="bar-seg" style="width:${{fe.FO}}%;background:#38bdf8;">FO ${{fe.FO}}%</div>
      <div class="bar-seg" style="width:${{fe.FI}}%;background:#818cf8;">FI ${{fe.FI}}%</div>
      <div class="bar-seg" style="width:${{fe.BO}}%;background:#34d399;">BO ${{fe.BO}}%</div>
      <div class="bar-seg" style="width:${{fe.BI}}%;background:#fbbf24;">BI ${{fe.BI}}%</div>
      <div class="bar-seg" style="width:${{fe.neutral_or_flat}}%;background:#475569;color:#e2e8f0;">平 ${{fe.neutral_or_flat}}%</div>
      ${{feTurn > 0 ? `<div class="bar-seg" style="width:${{feTurn}}%;background:#6366f1;color:#f8fafc;">转 ${{feTurn}}%</div>` : ""}}
    </div>
    ${{caHtml}}
    <div style="margin-top:12px;">
      ${{metricCard("q_fw", "步法与编排动作", fw, `八类步法 ${{fw.rows.filter(r=>r.technical).length}} 次 · 换足 ${{fw.rows.filter(r=>r.transfer).length}} 次 · 小跳与编排跳 ${{fw.rows.filter(r=>r.hop).length}} 次`)}}
    </div>
  </div>
  <div class="panel">
    ${{metricCard("q_v3", "3D 垂直空间跨度", sp3.vertical_levels, `分布（已扣鞋刃抬高 ${{(sp3.vertical_levels.skate_elevation_m * 100 || 0).toFixed(1)}}cm）：腾空 ${{sp3.vertical_levels.levels_pct.airborne}}% · 直立 ${{sp3.vertical_levels.levels_pct.upright_high}}% · 屈膝 ${{sp3.vertical_levels.levels_pct.athletic_knee_bend}}% · 低姿(深刃/弓步/蹲转) ${{sp3.vertical_levels.levels_pct.low_sit_or_lunge}}% · 贴冰 ${{sp3.vertical_levels.levels_pct.ice_level_kneel_or_slide}}%`)}}
    ${{sp3.facing_judges_pct ? `<div style="margin-top:10px;">${{metricCard("q_fj", "胸廓朝向裁判席占比（非旋转段）", sp3.facing_judges_pct, `滑行段面向 ${{sp3.facing_judges_pct.gliding_facing_pct ?? "—"}}% · 原地造型面向 ${{sp3.facing_judges_pct.stationary_poses_facing_pct ?? "—"}}% · 背向 ${{sp3.facing_judges_pct.facing_away_pct ?? "—"}}%`)}}</div>` : ""}}
  </div>
  <div class="panel">
    ${{metricCard("q_kin", "肢体展幅半径 (Kinesphere)", sp3.kinesphere, `P10–P90: ${{sp3.kinesphere.p10_m}}–${{sp3.kinesphere.p90_m}} m · 张合对比 ${{sp3.kinesphere.expansion_contrast_p90_p10}}×`)}}
    ${{sp3.upper_body_wrist_path_t3 ? `<div style="margin-top:10px;">${{metricCard("q_wp", "上肢胸廓局部独立手腕路径", sp3.upper_body_wrist_path_t3, `滑行段 ${{sp3.upper_body_wrist_path_t3.glide_m}} m · 旋转段 ${{sp3.upper_body_wrist_path_t3.spin_m}} m（已剥离全身平移与自转）`)}}</div>` : ""}}
  </div>`;

// ---- Section 5b: Footwork ----
let fwFilter = "all", fwLang = 0, fwName = "";
function renderFootworkPanel() {{
  const t = (zh, en) => fwLang ? en : zh;
  const word = pair => pair[fwLang];
  const list = values => values.map(word).join(" · ");
  const labels = {{
    all:t("全部动作","All actions"), technical:t("八类步法","Technical steps and turns"),
    sequence:t("登记接续步","Step sequence"), difficult:t("难度候选","Difficulty candidates"),
    transfer:t("换足","Changes of foot"), hop:t("小跳与编排跳","Hops and leaps"),
    limited:t("证据有限","Limited evidence")
  }};
  const foot = v => ({{"L":t("左","Left"),"R":t("右","Right"),"both":t("双足","Both"),
                      "L→R":t("左→右","Left → right"),"R→L":t("右→左","Right → left")}})[v] || "";
  const direction = v => v === "CW" ? t("顺时针","Clockwise") : v === "CCW" ? t("逆时针","Counterclockwise") : "";
  const accepts = (row, k) => k === "all" || row[k];
  const rows = fw.rows.filter(r => accepts(r, fwFilter) && (!fwName || fwName === r.name[1]));
  const names = new Map(fw.rows.map(r => [r.name[1],word(r.name)]));
  const controls = Object.entries(labels).map(([k,title]) =>
    `<button class="elem-pill ${{k === fwFilter ? "active" : ""}}" onclick="fwFilter='${{k}}';fwName='';renderFootworkPanel()">${{title}} (${{fw.rows.filter(r=>accepts(r,k)).length}})</button>`).join("");
  const selector = `<select aria-label="${{t("按动作名筛选","Filter by name")}}" onchange="fwName=this.value;renderFootworkPanel()">
    <option value="">${{t("所有名称","All names")}}</option>${{[...names].map(([k,title]) =>
      `<option value="${{k}}" ${{k===fwName?"selected":""}}>${{title}}</option>`).join("")}}</select>`;
  const sequence = fw.sequences.map(s =>
    `<details><summary>${{t("接续步难度候选","Step sequence candidates")}} ${{s.count}} · ${{t("限次后","After cap")}} ${{s.capped}} · ${{t("双向完成","Both directions")}} ${{s.both.length}} · ${{t("左右足组合配对","Paired combinations")}} ${{s.pairs}}</summary>
    <p>${{list(s.both)}}</p><b>${{t("单足难度转体组合","One-foot combinations")}}</b>
    ${{s.attempts.map(a=>`<div>${{foot(a.foot)}} · ${{list(a.names)}} · ${{list(a.issues) || t("衔接相符","Matching links")}}</div>`).join("")}}</details>`).join("");
  const headings = [t("原片 PTS","Source PTS"),t("动作","Movement"),t("脚别与转向","Foot and rotation"),
                    t("执行证据","Execution evidence"),t("单目局限与说明","Monocular limitations and notes")];
  const body = rows.map(r => {{
    const interval = r.start == null ? (r.pts ?? "") : "[" + r.start + ", " + r.end + ")";
    const detail = r.hip == null ? "" : `<details><summary>${{t("肩髋、支撑与入出弧","Shoulders, hips, support and arcs")}}</summary>
      ${{t("肩","Shoulders")}} ${{r.shoulder}}° · ${{t("髋","Hips")}} ${{r.hip}}° · ${{r.support ? word(r.support) : ""}} · ${{r.edges.map(([edge,n,m])=>edge+" ("+n+") "+(m ? word(m) : "")).join(" → ")}}</details>`;
    return `<tr><td>${{interval}}</td><td><b>${{word(r.name)}}</b></td><td>${{foot(r.foot)}} ${{direction(r.direction)}}</td>
            <td>${{word(r.grade)}}</td><td style="white-space:normal">${{list(r.reasons)}}${{detail}}</td></tr>`;
  }}).join("");
  document.getElementById("footwork-panel").innerHTML = `
    <div style="display:flex;align-items:center;gap:12px"><b>${{t("步法与编排动作","Footwork and choreography")}} (${{rows.length}})</b>
    <button class="elem-pill" onclick="fwLang=1-fwLang;renderFootworkPanel()">${{t("切换语言","Switch language")}}</button></div>
    <p class="small-muted">${{t("单机位无法直接看到冰痕。动作名综合支撑、前后弧与身体转向判断。难度候选另按用刃与衔接核算。区间含起点，不含终点。",
       "A single camera cannot directly show the ice trace. Names use support, entry and exit arcs, and body rotation. Difficulty is assessed separately. Intervals exclude the end PTS.")}}</p>
    ${{sequence}}<div style="margin:10px 0">${{controls}} ${{selector}}</div>
    <div style="overflow:auto;max-height:440px"><table><thead><tr>${{headings.map(x=>"<th>"+x+"</th>").join("")}}</tr></thead>
    <tbody>${{body}}</tbody></table></div>`;
}}

drawRink();
drawTimeline();
renderJumps();
renderSpins();
renderFootworkPanel();
</script>
</body>
</html>
"""
