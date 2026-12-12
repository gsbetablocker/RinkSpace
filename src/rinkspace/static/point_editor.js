"use strict";

(() => {
  const $ = id => document.getElementById(id);
  const ui = {
    workspace: $("workspace"),
    toggleLeftBtn: $("toggleLeftBtn"),
    toggleRightBtn: $("toggleRightBtn"),
    pageTitle: $("pageTitle"),
    frameHeadline: $("frameHeadline"),
    prevFrameBtn: $("prevFrameBtn"),
    nextFrameBtn: $("nextFrameBtn"),
    zoomFitBtn: $("zoomFitBtn"),
    zoomReadout: $("zoomReadout"),
    blinkRawBtn: $("blinkRawBtn"),
    undoBtn: $("undoBtn"),
    redoBtn: $("redoBtn"),
    saveBtn: $("saveBtn"),
    reviewDoneBtn: $("reviewDoneBtn"),
    datasetStats: $("datasetStats"),
    rigStats: $("rigStats"),
    rigFilter: $("rigFilter"),
    statusFilter: $("statusFilter"),
    unitFilter: $("unitFilter"),
    frameList: $("frameList"),
    statusText: $("statusText"),
    cursorReadout: $("cursorReadout"),
    canvasWrap: $("canvasWrap"),
    mainCanvas: $("mainCanvas"),
    loadingBanner: $("loadingBanner"),
    loupeZoomSelect: $("loupeZoomSelect"),
    loupeShowOverlay: $("loupeShowOverlay"),
    loupeCanvas: $("loupeCanvas"),
    loupeMeta: $("loupeMeta"),
    framePointCounter: $("framePointCounter"),
    selectionInfo: $("selectionInfo"),
    reassignSelectedBtn: $("reassignSelectedBtn"),
    deleteSelectedBtn: $("deleteSelectedBtn"),
    selectMaskPointsBtn: $("selectMaskPointsBtn"),
    undoSavedBtn: $("undoSavedBtn"),
    markerStyleSelect: $("markerStyleSelect"),
    showRefGrid: $("showRefGrid"),
    refOpacity: $("refOpacity"),
    showSamMask: $("showSamMask"),
    maskOpacity: $("maskOpacity"),
    focusTargetOnly: $("focusTargetOnly"),
    showPointLines: $("showPointLines"),
    showLabels: $("showLabels"),
    warnMaskPoints: $("warnMaskPoints"),
    pixelatedToggle: $("pixelatedToggle"),
    targetCountLabel: $("targetCountLabel"),
    activeTargetBanner: $("activeTargetBanner"),
    onlyVisibleTargets: $("onlyVisibleTargets"),
    targetLayerFilter: $("targetLayerFilter"),
    targetSearchInput: $("targetSearchInput"),
    targetList: $("targetList"),
  };

  const ctx = ui.mainCanvas.getContext("2d");
  const loupeCtx = ui.loupeCanvas.getContext("2d");
  const rgbCanvas = document.createElement("canvas");
  rgbCanvas.width = 1920;
  rgbCanvas.height = 1080;
  const rgbCtx = rgbCanvas.getContext("2d", { willReadFrequently: true });

  const state = {
    bootstrap: null,
    targetById: new Map(),
    targetColors: new Map(),
    framesMeta: [],
    filteredFrameIds: [],
    loadedFrames: new Map(),   // frameId -> server doc
    drafts: new Map(),         // frameId -> { baseRevision, points, undo: [], redo: [] }
    currentFrameId: null,
    sourceImg: null,
    maskImg: null,
    rgbReady: false,
    imageReady: false,
    busy: false,

    mode: "select",            // "select" | "add" | "delete" | "pick"
    selectedIds: new Set(),
    selectedTargetId: "",
    visibleLayers: new Set(["ice", "board", "advertisement"]),
    blinkRaw: false,
    spaceHeld: false,

    view: { scale: 0.65, panX: 20, panY: 20, width: 1920, height: 1080 },
    cursorUV: [960, 540],
    cursorInCanvas: false,
    interaction: null,         // pan | dragPoints | boxSelect | boxDelete
    storageKey: "",
  };

  const clone = v => JSON.parse(JSON.stringify(v));

  function setStatus(msg, kind = "") {
    ui.statusText.textContent = msg;
    ui.statusText.className = kind;
  }

  async function api(url, body) {
    const opts = { cache: "no-store", headers: { Accept: "application/json" } };
    if (body !== undefined) {
      opts.method = "POST";
      opts.headers["Content-Type"] = "application/json";
      opts.headers["X-Editor-Token"] = state.bootstrap.csrf_token;
      opts.body = JSON.stringify(body);
    }
    const resp = await fetch(url, opts);
    let data = null;
    try { data = await resp.json(); } catch (_) { /* ignore */ }
    if (!resp.ok) {
      const err = new Error(data?.error || `请求失败 (HTTP ${resp.status})`);
      err.status = resp.status;
      throw err;
    }
    return data;
  }

  // Deterministic perceptual color per target so neighboring rings / edges / letters stand apart
  function computeTargetColor(t) {
    if (/^#[0-9a-f]{6}$/i.test(t.display_color || "")) return t.display_color;
    const id = t.id;
    if (t.layer === "board") {
      return id.includes("top") ? "#38bdf8" : "#facc15";
    }
    if (t.layer === "ice") {
      if (id.includes(":outer") && !id.includes("A") && !id.includes("trapezoid")) return "#fb7185";
      if (id.includes(":middle")) return "#60a5fa";
      if (id.includes(":inner")) return "#34d399";
      if (id.includes(":center")) return "#fde047";
      if (t.unit === "C0") return "#22d3ee";
      if (t.unit === "C") return "#f87171";
      if (t.unit === "B1" || t.unit === "B2") return "#818cf8";
      if (t.unit.startsWith("goal_crease")) return "#2dd4bf";
      if (t.unit.startsWith("goal_trapezoid")) return "#fb923c";
      if (t.unit.startsWith("goal_line")) return "#f43f5e";
      if (t.unit.startsWith("A")) return "#fda4af";
      if (t.unit.startsWith("lane")) {
        if (id.includes("transverse")) return "#e879f9";
        if (id.includes(":1") || id.includes("edge1")) return "#f59e0b";
        if (id.includes(":0") || id.includes("edge0")) return "#a3e635";
        return "#c084fc";
      }
      return "#67e8f9";
    }
    // Advertisement: distinct hue by hash of full path id
    let h = 2166136261;
    for (let i = 0; i < id.length; i++) {
      h ^= id.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    const hue = Math.abs(h) % 360;
    return `hsl(${hue}, 88%, 65%)`;
  }

  function currentDoc() {
    return state.loadedFrames.get(state.currentFrameId) || null;
  }

  function currentPoints() {
    const fid = state.currentFrameId;
    if (!fid) return [];
    const draft = state.drafts.get(fid);
    if (draft) return draft.points;
    return currentDoc()?.points || [];
  }

  function isDirty(fid = state.currentFrameId) {
    const d = state.drafts.get(fid);
    return Boolean(d && d.undo.length > 0);
  }

  function ensureDraft(fid = state.currentFrameId) {
    let d = state.drafts.get(fid);
    if (!d) {
      const doc = state.loadedFrames.get(fid);
      d = { baseRevision: doc.revision, points: clone(doc.points), undo: [], redo: [] };
      state.drafts.set(fid, d);
    }
    return d;
  }

  function commitMutation(nextPoints, description, prevSnapshot = null) {
    const doc = currentDoc();
    if (!doc) return;
    const d = ensureDraft(doc.frame_id);
    const before = prevSnapshot || clone(d.points);
    d.undo.push(before);
    if (d.undo.length > 80) d.undo.shift();
    d.points = nextPoints;
    d.redo = [];
    persistLocalDrafts();
    updateToolbarAndInspector();
    renderFrameList();
    renderTargetList();
    requestDraw();
    setStatus(`${description}（未保存，Ctrl+S 保存 / Ctrl+Z 撤销）`, "warn");
  }

  function undoOrRedo(isRedo = false) {
    const d = state.drafts.get(state.currentFrameId);
    if (!d) return;
    const src = isRedo ? d.redo : d.undo;
    const dst = isRedo ? d.undo : d.redo;
    if (!src.length) return;
    dst.push(clone(d.points));
    d.points = src.pop();
    if (!d.undo.length && !d.redo.length) {
      state.drafts.delete(state.currentFrameId);
    }
    // Clean any selected IDs that no longer exist
    const valid = new Set(currentPoints().map(p => p.id));
    for (const id of [...state.selectedIds]) {
      if (!valid.has(id)) state.selectedIds.delete(id);
    }
    persistLocalDrafts();
    updateToolbarAndInspector();
    renderFrameList();
    renderTargetList();
    requestDraw();
    setStatus(isRedo ? "已重做一步" : "已撤销一步");
  }

  function persistLocalDrafts() {
    if (!state.storageKey) return;
    try {
      const payload = [];
      for (const [fid, d] of state.drafts.entries()) {
        if (d.undo.length > 0) {
          payload.push({ fid, baseRevision: d.baseRevision, points: d.points });
        }
      }
      localStorage.setItem(state.storageKey, JSON.stringify({ v: 1, items: payload }));
    } catch (_) { /* ignore storage quota */ }
  }

  function restoreLocalDrafts() {
    if (!state.storageKey) return;
    try {
      const raw = localStorage.getItem(state.storageKey);
      if (!raw) return;
      const parsed = JSON.parse(raw);
      if (parsed?.v !== 1 || !Array.isArray(parsed.items)) return;
      const metaById = new Map(state.framesMeta.map(m => [m.frame_id, m]));
      for (const item of parsed.items) {
        const meta = metaById.get(item.fid);
        if (meta && meta.revision === item.baseRevision && Array.isArray(item.points)) {
          state.drafts.set(item.fid, {
            baseRevision: item.baseRevision,
            points: item.points,
            undo: [clone(item.points)],
            redo: [],
          });
        }
      }
    } catch (_) { /* ignore */ }
  }

  // Coordinate conversions: exact OpenCV pixel center convention ((0,0) = center of top-left pixel)
  function screenFromUV(u, v) {
    return [state.view.panX + u * state.view.scale, state.view.panY + v * state.view.scale];
  }

  function uvFromScreen(sx, sy) {
    return [(sx - state.view.panX) / state.view.scale, (sy - state.view.panY) / state.view.scale];
  }

  function fitToViewport() {
    const rect = ui.canvasWrap.getBoundingClientRect();
    if (rect.width < 20 || rect.height < 20) return;
    const pad = 18;
    const sx = (rect.width - pad * 2) / state.view.width;
    const sy = (rect.height - pad * 2) / state.view.height;
    const scale = Math.max(0.2, Math.min(sx, sy));
    state.view.scale = scale;
    state.view.panX = (rect.width - state.view.width * scale) * 0.5 + 0.5 * scale;
    state.view.panY = (rect.height - state.view.height * scale) * 0.5 + 0.5 * scale;
    ui.zoomReadout.textContent = `${Math.round(scale * 100)}%`;
    requestDraw();
  }

  function zoomAtScreenPoint(newScale, sx, sy) {
    const clamped = Math.max(0.3, Math.min(32.0, newScale));
    const [u, v] = uvFromScreen(sx, sy);
    state.view.scale = clamped;
    state.view.panX = sx - u * clamped;
    state.view.panY = sy - v * clamped;
    ui.zoomReadout.textContent = `${Math.round(clamped * 100)}%`;
    requestDraw();
  }

  function isPointVisible(pt) {
    const t = state.targetById.get(pt.target_id);
    const layer = t?.layer || "ice";
    return state.visibleLayers.has(layer);
  }

  function findNearestPoint(sx, sy, maxDistPx = 10) {
    let best = null;
    let bestD2 = maxDistPx * maxDistPx;
    const focusOnly = ui.focusTargetOnly.checked && state.selectedTargetId;
    for (const pt of currentPoints()) {
      if (!isPointVisible(pt)) continue;
      // Prefer focused target if focus mode is active, but still allow clicking others if very close
      const [px, py] = screenFromUV(pt.uv[0], pt.uv[1]);
      const d2 = (px - sx) ** 2 + (py - sy) ** 2;
      const penalty = (focusOnly && pt.target_id !== state.selectedTargetId) ? 2.5 : 1.0;
      if (d2 * penalty <= bestD2) {
        bestD2 = d2 * penalty;
        best = pt;
      }
    }
    return best;
  }

  function findNearestReferenceCurve(sx, sy, maxDistPx = 9) {
    const doc = currentDoc();
    if (!doc || !ui.showRefGrid.checked) return null;
    let bestPid = null;
    let bestD2 = maxDistPx * maxDistPx;
    for (const pl of doc.reference_polylines || []) {
      if (!state.visibleLayers.has(pl.layer)) continue;
      for (const seg of pl.segs) {
        for (let i = 0; i < seg.length - 1; i++) {
          const [x0, y0] = screenFromUV(seg[i][0], seg[i][1]);
          const [x1, y1] = screenFromUV(seg[i + 1][0], seg[i + 1][1]);
          const dx = x1 - x0, dy = y1 - y0;
          const l2 = dx * dx + dy * dy;
          let t = l2 > 1e-9 ? ((sx - x0) * dx + (sy - y0) * dy) / l2 : 0;
          t = Math.max(0, Math.min(1, t));
          const cx = x0 + t * dx, cy = y0 + t * dy;
          const d2 = (sx - cx) ** 2 + (sy - cy) ** 2;
          if (d2 < bestD2) {
            bestD2 = d2;
            bestPid = pl.id;
          }
        }
      }
    }
    return bestPid;
  }

  let rafPending = false;
  function requestDraw() {
    if (rafPending) return;
    rafPending = true;
    requestAnimationFrame(() => {
      rafPending = false;
      drawMainCanvas();
      drawLoupe();
    });
  }

  function drawPointMarker(c2d, x, y, color, style, isSelected, inMaskWarn, alpha) {
    c2d.save();
    c2d.globalAlpha = alpha;
    if (inMaskWarn) {
      c2d.strokeStyle = "#ff5252";
      c2d.lineWidth = 1.6;
      c2d.setLineDash([3, 2]);
      c2d.strokeRect(x - 6.5, y - 6.5, 13, 13);
      c2d.setLineDash([]);
    }
    if (style === "ring") {
      c2d.beginPath();
      c2d.arc(x, y, 4.2, 0, Math.PI * 2);
      c2d.strokeStyle = "rgba(0,0,0,0.85)";
      c2d.lineWidth = 2.6;
      c2d.stroke();
      c2d.strokeStyle = color;
      c2d.lineWidth = 1.5;
      c2d.stroke();
    } else if (style === "cross") {
      const g = 2.2, arm = 6.2;
      c2d.beginPath();
      c2d.moveTo(x - arm, y); c2d.lineTo(x - g, y);
      c2d.moveTo(x + g, y); c2d.lineTo(x + arm, y);
      c2d.moveTo(x, y - arm); c2d.lineTo(x, y - g);
      c2d.moveTo(x, y + g); c2d.lineTo(x, y + arm);
      c2d.strokeStyle = "rgba(0,0,0,0.85)";
      c2d.lineWidth = 2.6;
      c2d.stroke();
      c2d.strokeStyle = color;
      c2d.lineWidth = 1.4;
      c2d.stroke();
    } else {
      c2d.beginPath();
      c2d.arc(x, y, 2.8, 0, Math.PI * 2);
      c2d.fillStyle = color;
      c2d.fill();
      c2d.lineWidth = 1.0;
      c2d.strokeStyle = "#0b0e12";
      c2d.stroke();
    }
    if (isSelected) {
      c2d.globalAlpha = 1.0;
      c2d.beginPath();
      c2d.arc(x, y, 7.2, 0, Math.PI * 2);
      c2d.strokeStyle = "#ffffff";
      c2d.lineWidth = 2.0;
      c2d.stroke();
    }
    c2d.restore();
  }

  function drawMainCanvas() {
    const rect = ui.canvasWrap.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const cw = Math.max(1, Math.round(rect.width * dpr));
    const ch = Math.max(1, Math.round(rect.height * dpr));
    if (ui.mainCanvas.width !== cw || ui.mainCanvas.height !== ch) {
      ui.mainCanvas.width = cw;
      ui.mainCanvas.height = ch;
    }

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.fillStyle = "#07090c";
    ctx.fillRect(0, 0, rect.width, rect.height);

    const doc = currentDoc();
    if (!doc || !state.imageReady || !state.sourceImg) {
      ctx.restore();
      return;
    }

    const scale = state.view.scale;
    const [imgX, imgY] = screenFromUV(-0.5, -0.5);
    const imgW = state.view.width * scale;
    const imgH = state.view.height * scale;

    const crispPixels = ui.pixelatedToggle.checked && scale >= 2.2;
    ctx.imageSmoothingEnabled = !crispPixels;
    ctx.drawImage(state.sourceImg, imgX, imgY, imgW, imgH);

    // Subtle 1px native pixel grid at >= 7x zoom
    if (crispPixels && scale >= 7.0 && !state.blinkRaw) {
      const [uMin, vMin] = uvFromScreen(0, 0);
      const [uMax, vMax] = uvFromScreen(rect.width, rect.height);
      const c0 = Math.max(0, Math.floor(uMin));
      const c1 = Math.min(state.view.width, Math.ceil(uMax));
      const r0 = Math.max(0, Math.floor(vMin));
      const r1 = Math.min(state.view.height, Math.ceil(vMax));
      ctx.beginPath();
      for (let c = c0; c <= c1; c++) {
        const x = state.view.panX + (c - 0.5) * scale;
        ctx.moveTo(x, Math.max(imgY, 0));
        ctx.lineTo(x, Math.min(imgY + imgH, rect.height));
      }
      for (let r = r0; r <= r1; r++) {
        const y = state.view.panY + (r - 0.5) * scale;
        ctx.moveTo(Math.max(imgX, 0), y);
        ctx.lineTo(Math.min(imgX + imgW, rect.width), y);
      }
      ctx.strokeStyle = "rgba(255,255,255,0.11)";
      ctx.lineWidth = 1;
      ctx.stroke();
    }

    // If holding V ("blink raw"), skip all overlays cleanly!
    if (state.blinkRaw) {
      ctx.restore();
      return;
    }

    // 1. SAM2 exact mask overlay
    if (ui.showSamMask.checked && state.maskImg) {
      ctx.save();
      ctx.globalAlpha = Number(ui.maskOpacity.value) / 100;
      ctx.imageSmoothingEnabled = !crispPixels;
      ctx.drawImage(state.maskImg, imgX, imgY, imgW, imgH);
      ctx.restore();
    }

    const focusOnly = ui.focusTargetOnly.checked && Boolean(state.selectedTargetId);

    // 2. 1118 Reference wireframe polylines
    if (ui.showRefGrid.checked) {
      const baseAlpha = Number(ui.refOpacity.value) / 100;
      ctx.save();
      for (const pl of doc.reference_polylines || []) {
        if (!state.visibleLayers.has(pl.layer)) continue;
        const isActiveTarget = pl.id === state.selectedTargetId;
        if (focusOnly && !isActiveTarget) {
          ctx.globalAlpha = baseAlpha * 0.22;
        } else {
          ctx.globalAlpha = isActiveTarget ? Math.min(1.0, baseAlpha + 0.35) : baseAlpha;
        }
        const col = isActiveTarget
          ? "#ffffff"
          : (state.targetColors.get(pl.id) || "#94a3b8");
        ctx.strokeStyle = col;
        ctx.lineWidth = isActiveTarget ? 2.0 : 1.1;
        ctx.setLineDash(isActiveTarget ? [] : [5, 4]);
        for (const seg of pl.segs) {
          if (seg.length < 2) continue;
          ctx.beginPath();
          const [sx0, sy0] = screenFromUV(seg[0][0], seg[0][1]);
          ctx.moveTo(sx0, sy0);
          for (let i = 1; i < seg.length; i++) {
            const [sxi, syi] = screenFromUV(seg[i][0], seg[i][1]);
            ctx.lineTo(sxi, syi);
          }
          ctx.stroke();
        }
      }
      ctx.setLineDash([]);
      ctx.restore();
    }

    // Group current points by target_id for optional connecting lines & labels
    const pts = currentPoints();
    const byTarget = new Map();
    for (const pt of pts) {
      if (!isPointVisible(pt)) continue;
      let arr = byTarget.get(pt.target_id);
      if (!arr) { arr = []; byTarget.set(pt.target_id, arr); }
      arr.push(pt);
    }

    // 3. Connecting lines between points on the same path (sorted by station or screen projection)
    if (ui.showPointLines.checked) {
      ctx.save();
      for (const [tid, list] of byTarget.entries()) {
        if (list.length < 2) continue;
        const isFocus = !focusOnly || tid === state.selectedTargetId;
        ctx.globalAlpha = isFocus ? 0.65 : 0.14;
        ctx.strokeStyle = state.targetColors.get(tid) || "#e2e8f0";
        ctx.lineWidth = tid === state.selectedTargetId ? 1.6 : 1.0;
        const ordered = [...list].sort((a, b) => (a.station - b.station) || (a.uv[0] - b.uv[0]));
        ctx.beginPath();
        for (let i = 0; i < ordered.length; i++) {
          const [sx, sy] = screenFromUV(ordered[i].uv[0], ordered[i].uv[1]);
          if (i === 0) ctx.moveTo(sx, sy);
          else {
            // Avoid connecting across huge occluded gaps (> 260 source px)
            const du = ordered[i].uv[0] - ordered[i - 1].uv[0];
            const dv = ordered[i].uv[1] - ordered[i - 1].uv[1];
            if (Math.hypot(du, dv) > 260) ctx.moveTo(sx, sy);
            else ctx.lineTo(sx, sy);
          }
        }
        ctx.stroke();
      }
      ctx.restore();
    }

    // 4. Points
    const style = ui.markerStyleSelect.value;
    const warnMask = ui.warnMaskPoints.checked;
    for (const pt of pts) {
      if (!isPointVisible(pt)) continue;
      const [sx, sy] = screenFromUV(pt.uv[0], pt.uv[1]);
      if (sx < -20 || sx > rect.width + 20 || sy < -20 || sy > rect.height + 20) continue;
      const isSel = state.selectedIds.has(pt.id);
      const isFocus = !focusOnly || pt.target_id === state.selectedTargetId || isSel;
      const col = state.targetColors.get(pt.target_id) || "#f8fafc";
      drawPointMarker(ctx, sx, sy, col, style, isSel, warnMask && pt.in_sam2_mask, isFocus ? 1.0 : 0.18);
    }

    // 5. Clean Unit / Active-Target Labels
    if (ui.showLabels.checked) {
      const unitBuckets = new Map();
      for (const [tid, list] of byTarget.entries()) {
        const t = state.targetById.get(tid);
        const key = (focusOnly && tid === state.selectedTargetId) ? t?.label || tid : (t?.unit || tid);
        if (focusOnly && tid !== state.selectedTargetId) continue;
        let b = unitBuckets.get(key);
        if (!b) { b = { pts: [], color: state.targetColors.get(tid) || "#fff" }; unitBuckets.set(key, b); }
        b.pts.push(...list);
      }
      ctx.save();
      ctx.font = "600 12px 'Microsoft YaHei UI', sans-serif";
      const placed = [];
      for (const [lbl, b] of unitBuckets.entries()) {
        if (!b.pts.length) continue;
        const mid = b.pts[Math.floor(b.pts.length / 2)];
        let [lx, ly] = screenFromUV(mid.uv[0], mid.uv[1]);
        lx += 7;
        ly -= 7;
        if (lx < 4 || lx > rect.width - 40 || ly < 14 || ly > rect.height - 6) continue;
        const tw = ctx.measureText(lbl).width + 6;
        for (let k = 0; k < 6 && placed.some(r => lx < r.x + r.w && lx + tw > r.x && Math.abs(ly - r.y) < 15); k++) {
          ly += 15;
        }
        placed.push({ x: lx, y: ly, w: tw });
        ctx.lineWidth = 3;
        ctx.strokeStyle = "rgba(8, 10, 14, 0.88)";
        ctx.strokeText(lbl, lx, ly);
        ctx.fillStyle = b.color;
        ctx.fillText(lbl, lx, ly);
      }
      ctx.restore();
    }

    // 6. Active rubber-band box (select or delete)
    if (state.interaction && (state.interaction.kind === "boxSelect" || state.interaction.kind === "boxDelete")) {
      const { startScreen, curScreen, kind } = state.interaction;
      const rx = Math.min(startScreen[0], curScreen[0]);
      const ry = Math.min(startScreen[1], curScreen[1]);
      const rw = Math.abs(curScreen[0] - startScreen[0]);
      const rh = Math.abs(curScreen[1] - startScreen[1]);
      ctx.fillStyle = kind === "boxDelete" ? "rgba(239, 68, 68, 0.16)" : "rgba(59, 130, 246, 0.16)";
      ctx.strokeStyle = kind === "boxDelete" ? "#f87171" : "#60a5fa";
      ctx.lineWidth = 1.5;
      ctx.fillRect(rx, ry, rw, rh);
      ctx.strokeRect(rx, ry, rw, rh);
    }

    ctx.restore();
  }

  function drawLoupe() {
    const w = ui.loupeCanvas.width;
    const h = ui.loupeCanvas.height;
    loupeCtx.fillStyle = "#080a0d";
    loupeCtx.fillRect(0, 0, w, h);
    if (!state.imageReady || !state.sourceImg) return;

    const [cu, cv] = state.cursorUV;
    const lz = Number(ui.loupeZoomSelect.value) || 10;
    const ox = w * 0.5 - (cu + 0.5) * lz;
    const oy = h * 0.5 - (cv + 0.5) * lz;

    loupeCtx.save();
    loupeCtx.imageSmoothingEnabled = false;
    loupeCtx.drawImage(state.sourceImg, ox, oy, state.view.width * lz, state.view.height * lz);

    if (ui.loupeShowOverlay.checked && !state.blinkRaw) {
      const doc = currentDoc();
      if (ui.showRefGrid.checked && doc) {
        loupeCtx.lineWidth = 1.1;
        loupeCtx.setLineDash([4, 3]);
        for (const pl of doc.reference_polylines || []) {
          if (!state.visibleLayers.has(pl.layer)) continue;
          loupeCtx.strokeStyle = state.targetColors.get(pl.id) || "#94a3b8";
          for (const seg of pl.segs) {
            if (seg.length < 2) continue;
            loupeCtx.beginPath();
            loupeCtx.moveTo(w * 0.5 + (seg[0][0] - cu) * lz, h * 0.5 + (seg[0][1] - cv) * lz);
            for (let i = 1; i < seg.length; i++) {
              loupeCtx.lineTo(w * 0.5 + (seg[i][0] - cu) * lz, h * 0.5 + (seg[i][1] - cv) * lz);
            }
            loupeCtx.stroke();
          }
        }
        loupeCtx.setLineDash([]);
      }
      for (const pt of currentPoints()) {
        if (!isPointVisible(pt)) continue;
        const lx = w * 0.5 + (pt.uv[0] - cu) * lz;
        const ly = h * 0.5 + (pt.uv[1] - cv) * lz;
        if (lx < -10 || lx > w + 10 || ly < -10 || ly > h + 10) continue;
        drawPointMarker(loupeCtx, lx, ly, state.targetColors.get(pt.target_id) || "#fff", "ring", state.selectedIds.has(pt.id), false, 0.95);
      }
    }

    // Center fine crosshair (leaves exact 3px center open!)
    const cx = w * 0.5, cy = h * 0.5;
    loupeCtx.strokeStyle = "rgba(0,0,0,0.85)";
    loupeCtx.lineWidth = 2.2;
    loupeCtx.beginPath();
    loupeCtx.moveTo(cx - 16, cy); loupeCtx.lineTo(cx - 3, cy);
    loupeCtx.moveTo(cx + 3, cy); loupeCtx.lineTo(cx + 16, cy);
    loupeCtx.moveTo(cx, cy - 16); loupeCtx.lineTo(cx, cy - 3);
    loupeCtx.moveTo(cx, cy + 3); loupeCtx.lineTo(cx, cy + 16);
    loupeCtx.stroke();
    loupeCtx.strokeStyle = "#38bdf8";
    loupeCtx.lineWidth = 1.1;
    loupeCtx.stroke();
    loupeCtx.restore();

    const ix = Math.round(cu), iy = Math.round(cv);
    let rgbStr = "—";
    if (state.rgbReady && ix >= 0 && ix < 1920 && iy >= 0 && iy < 1080) {
      const px = rgbCtx.getImageData(ix, iy, 1, 1).data;
      rgbStr = `RGB(${px[0]}, ${px[1]}, ${px[2]})`;
    }
    ui.loupeMeta.textContent = `UV (${cu.toFixed(2)}, ${cv.toFixed(2)}) · 像素[${ix},${iy}] ${rgbStr}`;
  }

  function updateToolbarAndInspector() {
    const doc = currentDoc();
    const fid = state.currentFrameId;
    const dirty = isDirty(fid);
    const d = state.drafts.get(fid);
    const pts = currentPoints();

    document.querySelectorAll(".modeBtn").forEach(btn => {
      btn.classList.toggle("active", btn.dataset.mode === state.mode);
    });
    const idxPos = state.filteredFrameIds.indexOf(fid);
    ui.prevFrameBtn.disabled = state.busy || idxPos <= 0;
    ui.nextFrameBtn.disabled = state.busy || idxPos < 0 || idxPos >= state.filteredFrameIds.length - 1;
    ui.undoBtn.disabled = state.busy || !d || d.undo.length === 0;
    ui.redoBtn.disabled = state.busy || !d || d.redo.length === 0;
    ui.saveBtn.disabled = state.busy || !dirty;
    ui.undoSavedBtn.disabled = state.busy || dirty || !doc || (doc.history_count || 0) === 0;

    if (doc) {
      const revDone = Boolean(doc.user_reviewed);
      ui.reviewDoneBtn.textContent = revDone ? "已审毕 ✓（点击取消）" : (dirty ? "保存并标为已审 ✓" : "标为已审 ✓");
      ui.reviewDoneBtn.classList.toggle("isReviewed", revDone);

      const inMaskCnt = pts.filter(p => p.in_sam2_mask).length;
      ui.framePointCounter.textContent = `${pts.length} 点${inMaskCnt ? ` · 遮罩内 ${inMaskCnt}` : ""}`;
      ui.selectMaskPointsBtn.disabled = inMaskCnt === 0;
      ui.selectMaskPointsBtn.textContent = `选中落入 SAM2 遮罩的点 (${inMaskCnt})`;

      const s = doc.source;
      const m = doc.metrics;
      ui.frameHeadline.textContent =
        `${doc.frame_id} [${s.rig_id.toUpperCase()}] · ${s.programme_zh} ${s.shot_id} · PTS ${s.pts} (${s.source_seconds}s) · fx=${Math.round(m.fx_px)}px · v=${m.v_cam_px_frame}px/f · 版本 r${doc.revision}${dirty ? " [未保存修改]" : ""}`;
    }

    // Selection details
    const selPts = pts.filter(p => state.selectedIds.has(p.id));
    ui.deleteSelectedBtn.disabled = selPts.length === 0;
    ui.reassignSelectedBtn.disabled = selPts.length === 0 || !state.selectedTargetId;

    if (selPts.length === 0) {
      ui.selectionInfo.textContent = "未选中点。\n• [选择/挪点 S]：点选、直接拖拽挪位、拉框多选；方向键 0.25px 微调\n• [Alt+左键]：点任意线或点直接吸取其标准物";
    } else if (selPts.length === 1) {
      const p = selPts[0];
      const t = state.targetById.get(p.target_id);
      const dRef = p.ref_dist_px != null ? `${p.ref_dist_px} px` : "—";
      ui.selectionInfo.textContent =
        `单点 ${p.id} · UV (${p.uv[0].toFixed(2)}, ${p.uv[1].toFixed(2)})\n` +
        `归属：${t ? t.label : p.target_id}\n` +
        `路径 ID：${p.target_id}\n` +
        `距 1118 参考线：${dRef}${p.in_sam2_mask ? " ｜ ⚠️ 位于 SAM2 人物遮罩内" : ""}`;
    } else {
      const units = [...new Set(selPts.map(p => state.targetById.get(p.target_id)?.unit || p.target_id))];
      ui.selectionInfo.textContent =
        `已多选 ${selPts.length} 个点\n` +
        `涉及单元：${units.slice(0, 6).join("、")}${units.length > 6 ? "…" : ""}\n` +
        `按 Delete 删除，或选好下方标准物后按 [R] 一键改绑。`;
    }

    // Active target banner
    const activeT = state.targetById.get(state.selectedTargetId);
    if (activeT) {
      ui.activeTargetBanner.textContent = `当前标准物：${activeT.label}\nID: ${activeT.id}`;
      ui.activeTargetBanner.style.borderColor = state.targetColors.get(activeT.id) || "#396291";
    } else {
      ui.activeTargetBanner.textContent = "尚未选择标准物（在下方列表点击，或 Alt+左键点画面上的线/点）";
      ui.activeTargetBanner.style.borderColor = "#396291";
    }

    // Update top-left dataset summary
    const revTotal = state.framesMeta.filter(f => f.user_reviewed).length;
    ui.datasetStats.textContent = `共 ${state.framesMeta.length} 帧 · 已审 ${revTotal} 帧`;
    const rc = state.bootstrap?.rig_counts || {};
    ui.rigStats.textContent = `M:${rc.main || 0} S:${rc.secondary || 0} E:${rc.end || 0}`;
  }

  function selectTarget(tid, scrollIntoList = false) {
    if (!tid || !state.targetById.has(tid)) return;
    state.selectedTargetId = tid;
    updateToolbarAndInspector();
    renderTargetList(scrollIntoList);
    requestDraw();
  }

  function renderUnitFilterOptions() {
    const cov = state.bootstrap?.unit_rig_coverage || {};
    const units = Object.keys(cov).sort((a, b) => a.localeCompare(b, "en", { numeric: true }));
    const prev = ui.unitFilter.value || "all";
    ui.unitFilter.replaceChildren();
    const allOpt = document.createElement("option");
    allOpt.value = "all";
    allOpt.textContent = `全部特征单元（共 ${units.length} 个已出现单元）`;
    ui.unitFilter.append(allOpt);
    for (const u of units) {
      const c = cov[u];
      const opt = document.createElement("option");
      opt.value = u;
      opt.textContent = `${u}  [main:${c.main} | sec:${c.secondary} | end:${c.end}]`;
      ui.unitFilter.append(opt);
    }
    if ([...ui.unitFilter.options].some(o => o.value === prev)) ui.unitFilter.value = prev;
  }

  function renderFrameList() {
    const rigF = ui.rigFilter.value;
    const stF = ui.statusFilter.value;
    const unitF = ui.unitFilter.value;

    const filtered = state.framesMeta.filter(m => {
      const dirty = isDirty(m.frame_id);
      if (rigF !== "all" && m.rig_id !== rigF) return false;
      if (stF === "unreviewed" && m.user_reviewed) return false;
      if (stF === "reviewed" && !m.user_reviewed) return false;
      if (stF === "in_mask" && !(m.points_in_sam2_mask > 0)) return false;
      if (stF === "draft" && !dirty) return false;
      if (unitF !== "all") {
        const hasObs = (m.observed_units || []).includes(unitF);
        const hasVis = (m.visible_units || []).includes(unitF);
        if (!hasObs && !hasVis) return false;
      }
      return true;
    });

    state.filteredFrameIds = filtered.map(f => f.frame_id);
    ui.frameList.replaceChildren();

    for (const m of filtered) {
      const dirty = isDirty(m.frame_id);
      const ptsCount = dirty ? state.drafts.get(m.frame_id).points.length : m.point_count;
      const card = document.createElement("div");
      card.className = `frameCard${m.frame_id === state.currentFrameId ? " active" : ""}`;
      card.dataset.fid = m.frame_id;

      const top = document.createElement("div");
      top.className = "frameCardTop";
      const leftSpan = document.createElement("span");
      const rigBadge = document.createElement("span");
      rigBadge.className = `rigPill rig-${m.rig_id}`;
      rigBadge.textContent = m.rig_id === "secondary" ? "SEC" : m.rig_id.toUpperCase();
      leftSpan.append(rigBadge, document.createTextNode(` ${m.frame_id} · ${m.programme_zh}`));

      const stSpan = document.createElement("span");
      stSpan.className = `statusTag ${dirty ? "draft" : (m.user_reviewed ? "done" : "")}`;
      stSpan.textContent = dirty ? "● 草稿" : (m.user_reviewed ? "✓ 已审" : "");
      top.append(leftSpan, stSpan);

      const bot = document.createElement("div");
      bot.className = "frameCardBottom mutedSmall";
      const metaLeft = document.createElement("span");
      metaLeft.textContent = `${m.shot_id} · ${m.source_seconds}s · fx=${Math.round(m.fx_px)}`;
      const metaRight = document.createElement("span");
      metaRight.textContent = `${ptsCount}点 `;
      if (m.points_in_sam2_mask > 0) {
        const warn = document.createElement("span");
        warn.className = "maskWarnBadge";
        warn.textContent = `遮${m.points_in_sam2_mask}`;
        metaRight.append(warn);
      }
      bot.append(metaLeft, metaRight);

      card.append(top, bot);
      card.addEventListener("click", () => loadFrame(m.frame_id));
      ui.frameList.append(card);
    }
  }

  function renderTargetList(scrollSelected = false) {
    const doc = currentDoc();
    const pts = currentPoints();
    const counts = new Map();
    for (const p of pts) counts.set(p.target_id, (counts.get(p.target_id) || 0) + 1);
    const visSet = new Set(doc?.visible_target_ids || []);

    const onlyVis = ui.onlyVisibleTargets.checked;
    const layerF = ui.targetLayerFilter.value;
    const q = ui.targetSearchInput.value.trim().toLowerCase().replace(/[\s._·-]+/g, "");

    const matched = (state.bootstrap?.targets || []).filter(t => {
      if (t.id === state.selectedTargetId) return true;
      if (layerF !== "all" && t.layer !== layerF) return false;
      if (onlyVis && !visSet.has(t.id) && !counts.has(t.id)) return false;
      if (q) {
        const hay = `${t.id} ${t.unit} ${t.label}`.toLowerCase().replace(/[\s._·-]+/g, "");
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    ui.targetCountLabel.textContent = `${matched.length} / ${state.bootstrap?.targets.length || 0} 项`;
    ui.targetList.replaceChildren();

    let selectedEl = null;
    for (const t of matched) {
      const row = document.createElement("div");
      const isSel = t.id === state.selectedTargetId;
      row.className = `targetItem${isSel ? " selected" : ""}`;
      row.title = `${t.label}\n${t.id}`;

      const dot = document.createElement("span");
      dot.className = "colorDot";
      dot.style.background = state.targetColors.get(t.id) || "#ccc";

      const lbl = document.createElement("span");
      lbl.className = "targetItemLabel";
      lbl.textContent = t.label;

      row.append(dot, lbl);
      const cnt = counts.get(t.id) || 0;
      if (cnt > 0) {
        const pill = document.createElement("span");
        pill.className = "targetCountPill";
        pill.textContent = String(cnt);
        row.append(pill);
      }
      row.addEventListener("click", () => selectTarget(t.id, false));
      ui.targetList.append(row);
      if (isSel) selectedEl = row;
    }
    if (scrollSelected && selectedEl) {
      selectedEl.scrollIntoView({ block: "nearest" });
    }
  }

  async function loadFrame(frameId) {
    if (state.busy || !frameId) return;
    state.busy = true;
    state.imageReady = false;
    state.rgbReady = false;
    ui.loadingBanner.hidden = false;
    ui.loadingBanner.textContent = `正在读取 ${frameId}…`;
    updateToolbarAndInspector();

    try {
      const doc = await api(`/api/frames/${frameId}`);
      state.loadedFrames.set(frameId, doc);
      const wasFirstLoad = state.currentFrameId === null;
      state.currentFrameId = frameId;
      state.selectedIds.clear();

      // Load source PNG & SAM2 mask PNG in parallel
      const loadImg = url => new Promise((resolve, reject) => {
        if (!url) return resolve(null);
        const im = new Image();
        im.onload = () => resolve(im);
        im.onerror = () => reject(new Error(`图片读取失败: ${url}`));
        im.src = url;
      });

      const [srcIm, mskIm] = await Promise.all([loadImg(doc.image_url), loadImg(doc.mask_url)]);
      state.sourceImg = srcIm;
      state.maskImg = mskIm;
      state.view.width = srcIm.naturalWidth || 1920;
      state.view.height = srcIm.naturalHeight || 1080;

      rgbCtx.clearRect(0, 0, 1920, 1080);
      rgbCtx.drawImage(srcIm, 0, 0, 1920, 1080);
      state.rgbReady = true;
      state.imageReady = true;
      ui.loadingBanner.hidden = true;

      if (wasFirstLoad) fitToViewport();
      history.replaceState(null, "", `#frame=${frameId}`);
      renderFrameList();
      renderTargetList();
      updateToolbarAndInspector();
      requestDraw();
      setStatus(`已载入 ${frameId}（${doc.source.programme_zh} ${doc.source.shot_id} · ${doc.source.rig_id}）`);
    } catch (err) {
      ui.loadingBanner.textContent = err.message;
      setStatus(err.message, "error");
    } finally {
      state.busy = false;
      updateToolbarAndInspector();
    }
  }

  async function saveCurrentFrame(toggleReviewed = false) {
    const doc = currentDoc();
    if (!doc || state.busy) return;
    const fid = doc.frame_id;
    const dirty = isDirty(fid);
    if (!dirty && !toggleReviewed) return;

    state.busy = true;
    updateToolbarAndInspector();
    setStatus(`正在保存 ${fid}…`);

    try {
      const pts = currentPoints();
      const nextReviewed = toggleReviewed ? !doc.user_reviewed : Boolean(doc.user_reviewed);
      const savedDoc = await api(`/api/frames/${fid}/save`, {
        base_revision: doc.revision,
        points: pts,
        user_reviewed: nextReviewed,
      });
      state.loadedFrames.set(fid, savedDoc);
      state.drafts.delete(fid);
      persistLocalDrafts();

      // Sync framesMeta entry & unit coverage
      const refreshed = await api("/api/bootstrap");
      state.bootstrap.unit_rig_coverage = refreshed.unit_rig_coverage;
      state.bootstrap.rig_counts = refreshed.rig_counts;
      state.framesMeta = refreshed.frames;

      renderUnitFilterOptions();
      renderFrameList();
      renderTargetList();
      updateToolbarAndInspector();
      requestDraw();
      setStatus(
        `${fid} 已保存（版本 r${savedDoc.revision}${savedDoc.user_reviewed ? " · 已标为人工审毕 ✓" : ""}）`,
        "success"
      );
    } catch (err) {
      setStatus(`保存失败：${err.message}`, "error");
    } finally {
      state.busy = false;
      updateToolbarAndInspector();
    }
  }

  async function undoLastSaved() {
    const doc = currentDoc();
    if (!doc || state.busy || isDirty(doc.frame_id)) return;
    state.busy = true;
    updateToolbarAndInspector();
    try {
      const restored = await api(`/api/frames/${doc.frame_id}/undo_saved`, {
        base_revision: doc.revision,
      });
      state.loadedFrames.set(doc.frame_id, restored);
      state.selectedIds.clear();
      const refreshed = await api("/api/bootstrap");
      state.bootstrap.unit_rig_coverage = refreshed.unit_rig_coverage;
      state.framesMeta = refreshed.frames;
      renderUnitFilterOptions();
      renderFrameList();
      renderTargetList();
      updateToolbarAndInspector();
      requestDraw();
      setStatus(`已回退 ${doc.frame_id} 的上一次保存`, "success");
    } catch (err) {
      setStatus(`回退失败：${err.message}`, "error");
    } finally {
      state.busy = false;
      updateToolbarAndInspector();
    }
  }

  function deletePointIds(idsToDelete) {
    if (!idsToDelete.size) return;
    const pts = currentPoints();
    const next = pts.filter(p => !idsToDelete.has(p.id));
    if (next.length === pts.length) return;
    for (const id of idsToDelete) state.selectedIds.delete(id);
    commitMutation(next, `已删除 ${pts.length - next.length} 个点`);
  }

  function reassignSelectedPoints() {
    const tid = state.selectedTargetId;
    if (!tid || !state.selectedIds.size) return;
    const t = state.targetById.get(tid);
    const next = clone(currentPoints());
    let changed = 0;
    for (const p of next) {
      if (state.selectedIds.has(p.id) && p.target_id !== tid) {
        p.target_id = tid;
        p.origin = "user_reassigned";
        changed++;
      }
    }
    if (!changed) {
      setStatus("选中的点已经归属该标准物，无需修改");
      return;
    }
    commitMutation(next, `已将 ${changed} 个点改绑至 ${t ? t.label : tid}`);
  }

  // Canvas Pointer & Wheel Events
  ui.mainCanvas.addEventListener("contextmenu", e => e.preventDefault());

  ui.mainCanvas.addEventListener("wheel", e => {
    e.preventDefault();
    if (!state.imageReady) return;
    const rect = ui.mainCanvas.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    const factor = Math.exp(-e.deltaY * 0.0016);
    zoomAtScreenPoint(state.view.scale * factor, sx, sy);
  }, { passive: false });

  ui.mainCanvas.addEventListener("pointerdown", e => {
    if (!state.imageReady || state.busy) return;
    const rect = ui.mainCanvas.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    const [u, v] = uvFromScreen(sx, sy);
    state.cursorUV = [Math.max(0, Math.min(1919, u)), Math.max(0, Math.min(1079, v))];

    // Middle / Right button OR Space+Left -> Pan canvas smoothly
    if (e.button === 1 || e.button === 2 || (e.button === 0 && state.spaceHeld)) {
      state.interaction = {
        kind: "pan",
        pointerId: e.pointerId,
        startScreen: [sx, sy],
        startPan: [state.view.panX, state.view.panY],
      };
      ui.mainCanvas.setPointerCapture(e.pointerId);
      ui.mainCanvas.style.cursor = "grabbing";
      return;
    }
    if (e.button !== 0) return;

    // Alt + Left-click OR Pick mode -> Pick target from nearest point or 1118 reference curve
    if (e.altKey || state.mode === "pick") {
      const nearPt = findNearestPoint(sx, sy, 11);
      if (nearPt) {
        state.selectedIds = new Set([nearPt.id]);
        selectTarget(nearPt.target_id, true);
        setStatus(`已从标点吸取标准物：${state.targetById.get(nearPt.target_id)?.label || nearPt.target_id}`);
        return;
      }
      const nearRef = findNearestReferenceCurve(sx, sy, 10);
      if (nearRef) {
        selectTarget(nearRef, true);
        setStatus(`已从参考线吸取标准物：${state.targetById.get(nearRef)?.label || nearRef}`);
        return;
      }
      setStatus("附近没有点或参考线可吸取（请开启参考网格 [G] 或靠近目标点击）", "warn");
      return;
    }

    if (state.mode === "add" && !e.shiftKey) {
      if (!state.selectedTargetId) {
        setStatus("请先在右侧选择一个模型标准物（或按住 Alt 点击画面上的参考线吸取）", "error");
        return;
      }
      const clampedU = Math.round(Math.max(0, Math.min(1919, u)) * 10000) / 10000;
      const clampedV = Math.round(Math.max(0, Math.min(1079, v)) * 10000) / 10000;
      const newId = `user_${crypto.randomUUID().slice(0, 8)}`;
      const t = state.targetById.get(state.selectedTargetId);
      state.visibleLayers.add(t.layer);
      document.querySelectorAll(".layerVisCheck").forEach(ch => {
        if (ch.value === t.layer) ch.checked = true;
      });
      const next = [...clone(currentPoints()), {
        id: newId,
        uv: [clampedU, clampedV],
        target_id: state.selectedTargetId,
        station: 0.0,
        station_fixed: false,
        origin: "user_manual",
        in_sam2_mask: false,
        ref_dist_px: null,
      }];
      state.selectedIds = new Set([newId]);
      commitMutation(next, `已新增 1 点 → ${t.label}`);
      return;
    }

    if (state.mode === "delete") {
      const hit = findNearestPoint(sx, sy, 9);
      if (hit) {
        deletePointIds(new Set([hit.id]));
        return;
      }
      state.interaction = {
        kind: "boxDelete",
        pointerId: e.pointerId,
        startScreen: [sx, sy],
        curScreen: [sx, sy],
      };
      ui.mainCanvas.setPointerCapture(e.pointerId);
      return;
    }

    // Select / Drag-Move / Box-Select mode (also Shift+Drag in Add mode!)
    const hit = findNearestPoint(sx, sy, 10);
    if (hit) {
      if (e.shiftKey) {
        if (state.selectedIds.has(hit.id)) state.selectedIds.delete(hit.id);
        else state.selectedIds.add(hit.id);
      } else if (!state.selectedIds.has(hit.id)) {
        state.selectedIds = new Set([hit.id]);
      }
      selectTarget(hit.target_id, false);
      const d = ensureDraft(state.currentFrameId);
      const beforeSnap = clone(d.points);
      const startPositions = new Map();
      for (const p of d.points) {
        if (state.selectedIds.has(p.id)) startPositions.set(p.id, [...p.uv]);
      }
      state.interaction = {
        kind: "dragPoints",
        pointerId: e.pointerId,
        startUV: [u, v],
        beforeSnap,
        startPositions,
        moved: false,
      };
      ui.mainCanvas.setPointerCapture(e.pointerId);
      updateToolbarAndInspector();
      requestDraw();
    } else {
      if (!e.shiftKey) state.selectedIds.clear();
      state.interaction = {
        kind: "boxSelect",
        pointerId: e.pointerId,
        startScreen: [sx, sy],
        curScreen: [sx, sy],
        additive: e.shiftKey,
      };
      ui.mainCanvas.setPointerCapture(e.pointerId);
      updateToolbarAndInspector();
      requestDraw();
    }
  });

  ui.mainCanvas.addEventListener("pointermove", e => {
    const rect = ui.mainCanvas.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    const [u, v] = uvFromScreen(sx, sy);
    state.cursorUV = [Math.max(0, Math.min(1919, u)), Math.max(0, Math.min(1079, v))];
    ui.cursorReadout.textContent = `UV: ${state.cursorUV[0].toFixed(2)}, ${state.cursorUV[1].toFixed(2)}`;

    const inter = state.interaction;
    if (!inter || inter.pointerId !== e.pointerId) {
      drawLoupe();
      return;
    }

    if (inter.kind === "pan") {
      state.view.panX = inter.startPan[0] + (sx - inter.startScreen[0]);
      state.view.panY = inter.startPan[1] + (sy - inter.startScreen[1]);
      requestDraw();
    } else if (inter.kind === "dragPoints") {
      const du = u - inter.startUV[0];
      const dv = v - inter.startUV[1];
      if (!inter.moved && Math.hypot(du * state.view.scale, dv * state.view.scale) < 2.5) {
        drawLoupe();
        return;
      }
      inter.moved = true;
      const d = ensureDraft(state.currentFrameId);
      for (const p of d.points) {
        const orig = inter.startPositions.get(p.id);
        if (orig) {
          p.uv = [
            Math.round(Math.max(0, Math.min(1919, orig[0] + du)) * 10000) / 10000,
            Math.round(Math.max(0, Math.min(1079, orig[1] + dv)) * 10000) / 10000,
          ];
          p.origin = "user_moved";
        }
      }
      // Lock loupe onto single dragged point for ultra-precise visual placement
      if (inter.startPositions.size === 1) {
        const movedPt = d.points.find(p => inter.startPositions.has(p.id));
        if (movedPt) state.cursorUV = [...movedPt.uv];
      }
      updateToolbarAndInspector();
      requestDraw();
    } else if (inter.kind === "boxSelect" || inter.kind === "boxDelete") {
      inter.curScreen = [sx, sy];
      requestDraw();
    }
  });

  function finishPointer(e) {
    const inter = state.interaction;
    if (!inter || inter.pointerId !== e.pointerId) return;
    state.interaction = null;
    if (ui.mainCanvas.hasPointerCapture(e.pointerId)) {
      ui.mainCanvas.releasePointerCapture(e.pointerId);
    }
    ui.mainCanvas.style.cursor = state.spaceHeld ? "grab" : "crosshair";

    if (inter.kind === "dragPoints") {
      if (inter.moved) {
        const d = state.drafts.get(state.currentFrameId);
        commitMutation(clone(d.points), `已挪动 ${inter.startPositions.size} 个点`, inter.beforeSnap);
      } else if (!isDirty(state.currentFrameId)) {
        state.drafts.delete(state.currentFrameId);
      }
    } else if (inter.kind === "boxSelect" || inter.kind === "boxDelete") {
      const [x0, y0] = inter.startScreen;
      const [x1, y1] = inter.curScreen;
      if (Math.hypot(x1 - x0, y1 - y0) >= 4) {
        const [u0, v0] = uvFromScreen(Math.min(x0, x1), Math.min(y0, y1));
        const [u1, v1] = uvFromScreen(Math.max(x0, x1), Math.max(y0, y1));
        const inside = currentPoints().filter(p =>
          isPointVisible(p) && p.uv[0] >= u0 && p.uv[0] <= u1 && p.uv[1] >= v0 && p.uv[1] <= v1
        );
        if (inter.kind === "boxDelete") {
          deletePointIds(new Set(inside.map(p => p.id)));
        } else {
          if (!inter.additive) state.selectedIds.clear();
          for (const p of inside) state.selectedIds.add(p.id);
          updateToolbarAndInspector();
          setStatus(`已框选 ${state.selectedIds.size} 个点`);
        }
      }
      requestDraw();
    }
  }

  ui.mainCanvas.addEventListener("pointerup", finishPointer);
  ui.mainCanvas.addEventListener("pointercancel", finishPointer);

  // Keyboard shortcuts
  window.addEventListener("keydown", e => {
    const typing = ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName);
    const key = e.key.toLowerCase();

    if ((e.ctrlKey || e.metaKey) && key === "s") {
      e.preventDefault();
      saveCurrentFrame(false);
      return;
    }
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      saveCurrentFrame(true);
      return;
    }
    if (typing) return;

    if ((e.ctrlKey || e.metaKey) && (key === "z" || key === "y")) {
      e.preventDefault();
      undoOrRedo(key === "y" || e.shiftKey);
      return;
    }
    if (e.code === "Space") {
      e.preventDefault();
      if (!state.spaceHeld) {
        state.spaceHeld = true;
        ui.mainCanvas.style.cursor = "grab";
      }
      return;
    }
    if (key === "v" && !e.ctrlKey && !e.metaKey && !e.altKey) {
      if (!state.blinkRaw) {
        state.blinkRaw = true;
        ui.blinkRawBtn.classList.add("active");
        requestDraw();
      }
      return;
    }
    if (e.key === "Escape") {
      state.selectedIds.clear();
      state.interaction = null;
      updateToolbarAndInspector();
      requestDraw();
      return;
    }
    if ((e.key === "Delete" || e.key === "Backspace") && state.selectedIds.size > 0) {
      e.preventDefault();
      deletePointIds(new Set(state.selectedIds));
      return;
    }

    // Arrow keys: if points are selected -> 0.25px / 1.0px nudge! Otherwise left/right switches frame!
    if (["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"].includes(e.key)) {
      e.preventDefault();
      if (state.selectedIds.size > 0) {
        const step = e.shiftKey ? 1.0 : 0.25;
        const dx = e.key === "ArrowLeft" ? -step : e.key === "ArrowRight" ? step : 0;
        const dy = e.key === "ArrowUp" ? -step : e.key === "ArrowDown" ? step : 0;
        const next = clone(currentPoints());
        let lastMoved = null;
        for (const p of next) {
          if (state.selectedIds.has(p.id)) {
            p.uv = [
              Math.round(Math.max(0, Math.min(1919, p.uv[0] + dx)) * 10000) / 10000,
              Math.round(Math.max(0, Math.min(1079, p.uv[1] + dy)) * 10000) / 10000,
            ];
            p.origin = "user_nudged";
            lastMoved = p;
          }
        }
        if (lastMoved) state.cursorUV = [...lastMoved.uv];
        commitMutation(next, `已微调 ${state.selectedIds.size} 个点 (${step}px)`);
      } else if (e.key === "ArrowLeft") {
        ui.prevFrameBtn.click();
      } else if (e.key === "ArrowRight") {
        ui.nextFrameBtn.click();
      }
      return;
    }

    if (e.key === "[" || e.key === "PageUp") { e.preventDefault(); ui.prevFrameBtn.click(); return; }
    if (e.key === "]" || e.key === "PageDown") { e.preventDefault(); ui.nextFrameBtn.click(); return; }

    if (!e.ctrlKey && !e.metaKey && !e.altKey) {
      if (key === "s") setMode("select");
      else if (key === "a") setMode("add");
      else if (key === "d") setMode("delete");
      else if (key === "i") setMode("pick");
      else if (key === "r") reassignSelectedPoints();
      else if (key === "f") fitToViewport();
      else if (key === "g") { ui.showRefGrid.checked = !ui.showRefGrid.checked; requestDraw(); }
      else if (key === "m") { ui.showSamMask.checked = !ui.showSamMask.checked; requestDraw(); }
      else if (key === "h") { ui.focusTargetOnly.checked = !ui.focusTargetOnly.checked; requestDraw(); }
      else if (key === "l") { ui.showPointLines.checked = !ui.showPointLines.checked; requestDraw(); }
      else if (key === "t") { ui.showLabels.checked = !ui.showLabels.checked; requestDraw(); }
      else if (key === "1" || key === "4" || key === "0") {
        const z = key === "0" ? 10 : Number(key);
        const rect = ui.mainCanvas.getBoundingClientRect();
        zoomAtScreenPoint(z, rect.width * 0.5, rect.height * 0.5);
      }
    }
  });

  window.addEventListener("keyup", e => {
    if (e.code === "Space") {
      state.spaceHeld = false;
      if (!state.interaction) ui.mainCanvas.style.cursor = "crosshair";
    }
    if (e.key.toLowerCase() === "v") {
      state.blinkRaw = false;
      ui.blinkRawBtn.classList.remove("active");
      requestDraw();
    }
  });

  window.addEventListener("blur", () => {
    state.spaceHeld = false;
    state.blinkRaw = false;
    ui.blinkRawBtn.classList.remove("active");
    requestDraw();
  });

  function setMode(m) {
    state.mode = m;
    updateToolbarAndInspector();
  }

  // UI Control bindings
  document.querySelectorAll(".modeBtn").forEach(btn => {
    btn.addEventListener("click", () => setMode(btn.dataset.mode));
  });
  document.querySelectorAll(".zoomPresetBtn").forEach(btn => {
    btn.addEventListener("click", () => {
      const z = Number(btn.dataset.zoom);
      const rect = ui.mainCanvas.getBoundingClientRect();
      zoomAtScreenPoint(z, rect.width * 0.5, rect.height * 0.5);
    });
  });
  ui.zoomFitBtn.addEventListener("click", fitToViewport);

  ui.blinkRawBtn.addEventListener("pointerdown", () => { state.blinkRaw = true; requestDraw(); });
  ui.blinkRawBtn.addEventListener("pointerup", () => { state.blinkRaw = false; requestDraw(); });
  ui.blinkRawBtn.addEventListener("pointerleave", () => { state.blinkRaw = false; requestDraw(); });

  ui.prevFrameBtn.addEventListener("click", () => {
    const pos = state.filteredFrameIds.indexOf(state.currentFrameId);
    if (pos > 0) loadFrame(state.filteredFrameIds[pos - 1]);
  });
  ui.nextFrameBtn.addEventListener("click", () => {
    const pos = state.filteredFrameIds.indexOf(state.currentFrameId);
    if (pos >= 0 && pos < state.filteredFrameIds.length - 1) loadFrame(state.filteredFrameIds[pos + 1]);
  });

  ui.toggleLeftBtn.addEventListener("click", () => {
    ui.workspace.classList.toggle("hideLeft");
    setTimeout(requestDraw, 30);
  });
  ui.toggleRightBtn.addEventListener("click", () => {
    ui.workspace.classList.toggle("hideRight");
    setTimeout(requestDraw, 30);
  });

  ui.undoBtn.addEventListener("click", () => undoOrRedo(false));
  ui.redoBtn.addEventListener("click", () => undoOrRedo(true));
  ui.saveBtn.addEventListener("click", () => saveCurrentFrame(false));
  ui.reviewDoneBtn.addEventListener("click", () => saveCurrentFrame(true));
  ui.undoSavedBtn.addEventListener("click", undoLastSaved);

  ui.deleteSelectedBtn.addEventListener("click", () => deletePointIds(new Set(state.selectedIds)));
  ui.reassignSelectedBtn.addEventListener("click", reassignSelectedPoints);
  ui.selectMaskPointsBtn.addEventListener("click", () => {
    const inMask = currentPoints().filter(p => p.in_sam2_mask && isPointVisible(p)).map(p => p.id);
    state.selectedIds = new Set(inMask);
    updateToolbarAndInspector();
    requestDraw();
    setStatus(`已选中 ${inMask.length} 个位于 SAM2 遮罩内的点（可逐个核查或按 Delete 删除）`, "warn");
  });

  [
    ui.markerStyleSelect, ui.showRefGrid, ui.refOpacity, ui.showSamMask,
    ui.maskOpacity, ui.focusTargetOnly, ui.showPointLines, ui.showLabels,
    ui.warnMaskPoints, ui.pixelatedToggle, ui.loupeZoomSelect, ui.loupeShowOverlay,
  ].forEach(el => el.addEventListener("input", requestDraw));

  document.querySelectorAll(".layerVisCheck").forEach(ch => {
    ch.addEventListener("change", () => {
      if (ch.checked) state.visibleLayers.add(ch.value);
      else state.visibleLayers.delete(ch.value);
      requestDraw();
    });
  });

  [ui.rigFilter, ui.statusFilter, ui.unitFilter].forEach(el => {
    el.addEventListener("change", () => {
      renderFrameList();
      if (state.filteredFrameIds.length && !state.filteredFrameIds.includes(state.currentFrameId)) {
        loadFrame(state.filteredFrameIds[0]);
      } else {
        updateToolbarAndInspector();
      }
    });
  });

  [ui.onlyVisibleTargets, ui.targetLayerFilter, ui.targetSearchInput].forEach(el => {
    el.addEventListener("input", () => renderTargetList(false));
  });

  new ResizeObserver(() => requestDraw()).observe(ui.canvasWrap);

  window.addEventListener("beforeunload", e => {
    if ([...state.drafts.keys()].some(fid => isDirty(fid))) {
      e.preventDefault();
      e.returnValue = "";
    }
  });

  async function init() {
    try {
      const boot = await api("/api/bootstrap");
      state.bootstrap = boot;
      state.framesMeta = boot.frames || [];
      state.storageKey = `rinkspace.calibration_editor.v1:${boot.dataset_id}`;

      document.title = ui.pageTitle.textContent = boot.title || "逐帧取点审校台";
      for (const t of boot.targets || []) {
        state.targetById.set(t.id, t);
        state.targetColors.set(t.id, computeTargetColor(t));
      }

      restoreLocalDrafts();
      renderUnitFilterOptions();
      renderFrameList();

      const hashFid = new URLSearchParams(location.hash.slice(1)).get("frame");
      const firstId = state.filteredFrameIds.includes(hashFid)
        ? hashFid
        : (state.filteredFrameIds[0] || state.framesMeta[0]?.frame_id);
      if (firstId) {
        await loadFrame(firstId);
      } else {
        setStatus("数据集中暂无帧", "warn");
      }
    } catch (err) {
      setStatus(`初始化失败：${err.message}`, "error");
    }
  }

  init();
})();
