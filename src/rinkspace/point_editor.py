"""Loopback calibration point editor for frame-by-frame visual review and editing.

Source media and upstream observation packages remain strictly read-only.
All user edits (add, delete, move, reassign, review sign-off) are version-checked
and persisted atomically with server-side rollback snapshots in the dataset directory.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import mimetypes
import os
from pathlib import Path
import secrets
import threading
from urllib.parse import unquote, urlsplit
import uuid

import numpy as np


STATIC_DIR = Path(__file__).resolve().parent / "static"


class EditConflictError(ValueError):
    """Raised when client base_revision does not match current frame revision."""


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _write_atomic(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _point_to_segs_dist(u: float, v: float, segs: list[list[list[float]]]) -> float | None:
    best = 1e9
    found = False
    pt = np.array([u, v], dtype=np.float64)
    for seg in segs:
        arr = np.asarray(seg, dtype=np.float64)
        if arr.ndim != 2 or len(arr) < 2:
            continue
        found = True
        p0 = arr[:-1]
        d = arr[1:] - p0
        l2 = np.sum(d * d, axis=1)
        t = np.where(l2 > 1e-12, np.sum((pt - p0) * d, axis=1) / np.maximum(l2, 1e-12), 0.0)
        t = np.clip(t, 0.0, 1.0)
        proj = p0 + t[:, None] * d
        dist = float(np.min(np.hypot(proj[:, 0] - u, proj[:, 1] - v)))
        if dist < best:
            best = dist
    return round(best, 2) if found else None


class CalibrationPointEditorStore:
    def __init__(self, dataset_dir: str | Path):
        self.dataset_dir = Path(dataset_dir).resolve(strict=True)
        self.manifest_path = self.dataset_dir / "dataset_manifest.json"
        self.targets_path = self.dataset_dir / "targets.json"
        self.frames_dir = self.dataset_dir / "frames"
        self.images_dir = self.dataset_dir / "images"
        self.masks_dir = self.dataset_dir / "masks"
        self.history_dir = self.dataset_dir / "history"
        self.history_dir.mkdir(parents=True, exist_ok=True)

        if not self.manifest_path.is_file() or not self.targets_path.is_file():
            raise FileNotFoundError(f"Missing dataset_manifest.json or targets.json in {self.dataset_dir}")

        self.lock = threading.RLock()
        self.csrf_token = secrets.token_hex(16)
        self.targets: list[dict] = json.loads(self.targets_path.read_text(encoding="utf-8"))
        self.target_by_id: dict[str, dict] = {t["id"]: t for t in self.targets}
        self.manifest: dict = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self._mask_cache: dict[str, np.ndarray | None] = {}
        self._sync_manifest_from_frames()

    def _frame_path(self, frame_id: str) -> Path:
        clean = Path(frame_id).name
        if not clean or clean != frame_id or "/" in frame_id or "\\" in frame_id:
            raise ValueError(f"Invalid frame_id: {frame_id}")
        p = self.frames_dir / f"{clean}.json"
        if not p.is_file():
            raise FileNotFoundError(f"Frame not found: {frame_id}")
        return p

    def _history_files(self, frame_id: str) -> list[Path]:
        return sorted(self.history_dir.glob(f"{frame_id}_rev*.json"))

    def _load_mask_bool(self, frame_id: str) -> np.ndarray | None:
        if frame_id in self._mask_cache:
            return self._mask_cache[frame_id]
        npz_p = self.masks_dir / f"{frame_id}_sam2_mask.npz"
        if not npz_p.is_file():
            self._mask_cache[frame_id] = None
            return None
        d = np.load(npz_p, allow_pickle=False)
        h, w = [int(x) for x in d["shape"].tolist()]
        unpacked = np.unpackbits(d["mask"], axis=1)[:, :w].astype(bool)
        if unpacked.shape != (h, w):
            self._mask_cache[frame_id] = None
            return None
        self._mask_cache[frame_id] = unpacked
        return unpacked

    def _sync_manifest_from_frames(self) -> None:
        with self.lock:
            rows = []
            for item in self.manifest.get("frames", []):
                fid = item["frame_id"]
                fp = self.frames_dir / f"{fid}.json"
                if not fp.is_file():
                    continue
                fdoc = json.loads(fp.read_text(encoding="utf-8"))
                pts = fdoc.get("points", [])
                obs_units = sorted({
                    self.target_by_id[p["target_id"]]["unit"]
                    for p in pts
                    if p.get("target_id") in self.target_by_id
                })
                in_mask = sum(1 for p in pts if p.get("in_sam2_mask"))
                rows.append({
                    **item,
                    "revision": int(fdoc.get("revision", 1)),
                    "user_reviewed": bool(fdoc.get("user_reviewed", False)),
                    "review_note": str(fdoc.get("review_note", "")),
                    "point_count": len(pts),
                    "points_in_sam2_mask": in_mask,
                    "observed_units": obs_units,
                    "visible_units": fdoc.get("visible_units", item.get("visible_units", [])),
                })
            self.manifest["frames"] = rows
            self.manifest["frame_count"] = len(rows)
            self.manifest["rig_counts"] = dict(Counter(r["rig_id"] for r in rows))
            self.manifest["reviewed_count"] = sum(1 for r in rows if r.get("user_reviewed"))

    def bootstrap_payload(self) -> dict:
        with self.lock:
            # Build unit-level rig coverage summary across all frames
            unit_rig_frames: dict[str, dict[str, int]] = {}
            for row in self.manifest["frames"]:
                rig = row["rig_id"]
                for u in row.get("observed_units", []):
                    entry = unit_rig_frames.setdefault(u, {"main": 0, "secondary": 0, "end": 0})
                    if rig in entry:
                        entry[rig] += 1
            return {
                "dataset_id": self.manifest.get("dataset_id", "calibration_dataset"),
                "title": self.manifest.get("title", "逐帧取点审校台"),
                "reference_model_label": self.manifest.get("reference_model_label", ""),
                "csrf_token": self.csrf_token,
                "dataset_path": str(self.dataset_dir),
                "frame_count": self.manifest["frame_count"],
                "reviewed_count": self.manifest.get("reviewed_count", 0),
                "rig_counts": self.manifest.get("rig_counts", {}),
                "frames": deepcopy(self.manifest["frames"]),
                "targets": self.targets,
                "unit_rig_coverage": unit_rig_frames,
            }

    def get_frame(self, frame_id: str) -> dict:
        with self.lock:
            fp = self._frame_path(frame_id)
            doc = json.loads(fp.read_text(encoding="utf-8"))
            doc["image_url"] = f"/api/images/{doc['image_file']}"
            doc["mask_url"] = f"/api/masks/{doc['mask_file']}" if doc.get("mask_file") else None
            doc["history_count"] = len(self._history_files(frame_id))
            return doc

    def save_frame(self, frame_id: str, body: dict) -> dict:
        with self.lock:
            fp = self._frame_path(frame_id)
            current_bytes = fp.read_bytes()
            current = json.loads(current_bytes.decode("utf-8"))
            cur_rev = int(current.get("revision", 1))
            base_rev = body.get("base_revision")
            if base_rev is None or int(base_rev) != cur_rev:
                raise EditConflictError(f"帧版本冲突（当前版本 {cur_rev}，提交基于版本 {base_rev}）")

            raw_points = body.get("points")
            if not isinstance(raw_points, list):
                raise ValueError("points 必须是列表")

            segs_by_pid = {pl["id"]: pl["segs"] for pl in current.get("reference_polylines", [])}
            mask_bool = self._load_mask_bool(frame_id)

            cleaned_points = []
            seen_ids = set()
            for idx, pt in enumerate(raw_points):
                tid = str(pt.get("target_id", "")).strip()
                if tid not in self.target_by_id:
                    raise ValueError(f"未知的模型标准物 ID: {tid}")
                uv = pt.get("uv")
                if not (isinstance(uv, (list, tuple)) and len(uv) == 2):
                    raise ValueError("点坐标 uv 必须是长度为 2 的数组")
                u, v = float(uv[0]), float(uv[1])
                if not (math.isfinite(u) and math.isfinite(v) and -5.0 <= u <= 1925.0 and -5.0 <= v <= 1085.0):
                    raise ValueError(f"点坐标超出画面范围: ({u}, {v})")
                u = round(max(0.0, min(1919.0, u)), 4)
                v = round(max(0.0, min(1079.0, v)), 4)

                pid = str(pt.get("id") or f"user_{uuid.uuid4().hex[:10]}")
                if pid in seen_ids:
                    pid = f"{pid}_{idx}"
                seen_ids.add(pid)

                in_mask = False
                if mask_bool is not None:
                    iu = min(1919, max(0, int(round(u))))
                    iv = min(1079, max(0, int(round(v))))
                    in_mask = bool(mask_bool[iv, iu])

                origin = str(pt.get("origin") or "user_manual")
                cleaned_points.append({
                    "id": pid,
                    "uv": [u, v],
                    "target_id": tid,
                    "station": round(float(pt.get("station", 0.0)), 6),
                    "station_fixed": bool(pt.get("station_fixed", False)),
                    "origin": origin,
                    "in_sam2_mask": in_mask,
                    "ref_dist_px": _point_to_segs_dist(u, v, segs_by_pid.get(tid, [])),
                })

            # Archive previous revision snapshot for server-side undo
            snap_path = self.history_dir / f"{frame_id}_rev{cur_rev:04d}.json"
            _write_atomic(snap_path, current_bytes)

            next_rev = cur_rev + 1
            obs_units = sorted({self.target_by_id[p["target_id"]]["unit"] for p in cleaned_points})
            in_mask_cnt = sum(1 for p in cleaned_points if p["in_sam2_mask"])

            updated = deepcopy(current)
            updated["revision"] = next_rev
            if "user_reviewed" in body:
                updated["user_reviewed"] = bool(body["user_reviewed"])
            if "review_note" in body:
                updated["review_note"] = str(body["review_note"])[:500]
            updated["updated_at"] = datetime.now(timezone.utc).isoformat()
            updated["points"] = cleaned_points
            updated["observed_units"] = obs_units
            updated.setdefault("metrics", {})["points_in_sam2_mask"] = in_mask_cnt

            _write_atomic(fp, _json_bytes(updated))
            self._sync_manifest_from_frames()
            _write_atomic(self.manifest_path, _json_bytes(self.manifest))
            return self.get_frame(frame_id)

    def undo_saved(self, frame_id: str, base_revision: int) -> dict:
        with self.lock:
            fp = self._frame_path(frame_id)
            current = json.loads(fp.read_text(encoding="utf-8"))
            cur_rev = int(current.get("revision", 1))
            if int(base_revision) != cur_rev:
                raise EditConflictError(f"帧版本冲突（当前版本 {cur_rev}，请求基于版本 {base_revision}）")
            snaps = self._history_files(frame_id)
            if not snaps:
                raise ValueError("此帧没有可回退的已保存历史版本")
            last_snap = snaps[-1]
            restored = json.loads(last_snap.read_text(encoding="utf-8"))
            restored["revision"] = cur_rev + 1
            restored["restored_at"] = datetime.now(timezone.utc).isoformat()
            _write_atomic(fp, _json_bytes(restored))
            last_snap.unlink(missing_ok=True)
            self._sync_manifest_from_frames()
            _write_atomic(self.manifest_path, _json_bytes(self.manifest))
            return self.get_frame(frame_id)


def _make_handler(store: CalibrationPointEditorStore):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            return

        def _send_json(self, code: int, payload: object) -> None:
            raw = _json_bytes(payload)
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_file(self, path: Path, cache: str = "no-store") -> None:
            if not path.is_file():
                self._send_json(404, {"error": f"文件不存在: {path.name}"})
                return
            data = path.read_bytes()
            ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype == "application/javascript":
                ctype += "; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", cache)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            parsed = urlsplit(self.path)
            route = unquote(parsed.path)
            try:
                if route in ("/", "/index.html"):
                    return self._send_file(STATIC_DIR / "point_editor.html", cache="no-store")
                if route.startswith("/static/"):
                    rel = Path(route.removeprefix("/static/")).name
                    return self._send_file(STATIC_DIR / rel, cache="no-store")
                if route == "/api/health":
                    return self._send_json(200, {
                        "status": "ok",
                        "dataset": str(store.dataset_dir),
                        "frame_count": store.manifest["frame_count"],
                    })
                if route == "/api/bootstrap":
                    return self._send_json(200, store.bootstrap_payload())
                if route.startswith("/api/frames/"):
                    fid = route.removeprefix("/api/frames/").strip("/")
                    return self._send_json(200, store.get_frame(fid))
                if route.startswith("/api/images/"):
                    fname = Path(route.removeprefix("/api/images/")).name
                    return self._send_file(store.images_dir / fname, cache="private, max-age=3600")
                if route.startswith("/api/masks/"):
                    fname = Path(route.removeprefix("/api/masks/")).name
                    return self._send_file(store.masks_dir / fname, cache="private, max-age=3600")
                self._send_json(404, {"error": f"未知路径: {route}"})
            except FileNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

        def do_POST(self) -> None:
            parsed = urlsplit(self.path)
            route = unquote(parsed.path)
            try:
                token = self.headers.get("X-Editor-Token", "")
                if not secrets.compare_digest(token, store.csrf_token):
                    return self._send_json(403, {"error": "无效的会话令牌，请刷新页面重试"})
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length) if length > 0 else b"{}"
                body = json.loads(raw_body.decode("utf-8"))

                if route.startswith("/api/frames/") and route.endswith("/save"):
                    fid = route.removeprefix("/api/frames/").removesuffix("/save").strip("/")
                    return self._send_json(200, store.save_frame(fid, body))
                if route.startswith("/api/frames/") and route.endswith("/undo_saved"):
                    fid = route.removeprefix("/api/frames/").removesuffix("/undo_saved").strip("/")
                    return self._send_json(200, store.undo_saved(fid, int(body["base_revision"])))

                self._send_json(404, {"error": f"未知操作路径: {route}"})
            except EditConflictError as exc:
                self._send_json(409, {"error": str(exc)})
            except (ValueError, KeyError) as exc:
                self._send_json(400, {"error": str(exc)})
            except FileNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    return Handler


def serve_point_editor(dataset_dir: str | Path, port: int = 48180, open_browser: bool = False) -> None:
    store = CalibrationPointEditorStore(dataset_dir)
    server = ThreadingHTTPServer(("127.0.0.1", int(port)), _make_handler(store))
    url = f"http://127.0.0.1:{server.server_port}/"
    runtime_info = {
        "url": url,
        "port": int(server.server_port),
        "pid": os.getpid(),
        "dataset": str(store.dataset_dir),
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    _write_atomic(store.dataset_dir / "point_editor_runtime.json", _json_bytes(runtime_info))
    print(f"Point editor listening on {url} (dataset={store.dataset_dir}, frames={store.manifest['frame_count']})", flush=True)
    if open_browser:
        import webbrowser
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
