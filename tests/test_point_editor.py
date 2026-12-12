from __future__ import annotations

import http.client
import json
from http.server import ThreadingHTTPServer
from pathlib import Path
import threading

import numpy as np
import pytest

from rinkspace.point_editor import CalibrationPointEditorStore, EditConflictError, _make_handler


def _make_sample_dataset(tmp_path: Path) -> Path:
    ds = tmp_path / "sample_ds"
    for sub in ("frames", "images", "masks", "history"):
        (ds / sub).mkdir(parents=True, exist_ok=True)

    targets = [
        {"id": "board/continuous/top", "unit": "board.top", "layer": "board", "subkind": "board_edge", "label": "围挡上沿"},
        {"id": "ice/C0", "unit": "C0", "layer": "ice", "subkind": "ice_line", "label": "中圈 C0"},
    ]
    (ds / "targets.json").write_text(json.dumps(targets, ensure_ascii=False), encoding="utf-8")

    # Minimal 1080x1920 packed mask with pixel (500, 900) = True
    mask = np.zeros((1080, 1920), dtype=bool)
    mask[500, 900] = True
    np.savez_compressed(ds / "masks" / "F001_sam2_mask.npz", mask=np.packbits(mask, axis=1), shape=np.array([1080, 1920], dtype=np.int32))
    (ds / "images" / "F001.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (ds / "masks" / "F001_sam2_mask.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    frame_doc = {
        "schema": "rinkspace.calibration.point_editor_frame.v1",
        "frame_id": "F001",
        "index": 1,
        "revision": 1,
        "user_reviewed": False,
        "source": {
            "kind": "programme_native_50fps",
            "programme": "prog_a",
            "programme_zh": "节目A",
            "shot_id": "s01",
            "rig_id": "main",
            "pts": 256000,
            "time_base": "1/12800",
            "source_seconds": 20.0,
        },
        "metrics": {"v_cam_px_frame": 0.1, "bg_diff_p50": 0.4, "fx_px": 4500.0, "points_in_sam2_mask": 0},
        "image_file": "F001.png",
        "mask_file": "F001_sam2_mask.png",
        "visible_target_ids": ["board/continuous/top", "ice/C0"],
        "visible_units": ["board.top", "C0"],
        "observed_units": ["board.top"],
        "points": [
            {"id": "orig_0000", "uv": [100.0, 200.0], "target_id": "board/continuous/top", "station": 0.1, "station_fixed": False, "origin": "historical", "in_sam2_mask": False, "ref_dist_px": 0.0}
        ],
        "reference_polylines": [
            {"id": "board/continuous/top", "layer": "board", "segs": [[[90.0, 200.0], [110.0, 200.0]]]},
            {"id": "ice/C0", "layer": "ice", "segs": [[[400.0, 600.0], [450.0, 600.0]]]},
        ],
    }
    (ds / "frames" / "F001.json").write_text(json.dumps(frame_doc, ensure_ascii=False), encoding="utf-8")

    manifest = {
        "schema": "rinkspace.calibration.point_editor_dataset.v1",
        "dataset_id": "test_ds",
        "title": "测试审校集",
        "frames": [
            {
                "frame_id": "F001",
                "index": 1,
                "rig_id": "main",
                "programme": "prog_a",
                "programme_zh": "节目A",
                "shot_id": "s01",
                "pts": 256000,
                "source_seconds": 20.0,
                "fx_px": 4500.0,
                "point_count": 1,
                "points_in_sam2_mask": 0,
                "observed_units": ["board.top"],
                "visible_units": ["board.top", "C0"],
            }
        ],
    }
    (ds / "dataset_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return ds


def test_point_editor_store_and_http_roundtrip(tmp_path: Path):
    ds = _make_sample_dataset(tmp_path)
    store = CalibrationPointEditorStore(ds)
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(store))
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    def _req(method: str, path: str, body: dict | None = None, token: str = "") -> tuple[int, dict]:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        try:
            headers = {"Accept": "application/json"}
            payload = None
            if body is not None:
                payload = json.dumps(body).encode("utf-8")
                headers["Content-Type"] = "application/json"
            if token:
                headers["X-Editor-Token"] = token
            conn.request(method, path, body=payload, headers=headers)
            resp = conn.getresponse()
            data = json.loads(resp.read().decode("utf-8"))
            return resp.status, data
        finally:
            conn.close()

    try:
        code, boot = _req("GET", "/api/bootstrap")
        assert code == 200
        assert boot["frame_count"] == 1
        token = boot["csrf_token"]

        code, f1 = _req("GET", "/api/frames/F001")
        assert code == 200
        assert f1["revision"] == 1
        assert len(f1["points"]) == 1

        # Save: move + reassign first point, add a second point inside SAM2 mask (900, 500)
        new_pts = [
            {"id": "orig_0000", "uv": [420.0, 603.0], "target_id": "ice/C0", "origin": "user_reassigned"},
            {"id": "user_1", "uv": [900.0, 500.0], "target_id": "board/continuous/top", "origin": "user_manual"},
        ]
        code, saved = _req("POST", "/api/frames/F001/save", {"base_revision": 1, "points": new_pts, "user_reviewed": True}, token=token)
        assert code == 200
        assert saved["revision"] == 2
        assert saved["user_reviewed"] is True
        assert saved["history_count"] == 1
        assert saved["points"][0]["ref_dist_px"] == 3.0
        assert saved["points"][1]["in_sam2_mask"] is True

        # Stale base_revision=1 must fail with HTTP 409
        code_stale, _ = _req("POST", "/api/frames/F001/save", {"base_revision": 1, "points": []}, token=token)
        assert code_stale == 409

        # Undo saved revision -> restores original point & user_reviewed=False
        code_undo, restored = _req("POST", "/api/frames/F001/undo_saved", {"base_revision": 2}, token=token)
        assert code_undo == 200
        assert restored["revision"] == 3
        assert restored["user_reviewed"] is False
        assert len(restored["points"]) == 1
        assert restored["points"][0]["target_id"] == "board/continuous/top"
    finally:
        server.shutdown()
        server.server_close()
