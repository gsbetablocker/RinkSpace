import csv
from fractions import Fraction
import hashlib
import json
import shutil

import av
import numpy as np
import pytest

from rinkspace import broadcast_survey as survey
from rinkspace.cli import main


def _source(path, pts=(0, 1, 2, 3, 4, 5)):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("ffv1", rate=10)
        stream.width, stream.height = 320, 180
        stream.pix_fmt = "bgr0"
        for i, t in enumerate(pts):
            pixels = np.zeros((180, 320, 3), np.uint8)
            if i >= 2:
                pixels[:60] = (200, 0, 0)
            if i >= 4:
                pixels[:] = 255
            frame = av.VideoFrame.from_ndarray(pixels, format="bgr24")
            frame.time_base = Fraction(1, 10)
            frame.pts = t
            container.mux(stream.encode(frame))
        container.mux(stream.encode())


@pytest.mark.skipif(not shutil.which("ffprobe"), reason="ffprobe unavailable")
def test_broadcast_cli_native_index(tmp_path, monkeypatch):
    video, out = tmp_path / "small.mkv", tmp_path / "survey"
    _source(video)
    monkeypatch.setattr(survey, "CHECKPOINT", 2)
    assert main(["broadcast-survey", str(video), "--out", str(out)]) == 0
    state = json.loads((out / "summary.json").read_text())
    assert state["status"] == "complete"
    assert state["source_sha256"] == hashlib.sha256(video.read_bytes()).hexdigest()
    assert state["time_base"] == "1/1000"
    assert state["delta_pts_histogram"] == {"100": 5}
    rows = list(csv.DictReader((out / "frames.csv").read_text().splitlines()))
    assert [int(r["pts"]) for r in rows] == list(range(0, 600, 100))
    assert [int(r["frame"]) for r in rows] == list(range(6))
    assert rows[1]["identical_thumb"] == "1"
    assert float(rows[2]["mad_top"]) > 0 and float(rows[2]["mad_mid"]) == 0
    assert rows[4]["cut"] == "1"
    shots = list(csv.DictReader((out / "shots.csv").read_text().splitlines()))
    assert [(int(s["first_frame"]), int(s["last_frame"])) for s in shots] == [(0, 3), (4, 5)]
    thumbs = np.load(out / "thumbs.npy", mmap_mode="r")
    assert thumbs.shape == (6, 180, 320, 3) and thumbs.dtype == np.uint8
    np.testing.assert_array_equal(thumbs[2, 8, 10], [200, 0, 0])
    with pytest.raises(FileExistsError):
        survey.run(video, out)
    assert json.loads((out / "summary.json").read_text()) == state


@pytest.mark.skipif(not shutil.which("ffprobe"), reason="ffprobe unavailable")
@pytest.mark.parametrize(("last", "reason"), [(3, "PTS gap"), (1, "Non-increasing PTS")])
def test_broadcast_bad_time_keeps_progress(tmp_path, last, reason):
    video, out = tmp_path / "gap.mkv", tmp_path / "survey"
    _source(video, (0, 1, last))
    with pytest.raises(ValueError, match=reason):
        survey.run(video, out)
    state = json.loads((out / "summary.json").read_text())
    assert state["status"] == "failed" and "frame 2" in state["error"]
    assert state["frame_count"] == 2 and state["last_pts"] == 100
    assert np.load(out / "thumbs.npy", mmap_mode="r").shape[0] == 2
    assert not (out / "shots.csv").exists()


@pytest.mark.skipif(not shutil.which("ffprobe"), reason="ffprobe unavailable")
def test_broadcast_declared_count_mismatch(tmp_path, monkeypatch):
    video, out = tmp_path / "short.mkv", tmp_path / "survey"
    _source(video, (5, 6, 7))
    info = survey.media.probe(video)
    info["probe"]["streams"][0]["nb_frames"] = "4"
    monkeypatch.setattr(survey.media, "probe", lambda path: info)
    with pytest.raises(ValueError, match="Decoded 3 frames, expected 4"):
        survey.run(video, out)
    state = json.loads((out / "summary.json").read_text())
    assert state["status"] == "failed" and state["first_pts"] == 500
    assert not (out / "shots.csv").exists()
