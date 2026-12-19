"""A package is checked against the selected commit, even in a dirty tree."""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pytest

from scripts import public_release as release


ROOT = Path(__file__).resolve().parents[1]
INDEX = "events/ankara_2026/public_results.json"
REFERENCE = json.loads((ROOT / INDEX).with_name("report_reference.json").read_bytes())
EXAMPLE = "okada_mei_sp"


def test_package_matches_git_commit_and_cannot_pick_up_editor_files(tmp_path):
    if not (ROOT / ".git").exists():
        pytest.skip("Git objects are needed to build from a commit")
    out = tmp_path / "release"
    commit = release.release(ROOT, "HEAD", INDEX, out, programme=EXAMPLE, build=True)
    (archive,) = out.glob("*.zip")
    with ZipFile(archive) as z:
        info = json.loads(z.read("RELEASE.json"))
        assert info["commit"] == commit and info["programme_id"] == EXAMPLE
        assert info["external_model"]["included"] is False
        assert info["source"]["frames"] == REFERENCE["programmes"][EXAMPLE]["frames"]
        assert info["reference_environment"]["lock"] == release.LOCK
        assert hashlib.sha256(z.read(release.LOCK)).hexdigest() == REFERENCE["environment_sha256"]
        for name, digest in info["files_sha256"].items():
            assert hashlib.sha256(z.read(name)).hexdigest() == digest
        assert all("/runs/" not in name and not name.endswith((".mp4", ".pt")) for name in z.namelist())
        assert all(f"/programmes/{EXAMPLE}/" in name for name in z.namelist() if "/programmes/" in name)
    assert release.release(ROOT, commit, INDEX, out, programme=EXAMPLE) == commit
    unpacked = tmp_path / "unpacked"
    with ZipFile(archive) as z:
        z.extractall(unpacked)
    report = tmp_path / "report"
    subprocess.run([sys.executable, "-B", "-m", "rinkspace", "programme-analytics",
                    "--public-index", INDEX, "--programme-id", EXAMPLE, "--output-dir", str(report)],
                   cwd=unpacked, check=True, env={**os.environ, "PYTHONPATH": str(unpacked / "src"),
                                                  "RINKSPACE_DATA_ROOT": str(tmp_path / "empty")})
    release.check_report(REFERENCE, json.loads((report / "analysis_report.json").read_bytes()), EXAMPLE)
    assert (report / "report.html").is_file()
    with pytest.raises(FileExistsError):
        release.release(ROOT, commit, INDEX, out, programme=EXAMPLE, build=True)
    with ZipFile(archive, "a") as z:
        z.writestr("unreviewed", b"unexpected")
    with pytest.raises(ValueError, match="archive member"):
        release.release(ROOT, commit, INDEX, out, programme=EXAMPLE)


def test_reject_package_in_project_even_before_reading_git(tmp_path):
    with pytest.raises(ValueError, match="external"):
        release.release(tmp_path, "HEAD", INDEX, tmp_path / "runs", build=True)
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("name", ["../record", "C:/other", "a\\b", "/x", "a/./b", "a//b"])
def test_release_paths_are_repository_relative(name):
    with pytest.raises(ValueError):
        release.relative(name)


def test_tampered_member_is_rejected_even_at_same_size(tmp_path):
    path = tmp_path / "sample.zip"
    release.archive(path, {"notes": b"123"}, build=True)
    with pytest.raises(ValueError, match="differs"):
        release.archive(path, {"notes": b"321"}, build=False)


def test_report_acceptance_distinguishes_rounding_from_identity_and_status():
    prov = copy.deepcopy(REFERENCE["programmes"][EXAMPLE])
    report = {"provenance": prov, "overview": prov.pop("overview")}
    prov.update(programme_id=EXAMPLE, clock_policy="native_integer_pts",
                input_sha256={"events": prov.pop("events_sha256")})
    release.check_report(REFERENCE, report, EXAMPLE)
    report["overview"]["peak_speed"]["value"] += .1
    release.check_report(REFERENCE, report, EXAMPLE)
    for key, changed in (("clock_policy", "resampled"), ("frames", prov["frames"] + 1),
                         ("accuracy_accepted", True), ("input_sha256", {"events": "changed"})):
        invalid = dict(report, provenance={**prov, key: changed})
        with pytest.raises(ValueError):
            release.check_report(REFERENCE, invalid, EXAMPLE)
    report["overview"]["active_distance"]["value"] += .2
    with pytest.raises(ValueError, match="active_distance"):
        release.check_report(REFERENCE, report, EXAMPLE)
