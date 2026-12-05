"""A failed delivery must retain the previously registered review bytes."""
import av
import numpy as np
import pytest
from pathlib import Path

from calibration.program_tracking.body_tracking import review_delivery as delivery
from rinkspace.review.body_storage import Programme, digest, read


def movie(path, shade):
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=25)
        stream.width = stream.height = 32
        stream.options = {"bf": "0"}
        for _ in range(4):
            frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), shade, np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


@pytest.fixture
def rendered(tmp_path):
    binding = tmp_path / "project/events/e/programmes/p"
    binding.mkdir(parents=True)
    scope = Programme.from_binding(binding, data=tmp_path / "data")
    folder = scope.runtime / "review"
    folder.mkdir(parents=True)
    source, parameter = tmp_path / "source.mp4", folder / "fit.npz"
    movie(source, 1)
    parameter.write_bytes(b"frozen fitted parameter")
    pending, target = folder / "review.pending.mp4", folder / "review.mp4"
    options = dict(scope=scope, pending=pending, movie=target, source_video=source,
                   pts=[1000, 1040, 1080, 1120], time_base=(1, 1000),
                   parameter=parameter, parameter_sha256=digest(parameter))
    movie(pending, 16)
    delivery.deliver_body_review(**options)
    old = target.read_bytes()
    history = scope.runtime / "body_review_history.json"
    old_history = history.read_bytes()
    movie(pending, 192)
    new = pending.read_bytes()
    assert old != new
    return options, old, new, history, old_history


@pytest.mark.parametrize("failure", ["evidence", "before_receipt"])
def test_failure_before_receipt_preserves_old_movie_and_retry(rendered, monkeypatch, failure):
    options, old, new, history, old_history = rendered

    def failed(*args, **kwargs):
        raise PermissionError("injected write failure")

    with monkeypatch.context() as patch:
        if failure == "before_receipt":
            patch.setattr(delivery, "rotate", failed)
        with pytest.raises(PermissionError, match="injected"):
            delivery.deliver_body_review(**options, **({"evidence": failed} if failure == "evidence" else {}))
    assert options["movie"].read_bytes() == old
    assert options["pending"].read_bytes() == new
    assert history.read_bytes() == old_history
    # A rerun must not be trapped by a movie SHA that has no matching receipt.
    delivery.deliver_body_review(**options)
    assert options["movie"].read_bytes() == new
    assert not options["pending"].exists()
    assert not list(options["movie"].parent.glob("*.previous.mp4"))


def test_cleanup_failure_after_receipt_keeps_the_committed_movie(rendered, monkeypatch):
    options, old, new, history, _ = rendered
    rotate = delivery.rotate

    def failed_after_commit(*args, **kwargs):
        rotate(*args, **kwargs)
        raise PermissionError("injected cleanup failure")

    monkeypatch.setattr(delivery, "rotate", failed_after_commit)
    with pytest.raises(PermissionError, match="cleanup"):
        delivery.deliver_body_review(**options)
    assert options["movie"].read_bytes() == new
    assert not options["pending"].exists()
    assert read(history)[-1]["sha256"] == digest(options["movie"])
    assert not list(options["movie"].parent.glob("*.previous.mp4"))


@pytest.mark.parametrize("failure", ["second_sidecar", "before_receipt"])
@pytest.mark.parametrize("existing_receipt", [False, True])
def test_staged_evidence_rolls_back_with_movie_and_can_retry(rendered, monkeypatch, failure, existing_receipt):
    options, old, new, history, old_history = rendered
    folder = options["movie"].parent
    pixels, receipt = folder/"pixel_errors.npz", folder/"video.json"
    pixel_pending, receipt_pending = folder/"pixel_errors.pending.npz", folder/"video.pending.json"
    pixels.write_bytes(b"previous measurements")
    if existing_receipt:
        receipt.write_bytes(b"previous evidence receipt")

    def stage(review):
        pixel_pending.write_bytes(b"new measurements")
        receipt_pending.write_text(review.sha256)
        return ((pixel_pending, pixels), (receipt_pending, receipt))

    replace = Path.replace
    def fail_install(self, target):
        if self == receipt_pending and Path(target) == receipt:
            raise PermissionError("injected second sidecar failure")
        return replace(self, target)

    def fail_commit(*args, **kwargs):
        raise PermissionError("injected history failure")

    with monkeypatch.context() as patch:
        if failure == "second_sidecar":
            patch.setattr(Path, "replace", fail_install)
        else:
            patch.setattr(delivery, "rotate", fail_commit)
        with pytest.raises(PermissionError, match="injected"):
            delivery.deliver_body_review(**options, stage_evidence=stage)
    assert options["movie"].read_bytes() == old
    assert options["pending"].read_bytes() == new
    assert history.read_bytes() == old_history
    assert pixels.read_bytes() == b"previous measurements"
    if existing_receipt:
        assert receipt.read_bytes() == b"previous evidence receipt"
    else:
        assert not receipt.exists()
    assert pixel_pending.read_bytes() == b"new measurements"
    assert receipt_pending.read_text() == digest(options["pending"])
    delivery.deliver_body_review(**options, stage_evidence=stage)
    assert options["movie"].read_bytes() == new
    assert pixels.read_bytes() == b"new measurements"
    assert receipt.read_text() == digest(options["movie"])
    assert not pixel_pending.exists() and not receipt_pending.exists()
    assert not list(folder.glob("*.previous.*"))


def test_staging_failure_cannot_publish_partial_evidence(rendered):
    options, old, new, history, old_history = rendered
    folder = options["movie"].parent
    pixels = folder/"pixel_errors.npz"
    pixels.write_bytes(b"previous measurements")
    def stage(review):
        (folder/"pixel_errors.pending.npz").write_bytes(b"new measurements")
        raise PermissionError("injected receipt staging failure")
    with pytest.raises(PermissionError, match="staging failure"):
        delivery.deliver_body_review(**options, stage_evidence=stage)
    assert options["movie"].read_bytes() == old
    assert options["pending"].read_bytes() == new
    assert history.read_bytes() == old_history
    assert pixels.read_bytes() == b"previous measurements"


def test_cleanup_failure_keeps_committed_sidecars_with_the_movie(rendered, monkeypatch):
    options, _, new, history, _ = rendered
    receipt = options["movie"].parent/"video.json"
    receipt.write_bytes(b"previous receipt")
    staged = receipt.with_suffix(".pending.json")
    def stage(review):
        staged.write_text(review.sha256)
        return ((staged, receipt),)
    rotate = delivery.rotate
    def fail_after_commit(*args, **kwargs):
        rotate(*args, **kwargs)
        raise PermissionError("injected post-commit cleanup failure")
    monkeypatch.setattr(delivery, "rotate", fail_after_commit)
    with pytest.raises(PermissionError, match="post-commit"):
        delivery.deliver_body_review(**options, stage_evidence=stage)
    assert options["movie"].read_bytes() == new
    assert receipt.read_text() == digest(options["movie"]) == read(history)[-1]["sha256"]
    assert not staged.exists()


@pytest.mark.parametrize("target_kind", ["parameter", "movie", "outside"])
def test_staging_cannot_replace_inputs_or_alias_other_targets(rendered, target_kind):
    options, old, new, history, old_history = rendered
    folder = options["movie"].parent
    staged = folder/"proof.pending.json"
    target = {"parameter": options["parameter"], "movie": options["movie"],
              "outside": folder.parent/"proof.json"}[target_kind]
    def stage(review):
        staged.write_text(review.sha256)
        return ((staged, target),)
    with pytest.raises(ValueError, match="staging paths|staged review evidence"):
        delivery.deliver_body_review(**options, stage_evidence=stage)
    assert options["movie"].read_bytes() == old
    assert options["pending"].read_bytes() == new
    assert history.read_bytes() == old_history
    assert digest(options["parameter"]) == options["parameter_sha256"]


@pytest.mark.parametrize('failure_at', ['new_file_return', 'old_file_restore'])
def test_failed_sidecar_rollback_still_restores_movie_and_retains_old_evidence(rendered, monkeypatch, failure_at):
    options, old, new, history, old_history = rendered
    folder = options['movie'].parent
    receipt = folder/'video.json'
    staged = folder/'video.pending.json'
    receipt.write_bytes(b'old receipt bytes')
    def stage(review):
        staged.write_text(review.sha256)
        return ((staged, receipt),)
    def fail_commit(*args, **kwargs):
        raise PermissionError('injected commit failure')
    replace = Path.replace
    def fail_rollback(self, target):
        target = Path(target)
        if failure_at == 'new_file_return' and self == receipt and target == staged:
            raise PermissionError('injected new file return failure')
        if failure_at == 'old_file_restore' and '.previous.' in self.name and target == receipt:
            raise PermissionError('injected old file restoration failure')
        return replace(self, target)
    monkeypatch.setattr(delivery, 'rotate', fail_commit)
    monkeypatch.setattr(Path, 'replace', fail_rollback)
    with pytest.raises(ExceptionGroup, match='rollback was incomplete') as problem:
        delivery.deliver_body_review(**options, stage_evidence=stage)
    assert len(problem.value.exceptions) == 2
    assert options['movie'].read_bytes() == old
    assert options['pending'].read_bytes() == new
    assert history.read_bytes() == old_history
    backups = list(folder.glob('.video.*.previous.json'))
    assert len(backups) == 1 and backups[0].read_bytes() == b'old receipt bytes'
    if failure_at == 'new_file_return':
        assert receipt.read_text() == digest(options['pending'])
    else:
        assert staged.read_text() == digest(options['pending']) and not receipt.exists()


def test_cancellation_during_history_commit_restores_existing_review(rendered, monkeypatch):
    options, old, new, history, old_history = rendered
    def cancelled(*args, **kwargs):
        raise KeyboardInterrupt()
    monkeypatch.setattr(delivery, 'rotate', cancelled)
    with pytest.raises(KeyboardInterrupt):
        delivery.deliver_body_review(**options)
    assert options['movie'].read_bytes() == old
    assert options['pending'].read_bytes() == new
    assert history.read_bytes() == old_history


@pytest.mark.parametrize('reserved', ['body_review_history.json', 'body_review_history.pending.json',
                                     '.review-render.lock', '.review-render.LOCK'])
def test_staging_cannot_replace_publication_control_files(rendered, reserved):
    options, old, new, history, old_history = rendered
    # Place this review directly in the runtime root, where its history lives.
    options['pending'].replace(history.parent/options['pending'].name)
    options['movie'].replace(history.parent/options['movie'].name)
    options = dict(options, pending=history.parent/options['pending'].name,
                   movie=history.parent/options['movie'].name)
    # Its existing receipt names the old path. Use the already matching film
    # as the incoming bytes so the destination ownership check is not at issue.
    options['pending'].write_bytes(old)
    staged = history.parent/'proof.pending.json'
    def stage(review):
        staged.write_text(review.sha256)
        return ((staged, history.parent/reserved),)
    with pytest.raises(ValueError, match='publication metadata or locks'):
        delivery.deliver_body_review(**options, stage_evidence=stage)
    assert options['movie'].read_bytes() == old
    assert history.read_bytes() == old_history


def test_existing_blade_review_is_rejected_before_reading_or_rewriting_evidence(tmp_path):
    from calibration.program_tracking.body_tracking.blade_review import render
    output = tmp_path/'review'
    output.mkdir()
    movie_path = output/'S01_blades_continuous.mp4'
    movie_path.write_bytes(b'existing review')
    checks = output/'source_curve_checks.json'
    checks.write_bytes(b'existing source curve measurements')
    with pytest.raises(FileExistsError):
        render(tmp_path/'missing_source', output, tmp_path/'binding')
    assert movie_path.read_bytes() == b'existing review'
    assert checks.read_bytes() == b'existing source curve measurements'

def test_changed_original_in_staging_rolls_back_all_new_evidence(rendered):
    options,old,new,history,old_history = rendered
    source=options['source_video']
    original_sha=digest(source)
    pixel=options['movie'].with_name('pixel_errors.npz')
    receipt=pixel.with_name('video.json')
    pixel.write_bytes(b'old measurements')
    receipt.write_bytes(b'old receipt')
    def stage(review):
        assert review.source_sha256==original_sha
        movie(source,220)
        targets=[pixel,receipt]
        pairs=[(p.with_suffix('.pending'),p) for p in targets]
        for pending,_ in pairs:
            pending.write_bytes(b'new evidence')
        return pairs
    with pytest.raises(ValueError, match="Original video changed"):
        delivery.deliver_body_review(**options,source_sha256=original_sha,stage_evidence=stage)
    assert options['movie'].read_bytes()==old
    assert history.read_bytes()==old_history
    assert pixel.read_bytes()==b'old measurements' and receipt.read_bytes()==b'old receipt'
