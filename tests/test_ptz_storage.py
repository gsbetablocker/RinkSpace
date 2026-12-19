from types import SimpleNamespace
from pathlib import Path
import os
import numpy as np
import pytest

from rinkspace import ptz_storage as ps
from rinkspace.review import ptz_derivative_cache as cache
from rinkspace.review.ptz_audit import save_json
from rinkspace.review.ptz_inputs import digest
from rinkspace.session.ptz_experiment import save_arrays


def test_qa_scope_and_filters(tmp_path):
    root = tmp_path / "event" / "qa"
    root.mkdir(parents=True)
    store = SimpleNamespace(configured=True, event=root.parent, data=tmp_path)
    assert ps.qa_root(store) == root
    (root / ".git").mkdir()
    (root / ".git" / "objects.npz").write_bytes(b"git")
    for name in ("x.npz", "image.png", "run.partial", "y.csv"):
        (root / name).write_bytes(b"data")
    entries = list(ps.inventory(root))
    assert len(entries) == 4
    assert {e.path.name for e in entries if ps.eligible(e, 4)} <= {"x.npz", "y.csv"}
    assert not any(ps.eligible(e, 5) for e in entries)
    store.configured = False
    with pytest.raises(ValueError):
        ps.qa_root(store)


def sample(tmp_path):
    folder = tmp_path / "dense"
    name = "pg/s01.npz"
    path = folder / name
    path.parent.mkdir(parents=True)
    values = dict(offset=np.arange(5), values=np.ones((2, 4)), label="field")
    save_arrays(path, **values)
    index = {name: digest(path)}
    save_json(folder / "files.json", index)
    return folder, path, name, values, index


def test_trim_and_exact_restore(tmp_path):
    folder, path, name, values, index = sample(tmp_path)
    data = path.read_bytes()
    assert cache.encoded(values, index[name]) == data
    cache.trim(folder, index, [name])
    assert not path.exists()
    with pytest.raises(ValueError, match="SHA-256"):
        cache.restore(path, index[name], lambda: dict(values, label="x"))
    assert not path.exists()
    cache.restore(path, index[name], lambda: values)
    assert path.read_bytes() == data
    with pytest.raises(ValueError):
        cache.restore(path, index[name], lambda: values)


def test_never_retire_changed_or_linked_data(tmp_path, monkeypatch):
    folder, path, name, values, index = sample(tmp_path)
    original = Path.lstat

    def two_links(p):
        s = original(p)
        return SimpleNamespace(st_mode=s.st_mode, st_nlink=2) if p == path else s

    with monkeypatch.context() as m:
        m.setattr(Path, "lstat", two_links)
        with pytest.raises(ValueError, match="changed derivative"):
            cache.trim(folder, index, [name])
    assert digest(path) == index[name]
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed derivative"):
        cache.trim(folder, index, [name])
    assert path.read_bytes() == b"changed"
    assert not (folder / "trimmed.json").exists()
    with pytest.raises(ValueError):
        cache.trim(tmp_path / "native", index, [name])


def test_no_restore_without_receipt_or_with_changed_manifest(tmp_path):
    folder, path, name, values, index = sample(tmp_path)
    path.unlink()
    with pytest.raises(ValueError, match="untracked"):
        cache.restore(path, index[name], lambda: values)
    save_json(folder / "trimmed.json", dict(cache.receipt(folder), files=index))
    save_json(folder / "files.json", {})
    with pytest.raises(ValueError, match="different derivative manifest"):
        cache.restore(path, index[name], lambda: values)


def test_limit_preserves_previous_result_on_overflow(tmp_path):
    folder, path, name, values, index = sample(tmp_path)
    args = SimpleNamespace(out=folder, max_new_npz_gib=0.0)
    with ps.experiment(args):
        save_arrays(path, **values)
        assert digest(path) == index[name]
        with pytest.raises(RuntimeError, match="growth limit"):
            save_arrays(path, **dict(values, label="too large"))
        with pytest.raises(RuntimeError, match="growth limit"):
            save_arrays(path.with_name("new.npz"), values=np.ones(10))
    assert not list(folder.rglob("*.partial"))
    assert digest(path) == index[name]
    assert not ps.pool_budget()


def test_publication_uses_one_limit_across_parallel_writers(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    f = tmp_path / "template.npz"
    v = np.arange(1000)
    save_arrays(f, x=v)
    cap = f.stat().st_size

    def one(i):
        try:
            save_arrays(tmp_path / f"job{i}.npz", x=v)
            return True
        except RuntimeError:
            return False

    with ps.experiment(SimpleNamespace(out=tmp_path, max_new_npz_gib=cap / ps.GIB)):
        with ThreadPoolExecutor(4) as pool:
            assert sum(pool.map(one, range(5))) == 1
    assert len(list(tmp_path.glob("job*.npz"))) == 1
    assert not list(tmp_path.glob("*.partial"))


def test_budget_shared_across_workers(tmp_path):
    from concurrent.futures import ProcessPoolExecutor

    f = tmp_path / "a.npz"
    data = np.arange(512)
    save_arrays(f, data=data)
    with ps.experiment(SimpleNamespace(out=tmp_path, max_new_npz_gib=f.stat().st_size / ps.GIB)):
        with ProcessPoolExecutor(max_workers=1, **ps.pool_budget()) as pool:
            pool.submit(save_arrays, tmp_path / "child.npz", data=data).result()
        with pytest.raises(RuntimeError, match="growth limit"):
            save_arrays(tmp_path / "parent.npz", data=data)
    assert digest(tmp_path / "child.npz") == digest(f)


@pytest.mark.skipif(os.name != "nt", reason="NTFS file compression")
def test_inheritance_and_compression_preserve_payload(tmp_path):
    folder = tmp_path / "run"
    folder.mkdir()
    path = folder / "snapshot.npz"
    path.write_bytes(b"x" * ps.MIB)
    sha = digest(path)
    entry = next(ps.inventory(tmp_path))
    try:
        ps.inherit(tmp_path)
        if not entry.compressed:
            result = ps.pack_one(tmp_path, entry)
            assert result["sha256"] == sha and result["after"] < result["before"]
    except OSError as exc:
        if exc.winerror in (1, 50):
            pytest.skip("file compression unavailable on temporary volume")
        raise
    assert digest(path) == sha and ps.inherit(tmp_path) == 0
    new = folder / "later.npz"
    save_arrays(new, q=np.zeros(5))
    assert new.stat().st_file_attributes & ps.stat.FILE_ATTRIBUTE_COMPRESSED


@pytest.mark.parametrize(
    "name",
    ["../s01.npz", ".git/objects.npz", r".git\logs.npz", "nested/p/s.npz", "p/../s.npz", "s.npz", "p/x.csv"],
)
def test_reject_invalid_derivative_name(tmp_path, name):
    assert not cache.valid_key(tmp_path, name)


@pytest.mark.parametrize("shared", [False, True])
def test_line_stage_regenerates_retired_derivatives_on_demand(tmp_path, monkeypatch, shared):
    lr = cache.lr
    root = tmp_path / "shared" if shared else tmp_path
    folder, path, name, values, index = sample(root)
    clock = np.arange(3)
    for direction in ("heads", "native"):
        x = tmp_path / direction / name
        x.parent.mkdir(parents=True, exist_ok=True)
        save_arrays(x, clock=clock, source="cam")
        if direction == "heads":
            save_json(tmp_path / direction / "files.json", {name: digest(x)})
        else:
            save_json(tmp_path / direction / "sources.json", {name: dict(sha=digest(x))})
    cache.trim(folder, index, [name])
    item = ("pg", "s01", "mount", False, {}, None, SimpleNamespace(pts=clock), "cam")
    monkeypatch.setattr(lr.cv, "items", lambda *args: [item])
    monkeypatch.setattr(lr, "derivative_values", lambda *args, **kwargs: values)
    monkeypatch.setattr(lr, "different_camera", lambda *args: values)

    def run():
        if shared:
            return lr.shared_derivatives(None, None, {}, tmp_path, 1)
        return lr.derivatives([tmp_path], dict(metric="metric"), None, tmp_path, 1, native=True)

    assert run() == index and digest(path) == index[name]
    path.write_bytes(b"damaged")
    with pytest.raises(ValueError):
        run()
    assert path.read_bytes() == b"damaged"
