"""Content identities for replayed programme deliveries, never fitted states.

Keep the input list aligned with trajectory_backend.load_reference and the
playback exporter. Code is deliberately fingerprinted by bounded source trees:
lazy imports must invalidate a replay even before their first execution. No
runtime output directory or large Data tree is scanned.
"""
import hashlib
import json
from pathlib import Path
import sys
from zipfile import BadZipFile

import numpy as np
import scipy


PROJECT = Path(__file__).resolve().parents[6]
CODE_ROOTS = (
    'calibration', 'experiments/skate_video_v1', 'src/rinkspace',
    'native', 'native_experiments',
    'events/ankara_2026/programmes/okada_mei_sp/tools/identity_refit',
)
CODE_SUFFIXES = {'.py', '.pyi', '.c', '.cpp', '.h', '.hpp', '.cu', '.cuh'}
PREPARED_REQUIRED = (
    'input.npz', 'initial.npz', 'observations.npz', 'compact_smplx.npz',
    'model_identity.json', 'export_source.npz',
)
PREPARED_OPTIONAL = (
    'absolute_seed_state.npz', 'fixed_binding.npz', 'grasp_relations.json',
    'palm_grip_geometry.json', 'static_camera.npz', 'camera_context.json',
)
IDENTITY_JSON = 'replay_identity_json'
IDENTITY_SHA = 'replay_identity_sha256'


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def encoded(identity):
    return json.dumps(identity, sort_keys=True, separators=(',', ':'), allow_nan=False)


def identity_digest(identity):
    return hashlib.sha256(encoded(identity).encode('utf8')).hexdigest()


def file_identity(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=digest(path))


def implementation_identity():
    files = {}
    for relative in CODE_ROOTS:
        root = PROJECT / relative
        if not root.is_dir():
            raise FileNotFoundError(root)
        for path in sorted(root.rglob('*')):
            if path.is_file() and path.suffix in CODE_SUFFIXES:
                files[path.relative_to(PROJECT).as_posix()] = digest(path)
    return dict(files=files, python=sys.version, numpy=np.__version__, scipy=scipy.__version__)


def prepared_files(prepared):
    prepared = Path(prepared)
    files = {name: file_identity(prepared / name) for name in PREPARED_REQUIRED}
    for name in PREPARED_OPTIONAL:
        path = prepared / name
        files[name] = file_identity(path) if path.exists() else None
    model = json.loads((prepared / 'model_identity.json').read_text(encoding='utf8'))
    files['body_model'] = file_identity(model['path'])
    return files


def export_inputs(prepared, output, registration, ledger):
    """Snapshot inputs before bind; repeat before publishing to detect changes."""
    prepared, output = Path(prepared), Path(output)
    files = prepared_files(prepared)
    for name, path in (
        ('candidate', output / 'candidate.npz'), ('source', output / 'source.json'),
        ('registration', registration), ('observation_ledger', ledger),
    ):
        files[name] = file_identity(path)
    modes = output / 'modes.npz'
    files['modes'] = file_identity(modes) if modes.exists() else None
    return dict(schema='rinkspace.okada-programme-export-inputs.v1',
                files=files, implementation=implementation_identity())


def camera_identity(info):
    """Hash actual registered files, including the loaded native library.

    A filename or a historical recorded SHA alone is not cache evidence.
    Repeated per-shot references to the same file are read only once.
    """
    files = {}

    def add(path, expected=None):
        path = str(Path(path).resolve())
        if path not in files:
            files[path] = digest(path)
        if expected is not None and files[path] != expected:
            raise ValueError('Replay camera dependency changed: ' + path)

    def visit(value):
        if isinstance(value, dict):
            for field, checksum in (
                ('path', 'sha256'), ('state_path', 'state_sha256'),
                ('native_library', 'native_library_sha256'), ('record', 'registration_sha256'),
            ):
                if isinstance(value.get(field), str):
                    add(value[field], value.get(checksum))
            for child in value.values():
                visit(child)
        elif isinstance(value, (tuple, list)):
            for child in value:
                visit(child)

    visit(info)
    return dict(binding=json.loads(encoded(info)), files=files)


def export_identity(inputs, camera_info):
    return dict(schema='rinkspace.okada-programme-export-cache.v1',
                inputs=inputs, camera=camera_identity(camera_info))


def identity_fields(identity):
    return {IDENTITY_JSON: np.array(encoded(identity)),
            IDENTITY_SHA: np.array(identity_digest(identity))}


def matches_archive(path, identity):
    """Legacy, malformed and damaged archives are cache misses, not evidence."""
    try:
        with np.load(path, allow_pickle=False) as saved:
            text, checksum = saved[IDENTITY_JSON], saved[IDENTITY_SHA]
            return (text.shape == checksum.shape == () and
                    str(checksum) == identity_digest(identity) and
                    json.loads(str(text)) == identity)
    except (OSError, ValueError, KeyError, BadZipFile, EOFError):
        return False


FRAME_FIELDS = ('pts', 'boot', 'steel', 'missed_boot', 'missed_steel', 'body_iou')
ENCODER = dict(codec='libx264', rate=50, width=1920, height=1080, pix_fmt='yuv420p',
               options={'crf': '17', 'preset': 'veryfast', 'threads': '2'})


def render_identity(folder, prepared, camera, source, dependencies, runtime):
    from rinkspace.domain.scene_assets import scene_content_identity

    files = prepared_files(prepared)
    files.update((name, file_identity(path)) for name, path in dependencies.items())
    files['original'] = file_identity(source['path'])
    if files['original']['sha256'] != source['sha256']:
        raise ValueError('Original video differs from its registered SHA256')
    structure = Path(camera['scene_binding']['structure']['path'])
    scene = scene_content_identity(json.loads(structure.read_text('utf8')), structure)
    return dict(schema='rinkspace.okada-native-render.v1', files=files, camera=camera_identity(camera),
                candidate=digest(folder / 'candidate.npz'), source=digest(folder / 'source.json'),
                modes=digest(folder / 'modes.npz'), scene=scene, implementation=implementation_identity(),
                runtime=runtime, encoder=ENCODER)


def chunk_directory(folder, identity):
    return folder / ('native_nodes_' + identity_digest(identity))


def measurement_digest(rows):
    h = hashlib.sha256()
    for key in FRAME_FIELDS:
        a = np.ascontiguousarray(rows[key])
        h.update(encoded([key, a.dtype.str, a.shape]).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def chunk_rows(movie, stamps, render_key, check_video):
    with np.load(movie.with_suffix('.npz'), allow_pickle=False) as proof:
        if str(proof['render_sha256']) != render_key or str(proof['movie_sha256']) != digest(movie):
            raise ValueError('Render segment identity mismatch')
        rows = {k: proof[k] for k in FRAME_FIELDS}
        if str(proof['measurements_sha256']) != measurement_digest(rows):
            raise ValueError('Render segment measurements changed')
    np.testing.assert_array_equal(rows['pts'], stamps)
    for key in FRAME_FIELDS[1:]:
        shape = (len(stamps),) if key == 'body_iou' else (len(stamps), 2)
        if rows[key].shape != shape:
            raise ValueError('Incomplete raster measurements')
    check_video(movie, stamps)
    return rows
