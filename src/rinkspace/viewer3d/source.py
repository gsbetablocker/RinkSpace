"""Read-only source images and saved support evidence on the native clock."""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import json
import numpy as np


def native_pts(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError('Source PTS must be an integer')
    return int(value)


class SourceVideo:
    """Decode the exact source timestamp; never substitute a nearby frame/FPS."""
    def __init__(self, path, time_base):
        import av
        self.path = Path(path)
        self.time_base = Fraction(*time_base)
        self.container = av.open(str(self.path))
        self.stream = self.container.streams.video[0]
        self._frames = None
        self._last_pts = None
        self._image = None

    def read(self, pts):
        pts = native_pts(pts)
        if pts == self._last_pts:
            return self._image
        target = pts * self.time_base
        # Sequential playback reuses the decoder, while scrubbing seeks to an
        # earlier keyframe in the stream's own integer time base.
        if self._frames is None or self._last_pts is None or not 0 < (pts-self._last_pts)*self.time_base < 1:
            self.container.seek(int(target / self.stream.time_base), stream=self.stream, backward=True)
            self._frames = self.container.decode(self.stream)
        for frame in self._frames:
            if frame.pts is None:
                continue
            actual = int(frame.pts) * frame.time_base
            if actual < target:
                continue
            if actual != target:
                self._frames = None
                raise ValueError(f'No exact source frame for PTS {pts}; next source time is {actual}')
            self._image = frame.to_ndarray(format='rgb24')
            self._last_pts = pts
            return self._image
        self._frames = None
        raise ValueError(f'No exact source frame for PTS {pts}')

    def close(self):
        self.container.close()


def read_body_overlay(path, pts):
    """Load only the saved source rows and model pixels for this variant."""
    extra = {}
    with np.load(path, allow_pickle=False) as result:
        np.testing.assert_array_equal(result['source_pts'], pts)
        uv = result['source_uv_native']
        use = result['source_observation_objective_use']
        model_ids = result['source_body_model_joint_ids']
        projected = result['COCO_uv']
        ledger = str(result['source_observation_ledger_sha256'])
        if 'source_q16' in result:
            extra = {name: result[name] for name in ('source_q16','blade_uv','other_frame','other_uv',
                     'other_COCO','other_use','other_blade','other_shot','other_weight','other_q16')}
            index = extra['other_frame']
            if (index.ndim != 1 or index.dtype.kind not in 'iu'
                    or np.any((index < 0) | (index >= len(pts)))):
                raise ValueError('Invalid secondary exposure frames')
            for key, dims in [('source_q16',(len(pts),16)),('other_q16',(len(index),16)),
                              ('other_uv',(len(index),17,2)),('other_COCO',(len(index),17,2)),
                              ('other_use',(len(index),17)),('other_weight',(len(index),)),
                              ('other_shot',(len(index),))]:
                if extra[key].shape != dims:
                    raise ValueError('Invalid layered projection: '+key)
            blade = extra['blade_uv']
            if (blade.ndim != 5 or blade.shape[:3] != (len(pts),2,2) or blade.shape[-1] != 2
                    or extra['other_blade'].shape != (len(index), *blade.shape[1:])):
                raise ValueError('Invalid projected dual edges')
            if (not np.isfinite(extra['source_q16']).all() or not np.isfinite(extra['other_q16']).all()
                    or not np.isfinite(extra['other_uv'][extra['other_use']]).all()):
                raise ValueError('Invalid layered camera or observation')
    shape = (len(pts), 17)
    if (use.dtype.kind != 'b' or use.shape != shape or uv.shape != (*shape, 2)
            or projected.shape != uv.shape or not np.isfinite(uv[use]).all()
            or model_ids.shape != shape or model_ids.dtype.kind not in 'iu'
            or np.any((model_ids < 0) | (model_ids >= 17))):
        raise ValueError('Saved body overlay does not match its actual source ledger')
    return dict(uv=uv, use=use, model_ids=model_ids, projected=projected, ledger_sha256=ledger, **extra)


def body_overlay_primitives(overlay, frame, *, show_model):
    """Draw each registered layer in its own sensor coordinates through a dissolve."""
    parts = _body_primitives(overlay, frame, show_model=show_model)
    if 'other_frame' in overlay:
        for i in np.flatnonzero(overlay['other_frame'] == frame):
            other = dict(uv=overlay['other_uv'], use=overlay['other_use'], projected=overlay['other_COCO'],
                         model_ids=np.broadcast_to(np.arange(17),overlay['other_use'].shape),
                         blade_uv=overlay['other_blade'])
            for item in _body_primitives(other, i, show_model=show_model):
                item['color'] = (*item['color'][:3], .52)
                item['secondary_shot'] = str(overlay['other_shot'][i])
                parts.append(item)
    return parts


def _body_primitives(overlay, frame, *, show_model):
    from .blade_review import COCO_EDGES

    use, uv = overlay['use'][frame], overlay['uv'][frame]
    model_ids = overlay['model_ids'][frame]
    parts = []
    for j in np.flatnonzero(use):
        model_joint = int(model_ids[j])
        color = ((.18, .85, 1., 1.) if model_joint % 2 else (1., .62, .21, 1.)) if model_joint else (.9, .9, .9, 1.)
        parts.append(dict(kind='point', points=uv[j:j+1], color=color,
                          evidence_kind='actual_body_observation', source_slot=int(j), model_joint=model_joint))
    if show_model:
        points = overlay['projected'][frame]
        for a, b in COCO_EDGES:
            if np.isfinite(points[[a, b]]).all():
                parts.append(dict(kind='line', points=points[[a, b]], color=(.72, .3, 1., 1.), width=2.,
                                  evidence_kind='model_body_projection', model_joint_indices=(a, b)))
        if 'blade_uv' in overlay:
            for side, edges in enumerate(overlay['blade_uv'][frame]):
                for edge, xy in enumerate(edges):
                    if np.isfinite(xy).all():
                        parts.append(dict(kind='line', points=xy, color=(1., .25, .56, 1.), width=1.7,
                                          evidence_kind='model_edge_projection', side=side, edge=edge))
    return parts


class SupportObservations:
    """Keep source roles/foot associations; do not propagate across exposures."""
    def __init__(self, path, time_base, *, shot=None):
        self.document = json.loads(Path(path).read_text(encoding='utf8'))
        if tuple(self.document['time_base']) != tuple(time_base):
            raise ValueError('Support observation time base differs from player source')
        if shot is not None and self.document.get('shot_id') != shot:
            raise ValueError('Support observation shot differs from player source')
        self.by_pts = {}
        for row in self.document['observations']:
            # Historical disabled rows remain archived, but are not current source observations.
            if row.get('optimization_enabled') is False:continue
            pts = native_pts(row['pts'])
            for key in ('source_id','shot_id'):
                if row.get(key,self.document.get(key)) != self.document.get(key):
                    raise ValueError('Support row '+key+' differs from source document')
            if tuple(row.get('time_base', time_base)) != tuple(time_base):
                raise ValueError('Support row time base differs from player source')
            if row['role'] not in ('fit', 'review') or row.get('foot') not in (None, 0, 1):
                raise ValueError('Invalid source region role/foot')
            region_outline(row)  # Validate source pixels once, without fitting.
            self.by_pts.setdefault(pts, []).append(row)

    def at(self, pts):
        return self.by_pts.get(native_pts(pts), [])


def region_outline(row, samples=64):
    center = np.asarray(row['centre_uv'], float)
    shape = np.asarray(row['region_shape_px2'], float)
    if center.shape != (2,) or shape.shape != (2, 2) or not np.isfinite(center).all() or not np.isfinite(shape).all() or not np.allclose(shape, shape.T, rtol=0, atol=1e-12):
        raise ValueError('Invalid source region ellipse')
    root = np.linalg.cholesky(shape)
    theta = np.linspace(0, 2*np.pi, samples+1)
    return center + np.column_stack([np.cos(theta), np.sin(theta)]) @ root.T


def source_value(state, key, frame, foot=None):
    """Missing saved fields remain unknown, independently of geometry labels."""
    if key not in state:
        return 'unknown'
    value = np.asarray(state[key])[frame]
    if foot is not None and np.ndim(value):
        value = value[foot]
    return value.item() if np.ndim(value) == 0 else value


def observation_used(state, row, frame):
    if row['role'] == 'review' or row.get('optimization_enabled') is False:
        return False
    if row.get('foot') not in (0, 1):
        return 'unknown'
    return source_value(state, 'support_image_in_optimization', frame, row['foot'])


def load_world_regions(path):
    """Optional already saved nominal-plane ranges, in display world metres."""
    document = json.loads(Path(path).read_text(encoding='utf8'))
    rows = document['rows']
    for row in rows:
        native_pts(row['pts'])
        points = np.asarray(row['world_polyline_m'], float)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3 or not np.isfinite(points).all():
            raise ValueError('Invalid conditional world region')
        if row['role'] not in ('fit', 'review') or row.get('foot') not in (None, 0, 1):
            raise ValueError('Invalid conditional world region role/foot')
    return rows
