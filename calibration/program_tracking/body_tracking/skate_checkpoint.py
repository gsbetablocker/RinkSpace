"""Fixed saved-candidate identity checks; never infer identity from neighbours."""
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from .rebuild_prepare import digest
from .skate_binding import TEMPLATE_VERSION, BINDING_VERSION


IDENTITY_FIELDS = (
    'base_skate_parameters_json', 'R_FB_initial', 't_FB_initial_solver',
    'template_version', 'binding_version', 'parent_hand_parameters_sha256',
    'parent_timing_parameters_sha256', 'camera_binding_json',
)
# Locations and request/override notes are provenance, not model identity.
CAMERA_LOCATION_FIELDS = {
    'record', 'state_path', 'native_library', 'requested_native_library',
    'recorded_native_library', 'native_library_override', 'prepared',
}

# These locations were constants in the original three-post mesh. Historical
# packets therefore encode these exact values by omission. Keep this mapping
# independent of future template defaults and preserve every other field.
LEGACY_HOLDER_GEOMETRY = {
    'rear_post_upper_fraction': .14, 'rear_post_lower_fraction': .14,
    'front_post_upper_fraction': .70, 'front_post_lower_fraction': .70,
    'front_nose_post_upper_fraction': .92, 'front_nose_post_lower_fraction': .92,
    'rear_brace_upper_fraction': .14, 'rear_brace_lower_fraction': .29,
    'rear_brace_width_fraction': 0., 'fore_brace_upper_fraction': .65,
    'fore_brace_lower_fraction': .55, 'fore_brace_width_fraction': 0.,
    'heel_block_front_fraction': .28,
}


def validate_curve_only_checkpoint(saved):
    """Reject fitted layers that the spline-only solve/export paths cannot replay.

    The v3/v4 axial/detail state belongs to AbsoluteMotionCurve and is supported.
    A complete programme can additionally contain a continuous skate mount,
    fitted hand motion and geometry overrides. Loading only its base controls
    would silently change the saved athlete even when seed + x agrees exactly.
    Full programme readers apply those layers and do not use this validator.
    """
    fields = sorted(key for key in saved if key.startswith('csk_') or
                    key in ('fitted_hand_pose_seconds', 'fitted_hand_pose_rotvec',
                            'fitted_programme_body_scale', 'fitted_upper_height_log', 'rigid_upper_shape'))
    if fields:
        raise ValueError('Composite programme checkpoint is not supported by this curve-only solver/export; '
                         'its fitted motion/geometry layers would be lost: ' + ', '.join(fields) +
                         '. Use the complete programme replay; continuing the fit requires full-state '
                         'replay, derivatives and checkpoint round-trip support.')


def checkpoint_identity(binding, project, camera_info):
    programme = Path(project)/'events/ankara_2026/programmes/okada_mei_sp'
    dependency=getattr(getattr(binding,'reference',None),'identity_dependencies',None)
    fixed = {}
    if hasattr(binding, 'fixed_upper_height_log'):
        fixed['fixed_boot_geometry_json'] = np.array(json.dumps(dict(
            upper_height_log=binding.fixed_upper_height_log,
            respect_open_collar=bool(getattr(binding, 'respect_open_collar', False)),
            fixed_skate_mount=bool(getattr(binding, 'fixed_skate_mount', False))), sort_keys=True))
    return dict(
        base_skate_parameters_json=np.array(json.dumps(asdict(binding.base_parameters))),
        R_FB_initial=np.asarray(binding.R0).copy(),
        t_FB_initial_solver=np.asarray(binding.t0).copy(),
        template_version=np.array(TEMPLATE_VERSION), binding_version=np.array(BINDING_VERSION),
        parent_hand_parameters_sha256=np.array(digest(programme/'opening_hand_1103.npz')if dependency is None else dependency['hand_sha256']),
        parent_timing_parameters_sha256=np.array(digest(programme/'opening_timing_1103.npz')if dependency is None else dependency['timing_sha256']),
        camera_binding_json=np.array(json.dumps(camera_info, sort_keys=True)), **fixed,
    )


def _json(value):
    scalar = np.asarray(value)
    if scalar.shape != ():
        raise ValueError('Expected scalar JSON identity')
    return json.loads(str(scalar))


def validate_checkpoint_identity(saved, expected=None):
    """Require recorded fixed fields; compare content exactly, ignoring paths.

    With no expected identity this is only an early completeness check. A bare
    legacy packet is rejected: directory adjacency, a kernel digest or the
    current model alone cannot authenticate its missing fixed inputs.
    """
    missing = [key for key in IDENTITY_FIELDS if key not in saved]
    if missing:
        raise ValueError('Checkpoint fixed identity missing fields: '+', '.join(missing)+
            '; no checksum-bound fixed identity supplied; neighbouring sidecars are not proof')
    if expected is None:
        return
    mismatched = []
    fields = IDENTITY_FIELDS + (('fixed_boot_geometry_json',) if
        'fixed_boot_geometry_json' in saved or 'fixed_boot_geometry_json' in expected else ())
    for key in fields:
        if key not in saved or key not in expected:
            mismatched.append(key)
            continue
        a, b = saved[key], expected[key]
        try:
            if key.endswith('_json'):
                left, right = _json(a), _json(b)
                if key == 'base_skate_parameters_json':
                    left = {**LEGACY_HOLDER_GEOMETRY, **left}
                    right = {**LEGACY_HOLDER_GEOMETRY, **right}
                if key == 'camera_binding_json':
                    def content(value):
                        if isinstance(value,dict):return {k:content(v) for k,v in value.items() if k not in CAMERA_LOCATION_FIELDS}
                        if isinstance(value,list):return [content(v) for v in value]
                        return value
                    left,right=content(left),content(right)
                equal = left == right
            elif key in ('R_FB_initial', 't_FB_initial_solver'):
                left, right = np.asarray(a), np.asarray(b)
                equal = (left.dtype == right.dtype and left.shape == right.shape and
                         np.isfinite(left).all() and left.tobytes() == right.tobytes())
            else:
                equal = np.asarray(a).shape == () and str(np.asarray(a)) == str(np.asarray(b))
        except (TypeError, ValueError, AttributeError):
            equal = False
        if not equal:
            mismatched.append(key)
    if mismatched:
        raise ValueError('Checkpoint fixed identity mismatch: '+', '.join(mismatched))
