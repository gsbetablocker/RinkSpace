"""Zero-iteration restart of the complete absolute v4 programme state.

VECTOR records the historical chart and its decoded body / relative-shoe controls.
FIXED_MOTION is composed by the same full programme reader on every evaluation.
CONTEXT retains the seed, fixed identities, prior, finite objective and AL state.
This entry point has no optimizer, and exposes no differentiable update directions.
"""
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

import numpy as np

from .absolute_motion_state import curve_from_packet
from .sequence_skate_state import SequenceState, shoe_curve_from_packet
from .rebuild_prepare import digest

VECTOR = frozenset("""
x body_parameter_count absolute_position_controls absolute_rotation_controls
relative_skate_rotation_controls relative_skate_parameter_offset
relative_skate_parameter_count
""".split())

FIXED_MOTION = frozenset("""
fitted_programme_body_scale fitted_upper_height_log axial_bone_chains axial_bone_axes
axial_bone_angle_controls detail_joints detail_seconds detail_vectors rigid_upper_shape
fitted_hand_pose_seconds fitted_hand_pose_rotvec csk_seconds csk_sample_times csk_support
csk_affected csk_pole csk_origin csk_rotation csk_bones csk_anchor csk_mount csk_ratio
csk_pose_ids csk_pose_quat csk_leg_frame_quat csk_previous_pole
csk_leg_fit_weight csk_axial_weight csk_jump_offsets csk_jump_seconds csk_jump_position_m
csk_jump_delta_quat csk_jump_absolute_quat csk_jump_absolute_quat_d1 csk_exit_seconds
csk_exit_offsets csk_exit_quat csk_exit_quat_d1 csk_exit_joints csk_anatomy_controls
csk_anatomy_bones csk_pelvis_seconds csk_pelvis_offset_m csk_arm_seconds csk_arm_quaternion
csk_arm_quaternion_d1
""".split())

CONTEXT = frozenset("""
base_skate_parameters_json R_FB_initial t_FB_initial_solver template_version binding_version
parent_hand_parameters_sha256 parent_timing_parameters_sha256 camera_binding_json
fixed_boot_geometry_json base_layer_count source_motion_objective_json source_evidence_sha256
prepared_input_sha256 prepared_observations_sha256 source_motion_parent_sha256
whole_skate_match_frames whole_skate_match_feet whole_skate_match_vertices
whole_skate_match_fraction whole_skate_match_target whole_skate_match_normal
whole_skate_match_sha256 kernel_manifest_sha256 knots active seconds physics_times multiplier
penalty state_kind collar_constraints_enabled ice_mode ice_is_delivery_gate al_row_scope
ice_soft_policy_json state_schema_version absolute_rotation_log_chart
absolute_rotation_edge_reference_quaternion absolute_knots absolute_seed_position_controls
absolute_seed_rotation_controls absolute_parameter_coordinates
no_inherited_high_frequency_curve relative_skate_schema relative_skate_knots
relative_skate_seed_rotation_controls relative_skate_pivot relative_skate_coordinates
sequence_state_scope_seconds sequence_contact_modes sequence_contact_status
sequence_contact_mode_names sequence_contact_association_json continuous_source_refine_json
visible_source_selection_json final_visible_selection_json source_visibility_patch_json
source_upper_merge_json source_lift_cuff_merge_json source_reviewed_selection_json
source_late_turn_retained_json final_source_points_sha256 camera_root_transfer_json
programme_double_support_json joint_source_fit_json visible_rail_fit_json
body_rotation_fit_json axial_steel_fit_json
""".split())


def validate_composite(packet):
    fields = set(packet)
    expected = VECTOR | FIXED_MOTION | CONTEXT
    if fields != expected:
        raise ValueError(f'Unsupported composite field set: missing={sorted(expected-fields)}, '
                         f'unknown={sorted(fields-expected)}')
    ref = SimpleNamespace(absolute_curve=curve_from_packet(packet, seed=True),
                          relative_skate_curve=shoe_curve_from_packet(packet, seed=True))
    state = SequenceState(ref, packet['seconds'])
    x = packet['x']
    if (x.shape != (17+state.size,) or int(packet['body_parameter_count']) != state.body_size
            or int(packet['relative_skate_parameter_offset']) != 17+state.body_size
            or int(packet['relative_skate_parameter_count']) != state.shoe_size):
        raise ValueError('Composite vector does not match the archived chart')
    body = state.current_curve(x[17:])
    shoe = state.shoe_current_curve(x[17:])
    np.testing.assert_allclose(body.position_controls, packet['absolute_position_controls'],rtol=0,atol=2e-12)
    np.testing.assert_allclose(body.rotation_controls, packet['absolute_rotation_controls'],rtol=0,atol=2e-11)
    np.testing.assert_allclose(shoe.rotation_controls, packet['relative_skate_rotation_controls'],rtol=0,atol=2e-11)


def require_same_state(original, restored):
    if set(original) != set(restored):
        raise ValueError('Composite state fields differ')
    for key, value in original.items():
        item = restored[key]
        if item.dtype != value.dtype or item.shape != value.shape or item.tobytes() != value.tobytes():
            raise ValueError('Zero-step state changed: ' + key)


def resume_zero(prepared, evidence, checkpoint, destination):
    """Bind and serialize the registered complete motion into a fresh checkpoint."""
    from experiments.skate_video_v1.programme_motion_followup import bind
    prepared,evidence,checkpoint,destination = map(Path,(prepared,evidence,checkpoint,destination))
    if destination.exists():
        raise FileExistsError(destination)
    before = digest(checkpoint)
    _, _, _, _, packet = bind(prepared,evidence,checkpoint)
    validate_composite(packet)
    if (digest(evidence) != str(packet['source_evidence_sha256'])
            or digest(prepared/'input.npz') != str(packet['prepared_input_sha256'])):
        raise ValueError('Composite checkpoint source or prepared input differs')
    with NamedTemporaryFile(dir=destination.parent,suffix='.npz',delete=False) as f:
        pending = Path(f.name)
    try:
        np.savez_compressed(pending, **packet)
        ref,cam,_,_,restored = bind(prepared,evidence,pending)
        require_same_state(packet,restored)
        if digest(checkpoint) != before:
            raise ValueError('Composite checkpoint changed during restart')
        # Exclusive publication keeps another writer's completed checkpoint.
        import os
        if os.name == "nt":
            pending.rename(destination)
        else:
            os.link(pending,destination)
        return ref,cam
    finally:
        pending.unlink(missing_ok=True)


if __name__ == '__main__':
    from argparse import ArgumentParser
    parser=ArgumentParser(description=__doc__)
    for name in ('prepared','evidence','checkpoint','destination'):
        parser.add_argument(name,type=Path)
    resume_zero(**vars(parser.parse_args()))
