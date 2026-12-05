"""Both complete replay entry points use the archived absolute body scale once."""
import ast
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from calibration.program_tracking.body_tracking.rebuild_body_geometry import CompactBody
from rinkspace.viewer3d.prepare import FullSurface
from test_compact_body_performance import synthetic_model
from test_scoped_checkpoint_layers import proposal_fixture


def test_complete_replay_restores_body_and_surface_scale_without_resizing_skates(tmp_path, monkeypatch):
    monkeypatch.setenv('RINKSPACE_DATA_ROOT', str(tmp_path/'data'))
    from experiments.skate_video_v1 import programme_motion_followup as replay
    from events.ankara_2026.programmes.okada_mei_sp.tools.identity_refit import shared_stature

    model_path = tmp_path/'compact_smplx.npz'
    synthetic_model(model_path)
    beta = np.zeros(10)
    body = CompactBody(model_path, beta, 1.13)
    surface = FullSurface.__new__(FullSurface)
    surface.body = body
    surface.shaped, surface.posedirs, surface.weights = body.shaped, body.posedirs, body.W
    surface.packet = dict(shared_betas=beta.copy(), body_scale=np.array(body.scale))
    surface._sample_double_cache = None
    local = np.broadcast_to(np.eye(3), (1, 21, 3, 3))
    _, initial_joints, _, initial_frames = body.forward_rotations(local, with_frames=True)
    sample_ids = np.array([1, 7, 12])
    initial_surface = surface.sample_vertices(initial_joints, initial_frames, sample_ids, double_precision=True)
    binding = SimpleNamespace(surface=surface, sample_ids=sample_ids, x=np.zeros(17),
                              R0=np.broadcast_to(np.eye(3), (2, 3, 3)).copy(), t0=np.full((2, 3), .02))
    shoes_before = binding.R0.copy(), binding.t0.copy()
    problem, packet = proposal_fixture('axial')
    ref = SimpleNamespace(root=tmp_path, body=body, binding=binding, hand_curves=None, face_curves=None,
                          continuous_skate_mount=None,
                          p=dict(shared_betas=beta.copy(), body_scale=np.array(body.scale)),
                          fixed_checkpoint_identity=problem.reference.fixed_checkpoint_identity)
    packet['fitted_programme_body_scale'] = np.array(.91)
    parameter = tmp_path/'candidate.npz'
    np.savez(parameter, **packet)
    monkeypatch.setattr(replay, 'load_reference', lambda *args: (ref, None, {}, {}, None))
    applied = []
    apply = shared_stature.apply_body_scale

    def recorded(ref, scale):
        applied.append(float(scale))
        apply(ref, scale)

    monkeypatch.setattr(shared_stature, 'apply_body_scale', recorded)
    restored, *_ = replay.bind(tmp_path, tmp_path/'evidence.json', parameter)
    assert restored.body.scale == float(restored.p['body_scale']) == .91
    assert restored.binding.surface.body is restored.body
    assert float(restored.binding.surface.packet['body_scale']) == .91
    np.testing.assert_allclose(restored.binding.neutral_native, initial_joints*(.91/1.13), rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(restored.binding.neutral_samples, initial_surface*(.91/1.13), rtol=1e-13, atol=1e-14)
    np.testing.assert_array_equal(restored.binding.R0, shoes_before[0])
    np.testing.assert_array_equal(restored.binding.t0, shoes_before[1])
    np.testing.assert_array_equal(restored.at([0., 1., 2.])['P'], np.zeros((3, 3)))
    assert applied == [.91]
