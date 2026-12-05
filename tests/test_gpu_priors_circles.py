"""CUDA/cuDSS verification for native retained-parameter priors and periodic closed circles."""
from __future__ import annotations

import os
import unittest
import numpy as np

from rinkspace.core.native import NativeCore
from rinkspace.core.gpu import (
    ResidentResidualProblem,
    build_parameter_priors,
    build_spline_delta_priors,
    build_spline_smoothness_priors,
    build_spline_value_priors,
    concat_priors,
)


def _base_problem_kwargs():
    return dict(
        board=np.array([0.5, 0.25, 0.1, 0.1, 2.0, 0.02], dtype=np.float64),
        layout=np.array(
            [
                -0.3, 0.3, -0.15, 0.1, 0.03, 0.1, 0.35, 0.67,
                0.4, 0.07, -0.4, -0.4, -0.4, -0.4, 0.35, 0.35, 0.35, 0.35,
                0.0, 0.1, 0.07, -0.25, 0.25, -0.4, 0.4, 0.3, 0.0, 0.1, 0.0,
                0.03, 0.03, 0.03, 0.03, 0.05, 0.07,
            ],
            dtype=np.float64,
        ),
        options=0,
        rig=np.array(
            [
                1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
                0.0, 0.0, 1.0, 1.0, 0.0, 0.0,
                0.0, 0.0, -3.0,
                0.0, 0.0, 0.0,
                0.0, 0.0, 0.0,
                100.0, 1.0, 50.0, 50.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.015,
            ],
            dtype=np.float64,
        ),
        controls=np.c_[
            np.linspace(-0.02, 0.02, 10),
            np.linspace(-0.01, 0.01, 10),
            np.full(10, np.log(100.0)),
        ],
        first_control_time=-0.04,
        control_dt=0.02,
        image_height=101,
    )


@unittest.skipUnless(os.environ.get("RINKSPACE_G4_LIBRARY"), "explicit CUDA/cuDSS library required")
class PriorsAndPeriodicCirclesGPU(unittest.TestCase):
    def setUp(self):
        self.core = NativeCore(os.environ["RINKSPACE_G4_LIBRARY"])

    def test_cpu_cuda_linearize_parity_across_all_prior_kinds(self):
        base = _base_problem_kwargs()
        codes = np.array([100, 101, 102, 103, 405, 405], dtype=np.int32)
        stations = np.array([0.05, 0.25, 0.50, 0.75, 0.15, 0.65], dtype=np.float64)
        times = np.array([0.0, 0.02, 0.04, 0.06, 0.08, 0.10], dtype=np.float64)
        with ResidentResidualProblem(
            self.core, **base, codes=codes, stations=stations, times=times,
            observed=np.zeros((6, 2), dtype=np.float64)
        ) as planted:
            observed = planted.evaluate("cpu")["values"][:, 3:5] + 0.75

        nc = len(base["controls"])
        q_motion = 3 * nc
        # 2 rig columns (lever_y chart=10 -> slot 19, tau chart=26 -> slot 37) + 1 scene column (layout[4] -> scene[10])
        q_total = q_motion + 3
        dirs = np.zeros((nc, 3, q_total), dtype=np.float64)
        for c in range(nc):
            for ch in range(3):
                dirs[c, ch, 3 * c + ch] = 1.0

        rig_dirs = np.zeros((27, q_total), dtype=np.float64)
        rig_dirs[10, q_motion + 0] = 1.0  # lever.y (storage slot 19)
        rig_dirs[26, q_motion + 1] = 1.0  # tau (storage slot 37)

        paths = [
            {"kind": 1, "parameters": [-0.3, -0.15, 0.0, 0.003, 0.0, 2 * np.pi]},
            {"kind": 1, "parameters": [-0.3, -0.15, 0.0, 0.0105, 0.0, 2 * np.pi]},
            {"kind": 1, "parameters": [-0.3, -0.15, 0.0, 0.0201, 0.0, 2 * np.pi]},
            {"kind": 1, "parameters": [-0.3, -0.15, 0.0, 0.03, 0.0, 2 * np.pi]},
            {"kind": 1, "parameters": [0.0, 0.0, 0.0, 0.07, 0.0, 2 * np.pi]},
        ]
        path_codes = np.array([0, 1, 2, 3, 4, 4], dtype=np.int32)
        scene_records = np.array(
            [
                [1, 100, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [1, 101, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [1, 102, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [1, 103, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [1, 405, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            ],
            dtype=np.int32,
        )
        scene_values = np.r_[base["board"], base["layout"]]
        scene_dirs = np.zeros((scene_values.size, q_total), dtype=np.float64)
        scene_dirs[6 + 4, q_motion + 2] = 1.0  # curling outer_radius

        priors = concat_priors(
            build_spline_smoothness_priors(
                n_controls=nc,
                first_control_time=base["first_control_time"],
                control_dt=base["control_dt"],
                shot_intervals=[(0.0, 0.10)],
                accel_sigma=(1.5, 1.2, 0.8),
                jerk_sigma=(10.0, 8.0, 5.0),
                jerk_huber_delta=(1.5, 1.5, 1.5),
            ),
            build_spline_value_priors(
                times=[0.01, 0.07],
                channels=[0, 1],
                values=[0.015, -0.02],
                sigmas=[0.005, 0.005],
                n_controls=nc,
                first_control_time=base["first_control_time"],
                control_dt=base["control_dt"],
                huber_delta=1.2,
            ),
            build_spline_delta_priors(
                times_a=[0.00, 0.04],
                times_b=[0.02, 0.08],
                channels=[0, 2],
                deltas=[0.008, -0.01],
                sigmas=[0.002, 0.003],
                n_controls=nc,
                first_control_time=base["first_control_time"],
                control_dt=base["control_dt"],
                huber_delta=1.0,
            ),
            build_parameter_priors(
                kind=1,
                slots=[19, 37],
                targets=[0.02, 0.014],
                sigmas=[0.01, 0.002],
                huber_delta=0.0,
            ),
            build_parameter_priors(
                kind=2,
                slots=[6 + 4],
                targets=[0.032],
                sigmas=[0.001],
                huber_delta=1.5,
            ),
        )

        with ResidentResidualProblem(
            self.core, **base, codes=path_codes, stations=stations, times=times, observed=observed
        ) as p:
            p.configure_geometry(paths)
            p.configure_camera_parameters(directions=rig_dirs, max_readout=0.04)
            p.configure_scene_parameters(
                values=scene_values,
                records=scene_records,
                data=np.zeros(0, dtype=np.float64),
                directions=scene_dirs,
            )
            p.configure_priors(**priors)
            p.configure_pixel_linearization(
                directions=dirs,
                local_ids=np.arange(6, dtype=np.int32),
                local_scales=np.full(6, 0.01, dtype=np.float64),
            )
            cpu_lin = p.linearize("cpu")
            gpu_lin = p.linearize("cuda")
            for k in ("failed_rows", "whitened_quadratic_cost", "huber_cost", "downweighted_groups"):
                self.assertAlmostEqual(
                    cpu_lin["summary"][k], gpu_lin["summary"][k], places=11, msg=f"mismatch in {k}"
                )
            cb = p.export_blocks("cpu")
            gb = p.export_blocks("cuda")
            np.testing.assert_allclose(gb["shared_H"], cb["shared_H"], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(gb["shared_g"], cb["shared_g"], rtol=1e-12, atol=1e-12)

            # Verify one real LM step predicted_decrease and trial_cost match exact nonlinear objective
            p.configure_solver(
                lower=np.zeros(6),
                upper=np.ones(6),
                device_budget_bytes=p.creation["free_after_alloc_bytes"],
                host_budget_bytes=2**29,
                damping_metric="jacobi",
            )
            step = p.lm_step()
            self.assertTrue(step["summary"]["accepted"])
            re_cpu = p.linearize("cpu")["summary"]["huber_cost"]
            self.assertAlmostEqual(re_cpu, step["summary"]["trial_cost"], places=10)
            self.assertLess(step["summary"]["trial_cost"], gpu_lin["summary"]["huber_cost"])

    def test_unobserved_gap_spline_solves_smoothly_with_priors(self):
        base = _base_problem_kwargs()
        nc = 14
        dt = 0.02
        first = -0.04
        t_grid = first + np.arange(nc) * dt
        true_controls = np.c_[
            0.08 * np.tanh((t_grid - 0.10) / 0.04),
            np.full(nc, 0.01),
            np.full(nc, np.log(100.0)),
        ]
        # Observations only at start (0.00, 0.02) and end (0.16, 0.18) — middle knots have ZERO image rows!
        obs_times = np.repeat([0.00, 0.02, 0.16, 0.18], 4)
        codes = np.tile([103, 405, 406, 407], 4).astype(np.int32)
        stations = np.tile([0.1, 0.35, 0.6, 0.85], 4)

        with ResidentResidualProblem(
            self.core, **{**base, "controls": true_controls},
            codes=codes, stations=stations, times=obs_times,
            observed=np.zeros((len(codes), 2), dtype=np.float64),
        ) as gt:
            observed = gt.evaluate("cpu")["values"][:, 3:5]

        init_controls = np.c_[
            np.zeros(nc),
            np.zeros(nc),
            np.full(nc, np.log(100.0)),
        ]
        q = 3 * nc
        dirs = np.zeros((nc, 3, q), dtype=np.float64)
        for c in range(nc):
            for ch in range(3):
                dirs[c, ch, 3 * c + ch] = 1.0

        priors = build_spline_smoothness_priors(
            n_controls=nc,
            first_control_time=first,
            control_dt=dt,
            shot_intervals=[(0.0, 0.18)],
            accel_sigma=(2.0, 1.0, 0.5),
            jerk_sigma=(25.0, 10.0, 5.0),
            jerk_huber_delta=(3.0, 3.0, 3.0),
        )

        with ResidentResidualProblem(
            self.core, **{**base, "controls": init_controls},
            codes=codes, stations=stations, times=obs_times, observed=observed,
        ) as p:
            p.configure_priors(**priors)
            p.configure_pixel_linearization(
                directions=dirs,
                local_ids=np.full(len(codes), -1, dtype=np.int32),
                local_scales=np.zeros(0, dtype=np.float64),
            )
            p.configure_solver(
                lower=np.zeros(0),
                upper=np.zeros(0),
                device_budget_bytes=p.creation["free_after_alloc_bytes"],
                host_budget_bytes=2**29,
                damping_metric="jacobi",
            )
            res = p.solve(gradient_tolerance=1e-5, step_tolerance=1e-8)
            self.assertTrue(res["numerically_converged"])
            solved_controls = p.export_state()["controls"]
            self.assertTrue(np.isfinite(solved_controls).all())
            # Middle pan controls smoothly bridge -0.08 to +0.08 monotonically
            pan = solved_controls[1:-1, 0]
            self.assertTrue(np.all(np.diff(pan) > -1e-4))
            errs = p.evaluate_errors()
            self.assertLess(float(np.max(errs)), 0.20)

    def test_lever_prior_prevents_pivot_lever_pendulum_explosion(self):
        base = _base_problem_kwargs()
        true_rig = base["rig"].copy()
        true_rig[17] = -3.00  # pivot_z
        true_rig[20] = 0.02   # small physical lever_z
        codes = np.array([103, 405, 406, 407, 408, 409], dtype=np.int32)
        stations = np.array([0.1, 0.25, 0.4, 0.55, 0.7, 0.85], dtype=np.float64)
        times = np.zeros(len(codes), dtype=np.float64)
        zero_controls = np.zeros_like(base["controls"])
        zero_controls[:, 2] = np.log(100.0)

        with ResidentResidualProblem(
            self.core, **{**base, "rig": true_rig, "controls": zero_controls},
            codes=codes, stations=stations, times=times,
            observed=np.zeros((len(codes), 2), dtype=np.float64),
        ) as gt:
            observed = gt.evaluate("cpu")["values"][:, 3:5]

        # At R0=I and pan=tilt=0, camera centre z = pivot_z + lever_z (100% collinear without prior!)
        bad_rig = true_rig.copy()
        bad_rig[17] = -5.40
        bad_rig[20] = +2.42  # sum is still -2.98, mimicking the R20 5.4m pendulum gauge drift

        rig_dirs = np.zeros((27, 2), dtype=np.float64)
        rig_dirs[8, 0] = 1.0   # pivot_z (slot 17)
        rig_dirs[11, 1] = 1.0  # lever_z (slot 20)
        motion_dirs = np.zeros((len(zero_controls), 3, 2), dtype=np.float64)

        priors = build_parameter_priors(
            kind=1,
            slots=[20],       # lever_z prior ~ N(0, 0.05^2)
            targets=[0.0],
            sigmas=[0.05],
        )

        with ResidentResidualProblem(
            self.core, **{**base, "rig": bad_rig, "controls": zero_controls},
            codes=codes, stations=stations, times=times, observed=observed,
        ) as p:
            p.configure_camera_parameters(directions=rig_dirs, max_readout=0.04)
            p.configure_priors(**priors)
            p.configure_pixel_linearization(
                directions=motion_dirs,
                local_ids=np.full(len(codes), -1, dtype=np.int32),
                local_scales=np.zeros(0, dtype=np.float64),
            )
            p.configure_solver(
                lower=np.zeros(0),
                upper=np.zeros(0),
                device_budget_bytes=p.creation["free_after_alloc_bytes"],
                host_budget_bytes=2**29,
                damping_metric="jacobi",
            )
            res = p.solve(gradient_tolerance=1e-8, step_tolerance=1e-9)
            self.assertTrue(res["numerically_converged"])
            out_rig = p.export_model()["rig"]
            self.assertLess(abs(out_rig[20]), 0.03)
            self.assertAlmostEqual(out_rig[17] + out_rig[20], -2.98, places=3)

    def test_periodic_closed_circle_crosses_zero_seam_smoothly(self):
        base = _base_problem_kwargs()
        paths = [{"kind": 1, "parameters": [0.0, 0.0, 0.0, 0.12, 0.0, 2.0 * np.pi]}]
        codes = np.array([0, 0], dtype=np.int32)
        # Plant points at s = 0.96 (-0.04) and s = 0.03, initialize on the WRONG side of s=0/1 seam!
        true_stations = np.array([0.96, 0.03], dtype=np.float64)
        init_stations = np.array([0.04, 0.95], dtype=np.float64)
        times = np.array([0.0, 0.02], dtype=np.float64)

        with ResidentResidualProblem(
            self.core, **base, codes=codes, stations=true_stations, times=times,
            observed=np.zeros((2, 2), dtype=np.float64),
        ) as gt:
            gt.enable_periodic_circles(True)
            gt.configure_geometry(paths)
            observed = gt.evaluate("cpu")["values"][:, 3:5]

        # Freeze camera with tiny prior so only stations need to cross the seam
        dirs = np.zeros((len(base["controls"]), 3, 1), dtype=np.float64)
        dirs[4, 0, 0] = 1.0
        priors = build_spline_value_priors(
            times=[0.04],
            channels=[0],
            values=[float(base["controls"][4, 0])],
            sigmas=[1e-4],
            n_controls=len(base["controls"]),
            first_control_time=base["first_control_time"],
            control_dt=base["control_dt"],
            huber_delta=0.0,
        )

        # 1) Test continuous LM crossing s=0/1 seam without global search
        with ResidentResidualProblem(
            self.core, **base, codes=codes, stations=init_stations, times=times, observed=observed
        ) as p:
            p.enable_periodic_circles(True)
            p.configure_geometry(paths)
            p.configure_priors(**priors)
            p.configure_pixel_linearization(
                directions=dirs,
                local_ids=np.array([0, 1], dtype=np.int32),
                local_scales=np.array([0.05, 0.05], dtype=np.float64),
            )
            p.configure_solver(
                lower=np.full(2, -np.inf),
                upper=np.full(2, np.inf),
                device_budget_bytes=p.creation["free_after_alloc_bytes"],
                host_budget_bytes=2**29,
                damping_metric="jacobi",
            )
            res = p.solve(gradient_tolerance=1e-9, step_tolerance=1e-10)
            self.assertTrue(res["numerically_converged"])
            solved_s = p.export_state()["stations"]
            # s[0] moved from +0.04 across 0 to -0.04 (equiv 0.96 mod 1)!
            # s[1] moved from +0.95 across 1 to +1.03 (equiv 0.03 mod 1)!
            self.assertLess(solved_s[0], 0.0)
            self.assertGreater(solved_s[1], 1.0)
            np.testing.assert_allclose(np.mod(solved_s, 1.0), true_stations, atol=1e-4)
            self.assertLess(float(np.max(p.evaluate_errors())), 1e-4)

        # 2) Test refine_curve_stations crossing s=0/1 seam from opposite semicircle
        far_stations = np.array([0.48, 0.52], dtype=np.float64)
        with ResidentResidualProblem(
            self.core, **base, codes=codes, stations=far_stations, times=times, observed=observed
        ) as p2:
            p2.enable_periodic_circles(True)
            p2.configure_geometry(paths)
            p2.configure_priors(**priors)
            p2.configure_pixel_linearization(
                directions=dirs,
                local_ids=np.array([0, 1], dtype=np.int32),
                local_scales=np.array([0.05, 0.05], dtype=np.float64),
            )
            p2.configure_solver(
                lower=np.full(2, -np.inf),
                upper=np.full(2, np.inf),
                device_budget_bytes=p.creation["free_after_alloc_bytes"],
                host_budget_bytes=2**29,
                damping_metric="jacobi",
            )
            ref = p2.refine_curve_stations(mode="global")
            self.assertEqual(ref["failed_rows"], 0.0)
            self.assertEqual(ref["changed_rows"], 2.0)
            self.assertLess(float(np.max(p2.evaluate_errors())), 1e-6)


if __name__ == "__main__":
    unittest.main()
