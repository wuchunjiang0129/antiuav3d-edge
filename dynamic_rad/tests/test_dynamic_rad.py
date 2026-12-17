import unittest
from copy import deepcopy
import numpy as np
from scipy.spatial.transform import Rotation
import dynamic_rad as d


class TestDynamicRAD(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.obs = d.DynamicRADObservation((640, 360), 15., (0., 0., 0.),
                                            fx=900, fy=900, cx=640, cy=360)

    def test_so3(self):
        for t in [0., 1e-12, 1e-7, np.pi-1e-12, np.pi, *self.rng.uniform(0, np.pi, 100)]:
            a = self.rng.normal(size=3)
            R = d.exp_so3(t*a/np.linalg.norm(a))
            self.assertLess(np.linalg.norm(d.exp_so3(d.log_so3(R))-R), 1e-9)

    def test_euler_and_axes(self):
        self.assertEqual(np.linalg.det(d.P_L2C), -1.)
        for a in self.rng.uniform(-1.5, 1.5, (50, 3)):
            R = d.rpy_xyz_to_R(*a)
            np.testing.assert_allclose(R, Rotation.from_euler("xyz", a).as_matrix(), atol=1e-14)
            np.testing.assert_allclose(d.R_to_rpy_xyz(R), a, atol=1e-14)
            axes, A = d.body_axes_in_camera(R)
            np.testing.assert_allclose(axes["z_up_cam"], d.P_L2C @ R[:, 2])
            np.testing.assert_allclose(A.T @ A, np.eye(3), atol=1e-14)

    def test_extents(self):
        size = L, W, H = (.63, .4, .22)
        corners = (np.indices((2, 2, 2)).reshape(3, -1).T-.5)*size
        for r, p, y in self.rng.uniform(-np.pi, np.pi, (100, 3)):
            R = d.rpy_xyz_to_R(r, p, y)
            z = d.compute_dual_axis_rad_depth(R, size, (60, 20), 900, 800, .1)
            expected = L*abs(np.sin(p)) + abs(np.cos(p))*(W*abs(np.sin(r))+H*abs(np.cos(r)))
            self.assertLess(abs(z["H_rot"]-expected), 1e-9)
            width = np.ptp((d.P_L2C @ R @ corners.T)[0])
            self.assertAlmostEqual(z["W_rot"], width)
            self.assertAlmostEqual(z["z_rad_dual"], .9*900*width/60+.1*800*expected/20+.1)

    def test_jacobians(self):
        eps = 1e-6
        moving = d.DynamicRADState(np.array([1., -2., 9.]), np.ones(3),
                                   d.exp_so3([.2, -.3, .4]), np.array([.5, -.3, .8]), 11.)
        for state, dt in [(moving, .001), (d.DynamicRADState(), 1/30)]:
            f = d.DynamicRADESKF(state=state)
            F = f.transition_jacobian(dt)
            base = f.predict(dt)

            def propagate(delta):
                g = d.DynamicRADESKF(state=state)
                g.state.inject(delta)
                s = g.predict(dt)
                return np.r_[s.p_cam, s.v_cam, d.log_so3(base.R_local.T @ s.R_local),
                             s.omega, s.a_T]

            num = np.column_stack([(propagate(e)-propagate(-e))/(2*eps)
                                   for e in eps*np.eye(13)])
            self.assertLess(np.max(abs(num-F)), 1e-5)
        p = moving.p_cam
        num = np.column_stack([(d.projection(p+e)[0]-d.projection(p-e)[0])/(2*eps)
                               for e in eps*np.eye(3)])
        self.assertLess(np.max(abs(num-d.projection(p)[1])), 1e-5)

    def test_hover(self):
        f = d.DynamicRADESKF()
        for _ in range(100):
            f.predict(1/30)
        np.testing.assert_array_equal(f.state.p_cam, [0, 0, 10])
        np.testing.assert_array_equal(f.state.v_cam, np.zeros(3))
        f.state.R_local = d.rpy_xyz_to_R(0, .2, 0)
        self.assertGreater(f.predict(.03).v_cam[2], 0)

    def test_flips(self):
        for i in (3, 6, 9):
            x = np.zeros(24)
            x[0], x[i] = 8, 9
            a = d.decode_angle_bins_with_prior(x, 0., 6., symmetry_order=4)
            self.assertTrue(a["symmetry_flip_suppressed"])
            self.assertEqual(a["best_bin"], 0)
            self.assertEqual(a["raw_bin"], i)
        self.assertGreater(d.decode_angle_bins_with_prior(np.zeros(24))["sigma_rad"], 2.)

    def test_gating(self):
        f = d.DynamicRADESKF()
        bad = deepcopy(self.obs)
        bad.center_uv, bad.depth_z, bad.rpy_meas = (1200, 50), 500, (0, 0, np.pi)
        for i in range(200):
            spike = i % 20 == 19
            r = f.step(bad if spike else self.obs, 1/30)
            self.assertEqual((r.uv_gated, r.depth_gated, r.rot_gated), (spike,)*3)
            self.assertGreater(np.linalg.eigvalsh(r.P).min(), 0.)
            np.testing.assert_allclose(r.P, r.P.T, atol=1e-13)

    def test_coast(self):
        f = d.DynamicRADESKF()
        f.step(self.obs, 0)
        f.state.v_cam[0] = .5
        for _ in range(5):
            self.assertTrue(f.step(None, 1/30).coasting)
        self.assertGreater(f.state.p_cam[0], .07)
        r = f.step(self.obs, 1/30)
        self.assertFalse(r.coasting or r.uv_gated or r.depth_gated or r.rot_gated)

    def test_feedback(self):
        o = self.obs
        o.lwh, o.box_wh_px = (.6, .5, .2), (30, 12)
        o.roll_24 = o.pitch_24 = np.r_[12., np.zeros(23)]
        o.yaw_24 = o.roll_24.copy()
        f = d.DynamicRADESKF()
        f.step(o, 0)
        o.yaw_24[3] = 13
        r = f.step(o, 1/30)
        self.assertTrue(r.decoded["yaw"]["symmetry_flip_suppressed"])
        self.assertAlmostEqual(r.z_fused, 15.)
        self.assertAlmostEqual(r.z_rad_dual, 15.)
        self.assertFalse(r.rot_gated)

    def test_optional_modules_and_force_balance(self):
        from pathlib import Path
        import sys
        from dynamic_rad.eval_benchmark import truth
        adapter = Path(d.__file__).with_name("monouav3d_adapter.py")
        compile(adapter.read_text(encoding="ascii"), str(adapter), "exec")
        self.assertNotIn("torch", sys.modules)
        for t in (.3, 2., 5., 9.):
            h = .0005
            p, angles, thrust = truth(t)
            lo, hi = truth(t-h)[0], truth(t+h)[0]
            v = (hi-lo)/(2*h)
            acceleration = (hi-2*p+lo)/h**2
            axis = d.P_L2C @ d.rpy_xyz_to_R(*angles)[:, 2]
            np.testing.assert_allclose(acceleration, [0., 9.81, 0.]+thrust*axis-.12*v,
                                       atol=2e-6)

    def test_rejected_yaw_cannot_change_depth(self):
        o = self.obs
        o.depth_z, o.lwh, o.box_wh_px = 10., (.9, .4, .2), (36, 18)
        f = d.DynamicRADESKF()
        f.step(o, 0)
        o.rpy_meas = (0, 0, np.pi/2)
        r = f.step(o, 1/30)
        self.assertTrue(r.rot_gated)
        self.assertFalse(r.depth_gated)
        self.assertAlmostEqual(r.z_fused, 10.)
        self.assertLess(abs(r.state.p_cam[2]-10.), .05)

    def test_visual_uncertainty_and_extreme_logits(self):
        decode = d.decode_angle_bins_with_prior
        x = np.r_[0., np.full(11, -100.), np.zeros(12)]
        self.assertEqual(decode(x, np.pi, 20)["best_bin"], 0)
        for k in (0., 12.):
            for order in (1, 4):
                a = decode(np.zeros(24), 0., k, symmetry_order=order)
                self.assertGreaterEqual(a["sigma_rad"], 1.)
                self.assertAlmostEqual(a["visual_entropy"], np.log(12))
        x[::3][:4] = 0.
        a = decode(x, np.pi/2, 12., symmetry_order=4)
        self.assertEqual(a["best_bin"], 3)
        self.assertLess(a["sigma_rad"], .1)
        self.assertGreater(a["visual_circular_variance"], .99)
        self.assertLess(a["posterior_circular_variance"], .01)
        for key, bad in (("prior_angle", np.inf), ("temperature", 1e-7),
                         ("temperature", np.nan), ("prior_kappa", np.inf), ("prior_kappa", -1)):
            with self.assertRaises(ValueError):
                decode(x, **{key: bad})

    def test_visual_sigma_is_prior_invariant(self):
        x = np.r_[[4, 2, 0, 3, 3, 1, 2, 0, 1, 1, 0, 0], np.linspace(-.1, .1, 12)]
        results = [d.decode_angle_bins_with_prior(x, angle, k, symmetry_order=4)
                   for angle in (0., np.pi/2, np.pi) for k in (0., 5., 15.)]
        self.assertGreater(len({r["best_bin"] for r in results}), 1)
        first = results[0]
        resultant = abs(first["p_vis"] @ np.exp(4j * first["theta"]))
        self.assertAlmostEqual(first["sigma_rad"], np.sqrt(-2*np.log(resultant))/4, places=12)
        for r in results[1:]:
            self.assertEqual(r["sigma_rad"], first["sigma_rad"])

    def test_position_only_init_requires_opt_in(self):
        self.obs.rpy_meas = None
        f = d.DynamicRADESKF()
        self.assertFalse(f.step(self.obs, 0).initialized)
        np.testing.assert_array_equal(f.state.p_cam, [0, 0, 10])
        f = d.DynamicRADESKF(d.DynamicRADConfig(require_attitude_for_init=False))
        self.assertTrue(f.step(self.obs, 0).initialized)
        np.testing.assert_array_equal(f.state.p_cam, [0, 0, 15])

    def test_malformed_observations_are_atomic(self):
        for initialized in (False, True):
            f = d.DynamicRADESKF()
            if initialized:
                self.assertTrue(f.step(self.obs, 0).initialized)
            state, P = deepcopy(f.state), f.P.copy()
            for key, value in (("rpy_meas", np.zeros((3, 3))), ("depth_z", [10, 11]),
                               ("fx", [100, 200]), ("fy", [900]), ("cx", [640]),
                               ("cy", np.inf), ("center_uv", [[640, 360]]),
                               ("roll_24", np.zeros((2, 12))), ("pitch_24", [0]*23),
                               ("yaw_24", np.full(24, np.nan))):
                with self.subTest(initialized=initialized, field=key):
                    o = deepcopy(self.obs)
                    o.roll_24 = o.pitch_24 = o.yaw_24 = np.zeros(24)
                    setattr(o, key, value)
                    result = f.step(o, .1)
                    self.assertEqual(result.initialized, initialized)
                    self.assertEqual(f.initialized, initialized)
                    for name, expected in vars(state).items():
                        np.testing.assert_array_equal(getattr(f.state, name), expected)
                    np.testing.assert_array_equal(f.P, P)

    def test_atomic_bootstrap(self):
        f = d.DynamicRADESKF()
        P = f.P.copy()
        for key, value in (("center_uv", (np.nan, 0)), ("center_uv", None),
                           ("fx", 0), ("fy", -1), ("cx", np.inf), ("cy", np.nan),
                           ("depth_z", None), ("depth_z", -1), ("depth_z", np.inf)):
            o = deepcopy(self.obs)
            setattr(o, key, value)
            r = f.step(o, .1)
            self.assertFalse(f.initialized or r.initialized)
            np.testing.assert_array_equal(f.state.p_cam, [0, 0, 10])
            np.testing.assert_array_equal(f.P, P)
        self.assertFalse(f.step(d.DynamicRADObservation(center_uv=(np.nan, 0)), .1).initialized)
        for dt in (np.nan, np.inf, -1):
            with self.assertRaises(ValueError):
                f.step(self.obs, dt)

    def test_track_loss_and_singular_innovation(self):
        f = d.DynamicRADESKF(state=d.DynamicRADState())
        f.state.v_cam[2] = -200
        self.assertTrue(f.step(None, .1).track_lost)
        self.assertFalse(f.initialized)
        self.assertTrue(f.step(self.obs, 0).initialized)
        f.P[:] = 0
        self.assertTrue(f._update(np.zeros(1), np.eye(13)[:1], np.zeros((1, 1)), 1))
        # Correlated x/z uncertainty lets a valid bearing drive z below zero.
        f.P[:3, :3] = np.outer([1., 0., 10.], [1., 0., 10.])
        self.obs.center_uv = (520, 360)
        r = f.step(self.obs, 0)
        self.assertTrue(r.track_lost)
        self.assertFalse(r.initialized)
        self.assertGreater(r.state.p_cam[2], .05)

    def test_depth_replacement_and_intersection(self):
        o = self.obs
        o.lwh, o.box_wh_px = (.6, .5, .2), (45, 18)
        o.z_geo, o.z_delta, o.log_sigma_depth = 14., 1., np.log(2.)
        config = d.DynamicRADConfig(depth_fusion_mode="covariance_intersection")
        r = d.DynamicRADESKF(config).step(o, 0)
        self.assertAlmostEqual(r.z_fused, 11.)
        self.assertAlmostEqual(r.P[2, 2], 4.)
        o.z_geo = None
        base = d.DynamicRADESKF().step(o, 0)
        self.assertAlmostEqual(base.z_fused, 11.)
        r = d.DynamicRADESKF(config).step(o, 0)
        self.assertAlmostEqual(r.P[2, 2], 2/(1/4+1/base.P[2, 2]))
        self.assertTrue(11 < r.z_fused < 15)

    def test_euler_right_jacobian_and_covariances(self):
        from unittest.mock import patch
        a = np.array([.7, -.5, .3])
        R = d.rpy_xyz_to_R(*a)
        jac = d.euler_xyz_right_jacobian(*a[:2])
        eps = 1e-7
        num = np.column_stack([d.log_so3(R.T @ d.rpy_xyz_to_R(*(a+e)))/eps
                               for e in eps*np.eye(3)])
        np.testing.assert_allclose(jac, num, atol=1e-8)
        self.obs.rpy_meas = a
        f = d.DynamicRADESKF()
        r = f.step(self.obs, 0)
        var = np.square(f.config.rpy_std)
        np.testing.assert_allclose(r.P[6:9, 6:9], jac @ np.diag(var) @ jac.T)
        self.obs.roll_24 = self.obs.pitch_24 = self.obs.yaw_24 = np.zeros(24)
        with patch("dynamic_rad.eskf.decode_angle_bins_with_prior",
                   wraps=d.decode_angle_bins_with_prior) as decode:
            f.step(self.obs, 0)
            for call, cap, v in zip(decode.call_args_list, (5, 5, 12), var):
                self.assertAlmostEqual(call.args[2], cap/(1+cap*v))

    def test_controlled_depth_and_metrics(self):
        from dynamic_rad import eval_benchmark as b
        import json
        o = b.measure(0, *b.truth(0)[:2], self.rng)
        self.assertAlmostEqual(o.depth_z, o.z_geo+o.z_delta)
        self.assertAlmostEqual(b.single_frame(o, raw=True)[0][2], o.depth_z)
        pos, R = b.single_frame(o)
        geo = d.compute_dual_axis_rad_depth(R, o.lwh, o.box_wh_px, o.fx, o.fy)
        self.assertAlmostEqual(pos[2], geo["z_rad_dual"]+o.z_delta)
        self.assertAlmostEqual(b.single_frame(o, R)[0][2], pos[2])
        self.assertAlmostEqual(d.DynamicRADESKF().step(o, 0).z_fused, pos[2])
        gt = np.zeros((300, 6))
        tracks = {k: gt.copy() for k in b.METHODS}
        for k in (b.RAW, b.DUAL, b.PRIOR):
            tracks[k][147:153] = np.nan
        tracks[b.FULL][:, 2] = 2
        tracks[b.FULL][147:153, 2] = 8
        tracks[b.FULL][0, 5] = np.pi/2
        times = {k: np.ones(300) for k in tracks}
        m = b.sim_metrics(gt, tracks, times, list(range(147, 153)))
        json.dumps(m, allow_nan=False)
        self.assertEqual(m["common_detection_frames"]["count"], 294)
        self.assertEqual(m["occlusion_coast_frames"]["count"], 6)
        self.assertIsNone(m["occlusion_coast_frames"][b.RAW]["ate_mae_m"])
        self.assertEqual(m["occlusion_coast_frames"][b.FULL]["ate_mae_m"], 8)
        self.assertEqual(m["overall_availability"][b.RAW]["available_frames"], 294)
        a = m["common_detection_frames"][b.FULL]
        for key in ("depth_mae_m", "depth_rmse_m", "ate_mae_m", "ate_rmse_m"):
            self.assertEqual(a[key], 2)
        self.assertEqual(a["mean_thrust_axis_deg"], 0)
        self.assertAlmostEqual(a["mean_geodesic_deg"], 90/294)
        self.assertAlmostEqual(a["mean_abs_rpy_deg"][2], 90/294)
        self.assertEqual((a["yaw_flip_count"], a["yaw_flip_denominator"]), (1, 294))
        self.assertAlmostEqual(a["yaw_flip_rate_pct"], 100/294)
        self.assertEqual((a["mean_runtime_ms"], a["p95_runtime_ms"]), (1, 1))

    def test_real_diagnostics_and_attention_restore(self):
        from dynamic_rad import eval_benchmark as b
        from dynamic_rad.monouav3d_adapter import _cpu_attention_scope, _best_query
        class Parent:
            apply = staticmethod(lambda: 1)
        class Child(Parent):
            pass
        for cls in (Parent, Child):
            with self.assertRaises(RuntimeError):
                with _cpu_attention_scope(cls, lambda: 2):
                    self.assertEqual(cls.apply(), 2)
                    raise RuntimeError
            self.assertEqual(cls.apply(), 1)
        self.assertNotIn("apply", vars(Child))
        maxima = []
        for threshold in (.2, .99):
            result = _best_query(np.array([.3, .8]), np.array([2, 7]), 2, threshold, maxima)
            self.assertEqual(result, (3, 1, .8) if threshold == .2 else None)
        self.assertEqual(maxima, [.8, .8])
        args = b.parse_args("--mode real --seq-dir . --fx 900 --fy 800 --cx 3 --cy 4".split())
        self.assertEqual(args.cls_threshold, .2)
        np.testing.assert_equal(b.calibration(args, (640, 480))["K"],
                                [[900, 0, 3], [0, 800, 4], [0, 0, 1]])
        with self.assertWarns(UserWarning):
            self.assertEqual(b.detection_status(1), "insufficient_detections")
        self.assertEqual(b.detection_status(2), "ok")

    def test_nms_runs_once_and_keeps_query_identity(self):
        from unittest.mock import Mock
        from dynamic_rad.monouav3d_adapter import _select_query
        logits = Mock(shape=(1, 5, 2))
        scores, indices = Mock(), Mock()
        scores.numpy.return_value = np.array([.3, .9, -np.inf])
        indices.numpy.return_value = np.array([1, 8, -1])
        nms = Mock(return_value=([scores], [indices]))
        outputs = dict(pred_logits=logits, pred_boxes=object())
        self.assertEqual(_select_query(outputs, {}, 3, .2, [], nms), (4, 0, .9))
        nms.assert_called_once_with(logits.sigmoid.return_value, outputs["pred_boxes"], {}, 3)
