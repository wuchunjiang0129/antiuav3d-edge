from __future__ import annotations

import ast
import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from timeit import repeat
from unittest.mock import patch, MagicMock

import cv2
import numpy as np

from . import dynamic_rad_core as core
from . import rk3588_e2e_pipeline as pipe
from . import roi_preprocess as prep
from .pose_runtime import Ort, Npu, ROOT, validate

K = np.array([[600.,0,320],[0,600.,180],[0,0,1]])
MODEL = ROOT/"models/C_v2.onnx"


class Deployment(unittest.TestCase):
    def test_grammar_and_imports(self):
        paths = []
        for directory, dirs, files in os.walk(ROOT):
            dirs[:] = [name for name in dirs if name != "web_viewer"]
            paths.extend(Path(directory)/name for name in files if name.endswith(".py"))
        for path in paths:
            tree = ast.parse(path.read_text(encoding="utf8"), filename=str(path), feature_version=8)
            future = any(isinstance(n, ast.ImportFrom) and n.module == "__future__"
                         and any(a.name == "annotations" for a in n.names) for n in tree.body)
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "zip":
                    self.assertFalse(any(k.arg == "strict" for k in node.keywords))
                if isinstance(node, ast.BitOr):
                    self.assertTrue(future, str(path))
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    names = [node.module or ""] if isinstance(node, ast.ImportFrom) else [n.name for n in node.names]
                    self.assertFalse({n.split(".")[0] for n in names} & {"torch","scripts","upstream","dynamic_rad"})
        self.assertEqual({p.name for p in (ROOT/"dynamic_rad_core").glob("*.py")},
                         {"__init__.py","so3_math.py","prior_decoder.py","eskf.py"})

    def test_roi(self):
        image = np.full((80, 80, 3), [56,120,184], np.uint8)
        for w in (40, 224):
            a, b, uv = prep.build_roi_and_metadata(image, (-w/2,-10,w,20), K)
            validate([a,b], "inputs")
            self.assertTrue(a.flags.c_contiguous)
            np.testing.assert_array_equal(a[0], np.broadcast_to(np.array([-1,0,1])[:,None,None], a.shape[1:]))
            np.testing.assert_allclose(b[0], [-320/600,-.3,np.log(w/40),np.log(.5),282/w], rtol=1e-6)
            self.assertEqual(uv, (0,0))

    def test_distortion(self):
        d = np.array([-.23,.05,.001,-.002,0.])
        points = np.array([[100.,80],[80,80],[120,80],[100,70],[100,90]])
        ref = cv2.undistortPoints(points[:,None], K, d, P=K)[:,0]
        image = np.indices((360,640))[1].astype(np.float32)
        roi, m, uv = prep.build_roi_and_metadata(cv2.merge([image]*3), (80,70,40,20), K, d, fast_crop=False)
        np.testing.assert_allclose(uv, ref[0])
        np.testing.assert_allclose(np.exp(m[0,2:4])*40,
                                   [ref[2,0]-ref[1,0], ref[4,1]-ref[3,1]], rtol=1e-6)
        self.assertAlmostEqual(float(roi[0,0,63:65,63:65].mean()*64+120),100,delta=.1)

    def test_crop_paths(self):
        image = np.random.default_rng(7).integers(0, 256, (720,1280,3), dtype=np.uint8)
        d = np.array([-.23,.05,.001,-.002,0.])
        def crop(fast):
            return prep.build_roi_and_metadata(image, (200,100,238,140), K, d, fast_crop=fast)
        fast, exact = crop(True), crop(False)
        for roi, meta, uv in (fast, exact):
            validate([roi, meta], "inputs")
            self.assertTrue(roi.flags.c_contiguous)
        np.testing.assert_array_equal(fast[1], exact[1])
        self.assertEqual(fast[2], exact[2])
        expected = cv2.resize(image[34:306,183:455], (128,128), interpolation=cv2.INTER_AREA)
        np.testing.assert_array_equal(fast[0][0], ((expected.astype(np.float32)-120)/64).transpose(2,0,1))
        edge = prep.build_roi_and_metadata(image, (-10,-10,20,20), K)[0]
        expected = np.pad(image[:64,:64], ((64,0),(64,0),(0,0)), mode="edge")
        np.testing.assert_array_equal(edge[0], ((expected.astype(np.float32)-120)/64).transpose(2,0,1))
        times = [min(repeat(lambda: crop(flag), number=10, repeat=5))*100 for flag in (True, False)]
        print("ROI ms per call (fast, exact)", times)
        self.assertLess(times[0], times[1])

    def test_viewer_export(self):
        with TemporaryDirectory(dir=str(ROOT)) as tmp:
            folder = Path(tmp)/"viewer"
            out = Path(tmp)/"report.json"
            with patch.object(sys, "argv", ["pipeline", "--dry-run-local", "--frames", "3",
                                           "--export-viewer-dir", str(folder), "--out", str(out)]):
                pipe.main()
            trace = json.loads((folder/"viewer_trace.json").read_text())
            report = json.loads(out.read_text())
            self.assertEqual(set(trace), {"meta", "frames"})
            meta = trace["meta"]
            self.assertEqual(set(meta), set("source backend pose_core frames source_fps image_size "
                                            "display_size K effective_fps track_only_fps latency_ms".split()))
            for key in set(meta).intersection(report):
                self.assertEqual(meta[key], report[key])
            self.assertEqual(meta["K"], K.tolist())
            self.assertEqual(meta["image_size"], [640,360])
            self.assertEqual(meta["display_size"], [640,360])
            self.assertEqual(len(trace["frames"]), 3)
            for i, f in enumerate(trace["frames"]):
                self.assertEqual(set(f), set("idx source_index image mode bbox_xywh rectified_uv bearing_cam "
                    "raw_depth_z raw_rpy_deg p_cam_m filtered_rpy_deg R_cam_from_body v_body_m_s "
                    "omega_body_rad_s coasting initialized ms".split()))
                self.assertEqual((f["idx"], f["source_index"], f["image"]), (i,i,"frames/frame_%04d.jpg" % i))
                self.assertEqual(cv2.imread(str(folder/f["image"])).shape, (360,640,3))
                self.assertEqual(f["mode"], "LIGHTFC")
                self.assertEqual(f["rectified_uv"], [320+i,180])
                ray = np.array([i/600,0,1])
                np.testing.assert_allclose(f["bearing_cam"], ray/np.linalg.norm(ray))
                for key in ("raw_rpy_deg", "filtered_rpy_deg"):
                    self.assertEqual(len(f[key]), 3)
                    self.assertTrue(np.isfinite(f[key]).all())
                for key in ("p_cam_m","R_cam_from_body","v_body_m_s","omega_body_rad_s"):
                    self.assertEqual(f[key], report["states"][i][key])
                row = report["per_frame"][i]
                self.assertEqual(f["ms"], dict(yolo=None, lightfc=None, roi_prep=row["roi_prep_ms"],
                    pose=row["pose_ort_ms"], eskf=row["eskf_ms"], total=row["total_ms"]))

    def test_direct_depth(self):
        outputs = [np.zeros((1,24),np.float32) for _ in range(3)] + [np.array([[1.,-.5]],np.float32)]
        obs = prep.outputs_to_observation(outputs,np.array([[0,0,0,0,7]],np.float32),(320,180),K)
        self.assertEqual((obs.depth_z,obs.log_sigma_depth,obs.lwh,obs.box_wh_px,obs.z_geo),(8.,-.5,None,None,None))
        result = core.DynamicRADESKF().step(obs,1/30)
        self.assertTrue(result.initialized)
        self.assertEqual(result.z_fused,8.)
        self.assertIsNone(result.z_rad_dual)
        np.testing.assert_allclose(result.state.p_cam,[0,0,8])
        with self.assertRaises(ValueError):
            prep.outputs_to_observation(outputs[:-1],None,None,K)

    def test_board_adapter(self):
        det, fc = MagicMock(), MagicMock()
        det.Detector.return_value.detect.return_value = [[298,168,342,192,.9]]
        tracker = fc.Runtime.return_value.make_tracker.return_value
        tracker.track.return_value = (True, {"bbox_xywh":[298,168,44,24]})
        with patch.dict(sys.modules, {"detectors":det,"lightfc_tracker":fc}), patch.object(sys,"path",sys.path[:]):
            board = pipe.Board("xyxy")
            report = pipe.benchmark(pipe.synthetic(5), K, None, Ort(MODEL), board, interval=2)
            self.assertEqual(det.Detector.return_value.detect.call_count,3)
            self.assertEqual(tracker.track.call_count,2)
            self.assertGreater(report["track_only_fps"],0)
            board.close()

    def test_viewer_coast(self):
        board = MagicMock(active=True)
        board.track.side_effect = [(298,168,44,24), None]
        engine = Ort(MODEL)
        self.addCleanup(engine.close)
        with TemporaryDirectory(dir=str(ROOT)) as tmp:
            folder = Path(tmp)
            pipe.benchmark(pipe.synthetic(2), K, None, engine, board, start=1275,
                           export_viewer_dir=folder)
            first, coast = json.loads((folder/"viewer_trace.json").read_text())["frames"]
            self.assertEqual(first["mode"], "YOLO_VERIFY")
            self.assertEqual(coast["source_index"], 1276)
            self.assertEqual(coast["mode"], "COAST")
            self.assertTrue(coast["coasting"])
            self.assertIsNotNone(coast["p_cam_m"])
            for key in ("bbox_xywh", "rectified_uv", "bearing_cam", "raw_depth_z", "raw_rpy_deg"):
                self.assertIsNone(coast[key])
            self.assertIsNone(coast["ms"]["pose"])
            self.assertIsNone(coast["ms"]["roi_prep"])

    def test_layout(self):
        lite = MagicMock()
        api = lite.RKNNLite.return_value
        api.load_rknn.return_value = api.init_runtime.return_value = 0
        with patch.dict(sys.modules, {"rknnlite.api":lite}):
            with self.assertRaises(FileNotFoundError):
                Npu(ROOT/"missing.rknn","0")
            engine = Npu("mock","012","nhwc")
            engine(np.zeros((1,3,128,128),np.float32), np.zeros((1,5),np.float32))
            call = api.inference.call_args.kwargs
            self.assertEqual(call["data_format"],"nhwc")
            self.assertEqual([x.shape for x in call["inputs"]],[(1,128,128,3),(1,5)])
            engine.close()

    def test_smoke(self):
        engine = Ort(MODEL)
        report = pipe.benchmark(pipe.synthetic(20), K, None, engine)
        engine.close()
        self.assertEqual(report["initialized_frames"],20)
        for s in report["states"]:
            R = np.asarray(s["R_cam_from_body"])
            np.testing.assert_allclose(R.T @ R,np.eye(3),atol=1e-6)
            self.assertGreater(s["p_cam_m"][2],0.)
        print("PC CPU (20 frames, ms)",json.dumps(report["latency_ms"],allow_nan=False))


if __name__ == "__main__":
    unittest.main()
