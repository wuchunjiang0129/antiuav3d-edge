from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from time import perf_counter_ns

import cv2
import numpy as np

if __package__:
    from .dynamic_rad_core import (DynamicRADESKF, body_axes_in_camera,
                                  decode_angle_bins_with_prior, R_to_rpy_xyz)
    from .pose_runtime import ROOT, Npu, Ort, stats
    from .roi_preprocess import build_roi_and_metadata, outputs_to_observation
else:
    from dynamic_rad_core import (DynamicRADESKF, body_axes_in_camera,
                                  decode_angle_bins_with_prior, R_to_rpy_xyz)
    from pose_runtime import ROOT, Npu, Ort, stats
    from roi_preprocess import build_roi_and_metadata, outputs_to_observation

CAMERA = "/home/cat/rfly/config/camera.json"
RECORDING = "/home/cat/recordings/csi_realcheck_20261023_174240"


def camera(path):
    d = json.loads(Path(path).read_text())
    def array(*keys):
        for key in keys:
            if key in d:
                value = d[key]
                return np.asarray(value["data"] if isinstance(value, dict) else value, float)
        raise KeyError(keys)
    if "fx" in d:
        K = np.array([[d["fx"], 0, d["cx"]], [0, d["fy"], d["cy"]], [0, 0, 1]], float)
    else:
        K = array("K", "camera_matrix").reshape(3, 3)
    dist = array("dist", "D", "dist_coeffs", "distortion_coeffs", "distortion_coefficients", "distCoeffs").ravel()
    return K, dist


def frames(path, start, count):
    path = Path(path)
    if path.is_dir():
        files = [f for f in path.rglob("*") if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")]
        if files:
            def number(f):
                nums = re.findall(r"\d+", f.stem)
                return int(nums[-1]) if nums else -1
            files.sort(key=lambda f: (number(f), str(f)))
            first = next((i for i, f in enumerate(files) if number(f) == start), start)
            if len(files) < first+count:
                raise EOFError("Too few images")
            for f in files[first:first+count]:
                image = cv2.imread(str(f))
                if image is None:
                    raise ValueError(str(f))
                yield cv2.rotate(image, cv2.ROTATE_180)
            return
        videos = [f for f in path.rglob("*") if f.suffix.lower() in (".mp4", ".avi", ".mkv", ".mov")]
        if len(videos) != 1:
            raise ValueError("Specify an image directory or one video with --recording")
        path = videos[0]
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened() or (start and not cap.set(cv2.CAP_PROP_POS_FRAMES, start)):
            raise ValueError("Cannot open or seek " + str(path))
        for _ in range(count):
            ok, image = cap.read()
            if not ok:
                raise EOFError(str(path))
            yield cv2.rotate(image, cv2.ROTATE_180)
    finally:
        cap.release()


def synthetic(count):
    image = np.full((360, 640, 3), 165, np.uint8)
    cv2.line(image, (298, 172), (342, 188), (30, 48, 60), 3)
    cv2.line(image, (298, 188), (342, 172), (60, 48, 30), 3)
    for i in range(count):
        yield np.roll(image, i % 30, axis=1)


def box(value, xyxy=False):
    if value is None:
        return None
    if isinstance(value, dict):
        for key in ("bbox_xywh", "xywh", "xyxy", "bbox", "box", "target_bbox"):
            if key in value:
                return box(value[key], key == "xyxy" or (xyxy and key not in ("xywh", "bbox_xywh")))
        raise ValueError("Unknown box keys " + repr(value.keys()))
    if isinstance(value, tuple) and len(value) < 4:
        if len(value) == 2 and isinstance(value[0], (bool, np.bool_)):
            return box(value[1], xyxy) if value[0] else None
        return box(value[0], xyxy)
    a = np.asarray(value, float)
    if not a.size:
        return None
    if a.ndim == 2:
        a = a[np.argmax(a[:, 4]) if a.shape[1] >= 5 else 0]
    x, y, w, h = a[:4]
    if xyxy:
        w, h = w-x, h-y
    return (x, y, w, h) if min(w, h) > 0 and np.isfinite([x,y,w,h]).all() else None


class Board:
    def __init__(self, fmt):
        sys.path[:0] = ["/home/cat/rfly/rfly_inference/code", "/home/cat/rfly/LightFC"]
        from detectors import Detector
        from lightfc_tracker import Runtime
        self.det = Detector("anchor_free", threshold=0.35)
        self.runtime = Runtime(backend="rknn", core_mask="012")
        self.tracker = self.runtime.make_tracker() if hasattr(self.runtime, "make_tracker") else self.runtime
        self.xyxy = fmt == "xyxy"
        self.active = False

    def detect(self, image):
        fn = getattr(self.det, "detect", None) or getattr(self.det, "infer", None) or self.det
        result = fn(image)
        if isinstance(result, tuple) and len(result) < 4:
            result = result[0]
        if isinstance(result, list) and result and isinstance(result[0], dict):
            result = max(result, key=lambda d: d.get("score", d.get("confidence", 0)))
        return box(result, self.xyxy)

    def track(self, image, detection):
        if detection is not None:
            init = getattr(self.tracker, "init", None) or self.tracker.initialize
            init(image, list(detection))
            self.active = True
            return detection
        if self.active:
            update = getattr(self.tracker, "track", None) or self.tracker.update
            result = box(update(image))
            self.active = result is not None
            return result

    def close(self):
        for obj in (self.runtime, self.det):
            release = getattr(obj, "release", None) or getattr(obj, "close", None)
            if release:
                release()


def elapsed(start):
    return (perf_counter_ns()-start)/1e6


def export_frame(directory, i, image, row, pose_key, bbox, obs, K, state, sample):
    name = "frames/frame_%04d.jpg" % i
    small = cv2.resize(image, (640, 360), interpolation=cv2.INTER_AREA)
    if not cv2.imwrite(str(directory / name), small, [cv2.IMWRITE_JPEG_QUALITY, 82]):
        raise OSError("Cannot write " + str(directory / name))
    uv = bearing = raw = None
    if obs is not None:
        uv = obs.center_uv
        ray = np.array([(uv[0]-K[0, 2])/K[0, 0], (uv[1]-K[1, 2])/K[1, 1], 1.])
        bearing = (ray / np.linalg.norm(ray)).tolist()
        raw = np.degrees([decode_angle_bins_with_prior(a)["theta_map"]
                          for a in (obs.roll_24, obs.pitch_24, obs.yaw_24)]).tolist()
    mode = "YOLO_VERIFY" if row["yolo_ms"] is not None else "LIGHTFC"
    if row["coasting"] or bbox is None:
        mode = "COAST"
    return dict(idx=i, source_index=row["index"], image=name, mode=mode,
                bbox_xywh=bbox, rectified_uv=uv, bearing_cam=bearing,
                raw_depth_z=obs.depth_z if obs is not None else None, raw_rpy_deg=raw,
                p_cam_m=sample.get("p_cam_m"), R_cam_from_body=sample.get("R_cam_from_body"),
                filtered_rpy_deg=np.degrees(R_to_rpy_xyz(state.R_local)).tolist() if sample else None,
                v_body_m_s=sample.get("v_body_m_s"), omega_body_rad_s=sample.get("omega_body_rad_s"),
                coasting=row["coasting"], initialized=row["initialized"],
                ms=dict(yolo=row["yolo_ms"], lightfc=row["lightfc_ms"], roi_prep=row["roi_prep_ms"],
                        pose=row[pose_key], eskf=row["eskf_ms"], total=row["total_ms"]))


def benchmark(images, K, dist, engine, board=None, interval=30, fps=30., start=0,
              export_viewer_dir=None, pose_core=None):
    if export_viewer_dir is not None:
        (export_viewer_dir / "frames").mkdir(parents=True, exist_ok=True)
        viewer_frames = []
    filt = DynamicRADESKF()
    rows, samples = [], []
    backend = "rknn" if isinstance(engine, Npu) else "ort"
    pose_key = "pose_npu_ms" if backend == "rknn" else "pose_ort_ms"
    for i, image in enumerate(images):
        row = dict(index=start+i, yolo_ms=None, lightfc_ms=None, roi_prep_ms=None,
                   pose_npu_ms=None, pose_ort_ms=None)
        begin = perf_counter_ns()
        if board is None:
            bbox = (298+i%30, 168, 44, 24)
        else:
            detection = None
            if not board.active or i % interval == 0:
                t = perf_counter_ns()
                detection = board.detect(image)
                row["yolo_ms"] = elapsed(t)
            t = perf_counter_ns()
            bbox = board.track(image, detection)
            row["lightfc_ms"] = elapsed(t)
        obs = None
        if bbox is not None:
            t = perf_counter_ns()
            roi, meta, uv = build_roi_and_metadata(image, bbox, K, dist)
            row["roi_prep_ms"] = elapsed(t)
            t = perf_counter_ns()
            outputs = engine(roi, meta)
            row[pose_key] = elapsed(t)
            t = perf_counter_ns()
            obs = outputs_to_observation(outputs, meta, uv, K)
        else:
            t = perf_counter_ns()
        result = filt.step(obs, 1./fps)
        state = result.state
        _, axes = body_axes_in_camera(state.R_local)
        velocity_body = axes.T @ state.v_cam
        row["eskf_ms"] = elapsed(t)
        row["total_ms"] = elapsed(begin)
        row.update(initialized=bool(result.initialized), coasting=bool(result.coasting))
        rows.append(row)
        if result.initialized:
            samples.append(dict(index=start+i, p_cam_m=state.p_cam.tolist(),
                R_cam_from_body=axes.tolist(), v_body_m_s=velocity_body.tolist(),
                omega_body_rad_s=state.omega.tolist(), coasting=bool(result.coasting)))
        if export_viewer_dir is not None:
            sample = samples[-1] if result.initialized else {}
            viewer_frames.append(export_frame(export_viewer_dir, i, image, row, pose_key,
                                              bbox, obs, K, state, sample))
    metrics = {k: stats([r[k] for r in rows if r[k] is not None])
               for k in rows[0] if k.endswith("_ms")}
    track = [r["total_ms"] for r in rows if board is not None and r["yolo_ms"] is None
             and r[pose_key] is not None]
    report = dict(backend=backend, dry_run=board is None, frames=len(rows), source_fps=fps,
        latency_ms=metrics, effective_fps=1000/metrics["total_ms"]["mean"],
        track_only_fps=float(1000/np.mean(track)) if track else None,
        initialized_frames=len(samples), states=samples, per_frame=rows)
    if export_viewer_dir is not None:
        height, width = image.shape[:2]
        source = "Synthetic" if board is None else "RK3588 CSI IMX415"
        meta = {key: report[key] for key in ("backend", "frames", "source_fps", "effective_fps",
                                             "track_only_fps", "latency_ms")}
        meta.update(source="%s (%dx%d)" % (source, width, height), pose_core=pose_core,
                    image_size=[width, height], display_size=[640, 360], K=K.tolist())
        (export_viewer_dir / "viewer_trace.json").write_text(
            json.dumps(dict(meta=meta, frames=viewer_frames), indent=2, allow_nan=False))
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run-local", action="store_true")
    p.add_argument("--pose-backend", choices=["rknn", "ort"], default="rknn")
    p.add_argument("--pose-core", choices=["0", "012"], default="0")
    p.add_argument("--onnx", type=Path, default=ROOT/"models/C_v2.onnx")
    p.add_argument("--rknn", type=Path, default=ROOT/"models/C_v2_fp16.rknn")
    p.add_argument("--camera", default=CAMERA)
    p.add_argument("--recording", default=RECORDING)
    p.add_argument("--det-format", choices=["xyxy", "xywh"], default="xyxy")
    p.add_argument("--start", type=int, default=1275)
    p.add_argument("--frames", type=int, default=150)
    p.add_argument("--fps", type=float, default=30.)
    p.add_argument("--verify-interval", type=int, default=30)
    p.add_argument("--out", type=Path, default=ROOT/"e2e_benchmark.json")
    p.add_argument("--export-viewer-dir", type=Path, default=None)
    args = p.parse_args()
    if min(args.frames, args.fps, args.verify_interval) <= 0 or args.start < 0:
        p.error("Expected positive frames, fps, interval and nonnegative start")
    board = None
    if args.dry_run_local:
        K = np.array([[600.,0,320],[0,600.,180],[0,0,1]])
        dist, images = None, synthetic(args.frames)
        args.start, args.pose_backend = 0, "ort"
    else:
        K, dist = camera(args.camera)
        images = frames(args.recording, args.start, args.frames)
    engine = Ort(args.onnx) if args.pose_backend == "ort" else Npu(args.rknn, args.pose_core)
    try:
        if not args.dry_run_local:
            board = Board(args.det_format)
        pose_core = args.pose_core if args.pose_backend == "rknn" else None
        report = benchmark(images, K, dist, engine, board, args.verify_interval, args.fps, args.start,
                           args.export_viewer_dir, pose_core)
        report["pose_core"] = pose_core
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False))
        print(json.dumps({k:v for k,v in report.items() if k not in ("states","per_frame")}, indent=2))
        if not report["initialized_frames"]:
            raise RuntimeError("No valid 3D initialization, inspect recording and box format")
    finally:
        engine.close()
        if board:
            board.close()


if __name__ == "__main__":
    main()
