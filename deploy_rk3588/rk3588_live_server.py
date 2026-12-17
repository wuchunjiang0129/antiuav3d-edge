#!/usr/bin/env python3
"""Live RK3588 CSI camera + YOLO + LightFC + C_v2.rknn + Dynamic-RAD ESKF server."""
from __future__ import annotations

import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import subprocess
import threading
import time
from time import perf_counter_ns

import cv2
import numpy as np

from dynamic_rad_core import (
    DynamicRADESKF,
    R_to_rpy_xyz,
    body_axes_in_camera,
    decode_angle_bins_with_prior,
)
from pose_runtime import Npu, Ort
from rk3588_e2e_pipeline import CAMERA, Board, camera, elapsed, stats
from roi_preprocess import build_roi_and_metadata, outputs_to_observation

ROOT = Path(__file__).resolve().parent


class LiveCameraCapture:
    """Dedicated capture thread always keeping the newest 1280x720 rotated BGR frame."""

    def __init__(self, device="/dev/video11", width=1280, height=720, rotation_deg=180):
        self.device = device
        self.width = int(width)
        self.height = int(height)
        self.rotation_deg = int(rotation_deg)
        self.lock = threading.Lock()
        self.frame = None
        self.seq = 0
        self.ts = 0.0
        self.error = None
        self.stop_evt = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_evt.set()
        self.thread.join(timeout=2.0)

    def latest(self):
        with self.lock:
            return self.seq, self.ts, self.frame, self.error

    def _loop(self):
        frame_bytes = self.width * self.height * 3
        cmd = [
            "gst-launch-1.0", "-q",
            "v4l2src", "device=%s" % self.device, "io-mode=2",
            "!", "video/x-raw,format=NV12,width=%d,height=%d" % (self.width, self.height),
            "!", "videoconvert",
            "!", "video/x-raw,format=BGR",
            "!", "fdsink", "fd=1",
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=frame_bytes * 2)
        try:
            while not self.stop_evt.is_set():
                buf = bytearray()
                while len(buf) < frame_bytes and not self.stop_evt.is_set():
                    chunk = proc.stdout.read(frame_bytes - len(buf))
                    if not chunk:
                        break
                    buf.extend(chunk)
                if len(buf) != frame_bytes:
                    err = proc.stderr.read().decode("utf-8", errors="ignore").strip() if proc.stderr else ""
                    with self.lock:
                        self.error = "gst-launch-1.0 stream ended: %s" % (err or "EOF")
                    return
                img = np.frombuffer(buf, dtype=np.uint8).reshape((self.height, self.width, 3)).copy()
                if self.rotation_deg == 180:
                    img = cv2.rotate(img, cv2.ROTATE_180)
                t_now = time.perf_counter()
                with self.lock:
                    self.frame = img
                    self.ts = t_now
                    self.seq += 1
                    self.error = None
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except Exception:
                proc.kill()


class LivePerceptionEngine:
    """Runs YOLO + LightFC + ROI-LightRAD (RKNN) + Dynamic-RAD ESKF on live frames."""

    def __init__(self, cam: LiveCameraCapture, args):
        self.cam = cam
        self.args = args
        self.K, self.dist = camera(args.camera)
        self.engine = (
            Ort(args.onnx)
            if args.pose_backend == "ort"
            else Npu(args.rknn, args.pose_core)
        )
        self.board = Board(args.det_format)
        self.board.det.threshold = float(args.threshold)
        self.filt = DynamicRADESKF()

        self.lock = threading.Lock()
        self.reset_requested = False
        self.stop_evt = threading.Event()
        self.seq = 0
        self.latest_jpeg = None
        self.latest_record = None
        self.history = deque(maxlen=150)
        self.ms_window = deque(maxlen=120)
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_evt.set()
        self.thread.join(timeout=3.0)
        self.engine.close()
        self.board.close()

    def request_reset(self):
        with self.lock:
            self.reset_requested = True

    def get_snapshot(self):
        with self.lock:
            return self.seq, self.latest_jpeg

    def get_state_payload(self):
        with self.lock:
            hist = list(self.history)
            latest = self.latest_record
            seq = self.seq
            ms_rows = list(self.ms_window)
        cap_seq, _, _, cam_err = self.cam.latest()
        keys = ("yolo_ms", "lightfc_ms", "roi_prep_ms", "pose_npu_ms", "pose_ort_ms", "eskf_ms", "total_ms")
        latency_ms = {
            k: stats([r[k] for r in ms_rows if r[k] is not None])
            for k in keys
        }
        pose_key = "pose_npu_ms" if self.args.pose_backend == "rknn" else "pose_ort_ms"
        track_ms = [r["total_ms"] for r in ms_rows if r["yolo_ms"] is None and r[pose_key] is not None]
        eff_fps = float(1000.0 / latency_ms["total_ms"]["mean"]) if latency_ms["total_ms"] else 0.0
        trk_fps = float(1000.0 / np.mean(track_ms)) if track_ms else eff_fps
        meta = {
            "source": "RK3588 LIVE CSI IMX415 (%dx%d)" % (self.args.width, self.args.height),
            "backend": self.args.pose_backend,
            "pose_core": self.args.pose_core if self.args.pose_backend == "rknn" else None,
            "frames": len(hist),
            "source_fps": 30.0,
            "image_size": [self.args.width, self.args.height],
            "display_size": [640, 360],
            "K": self.K.tolist(),
            "effective_fps": eff_fps,
            "track_only_fps": trk_fps,
            "latency_ms": latency_ms,
            "camera_seq": cap_seq,
            "camera_error": cam_err,
        }
        return {
            "ok": cam_err is None,
            "seq": seq,
            "meta": meta,
            "latest": latest,
            "history": hist,
        }

    def _loop(self):
        last_cap_seq = -1
        last_t = None
        verify_counter = 0
        pose_key = "pose_npu_ms" if self.args.pose_backend == "rknn" else "pose_ort_ms"
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]

        while not self.stop_evt.is_set():
            cap_seq, cap_ts, img, cam_err = self.cam.latest()
            if img is None or cap_seq == last_cap_seq:
                time.sleep(0.003)
                continue
            last_cap_seq = cap_seq

            with self.lock:
                do_reset = self.reset_requested
                self.reset_requested = False
            if do_reset:
                self.board.active = False
                self.filt = DynamicRADESKF()
                verify_counter = 0
                last_t = None

            dt = 1.0 / 30.0 if last_t is None else max(1.0 / 120.0, min(0.25, cap_ts - last_t))
            last_t = cap_ts

            begin = perf_counter_ns()
            yolo_ms = None
            lightfc_ms = None
            roi_prep_ms = None
            pose_ms = None

            detection = None
            ran_yolo = False
            if (not self.board.active) or (verify_counter % self.args.verify_interval == 0):
                t0 = perf_counter_ns()
                detection = self.board.detect(img)
                yolo_ms = elapsed(t0)
                ran_yolo = True

            t0 = perf_counter_ns()
            bbox = self.board.track(img, detection)
            lightfc_ms = elapsed(t0)
            verify_counter += 1

            obs = None
            rect_uv = None
            bearing_cam = None
            raw_depth_z = None
            raw_rpy_deg = None

            if bbox is not None:
                t0 = perf_counter_ns()
                roi, meta_vec, rect_uv = build_roi_and_metadata(img, bbox, self.K, self.dist, fast_crop=True)
                roi_prep_ms = elapsed(t0)

                t0 = perf_counter_ns()
                outputs = self.engine(roi, meta_vec)
                pose_ms = elapsed(t0)

                t0 = perf_counter_ns()
                obs = outputs_to_observation(outputs, meta_vec, rect_uv, self.K)
                raw_depth_z = float(obs.depth_z)
                ray = np.array([(rect_uv[0] - cx) / fx, (rect_uv[1] - cy) / fy, 1.0], dtype=np.float64)
                bearing_cam = (ray / np.linalg.norm(ray)).tolist()
                raw_rpy_deg = [
                    float(math.degrees(decode_angle_bins_with_prior(outputs[0][0])["theta_map"])),
                    float(math.degrees(decode_angle_bins_with_prior(outputs[1][0])["theta_map"])),
                    float(math.degrees(decode_angle_bins_with_prior(outputs[2][0])["theta_map"])),
                ]
            else:
                t0 = perf_counter_ns()

            result = self.filt.step(obs, dt)
            state = result.state
            _, axes = body_axes_in_camera(state.R_local)
            v_body = (axes.T @ state.v_cam).tolist()
            eskf_ms = elapsed(t0)
            total_ms = elapsed(begin)

            if bbox is None:
                mode = "COAST" if result.initialized else "SEARCH"
            elif ran_yolo and detection is not None:
                mode = "YOLO_VERIFY"
            else:
                mode = "LIGHTFC"

            # Encode display JPEG outside timed compute window
            disp = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
            ok_jpg, buf = cv2.imencode(".jpg", disp, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if not ok_jpg:
                continue
            jpg_bytes = buf.tobytes()

            with self.lock:
                self.seq += 1
                seq_id = self.seq
                rec = {
                    "idx": seq_id - 1,
                    "source_index": cap_seq,
                    "image": "/api/live/frame.jpg?seq=%d" % seq_id,
                    "mode": mode,
                    "bbox_xywh": [float(v) for v in bbox] if bbox is not None else None,
                    "rectified_uv": [float(rect_uv[0]), float(rect_uv[1])] if rect_uv is not None else None,
                    "bearing_cam": bearing_cam,
                    "raw_depth_z": raw_depth_z,
                    "raw_rpy_deg": raw_rpy_deg,
                    "p_cam_m": state.p_cam.tolist() if result.initialized else None,
                    "filtered_rpy_deg": [float(math.degrees(a)) for a in R_to_rpy_xyz(state.R_local)] if result.initialized else None,
                    "R_cam_from_body": axes.tolist() if result.initialized else None,
                    "v_body_m_s": v_body if result.initialized else None,
                    "omega_body_rad_s": state.omega.tolist() if result.initialized else None,
                    "coasting": bool(result.coasting),
                    "initialized": bool(result.initialized),
                    "ms": {
                        "yolo": yolo_ms,
                        "lightfc": lightfc_ms,
                        "roi_prep": roi_prep_ms,
                        "pose": pose_ms,
                        "eskf": eskf_ms,
                        "total": total_ms,
                    },
                }
                ms_row = {
                    "yolo_ms": yolo_ms,
                    "lightfc_ms": lightfc_ms,
                    "roi_prep_ms": roi_prep_ms,
                    "pose_npu_ms": pose_ms if pose_key == "pose_npu_ms" else None,
                    "pose_ort_ms": pose_ms if pose_key == "pose_ort_ms" else None,
                    "eskf_ms": eskf_ms,
                    "total_ms": total_ms,
                }
                self.latest_jpeg = jpg_bytes
                self.latest_record = rec
                self.history.append(rec)
                self.ms_window.append(ms_row)


def make_handler(engine: LivePerceptionEngine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, body, ctype, status=200):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/health"):
                payload = engine.get_state_payload()
                body = json.dumps({
                    "ok": payload["ok"],
                    "seq": payload["seq"],
                    "effective_fps": round(payload["meta"]["effective_fps"], 1),
                    "track_only_fps": round(payload["meta"]["track_only_fps"], 1),
                    "mode": payload["latest"]["mode"] if payload["latest"] else "STARTING",
                }).encode("utf-8")
                self._send(body, "application/json; charset=utf-8")
            elif self.path.startswith("/live/state.json"):
                body = json.dumps(engine.get_state_payload(), allow_nan=False).encode("utf-8")
                self._send(body, "application/json; charset=utf-8")
            elif self.path.startswith("/live/frame.jpg"):
                _, jpg = engine.get_snapshot()
                if jpg is None:
                    self._send(b"No frame yet", "text/plain", 503)
                else:
                    self._send(jpg, "image/jpeg")
            else:
                self._send(b"Not found", "text/plain", 404)

        def do_POST(self):
            if self.path.startswith("/live/reset"):
                engine.request_reset()
                self._send(b'{"ok": true, "reset": true}', "application/json; charset=utf-8")
            else:
                self._send(b"Not found", "text/plain", 404)

    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="/dev/video11")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--rotation", type=int, default=180)
    p.add_argument("--camera", default=CAMERA)
    p.add_argument("--pose-backend", choices=["rknn", "ort"], default="rknn")
    p.add_argument("--pose-core", choices=["0", "012"], default="012")
    p.add_argument("--onnx", type=Path, default=ROOT / "models/C_v2.onnx")
    p.add_argument("--rknn", type=Path, default=ROOT / "models/C_v2_fp16.rknn")
    p.add_argument("--det-format", choices=["xyxy", "xywh"], default="xyxy")
    p.add_argument("--threshold", type=float, default=0.35)
    p.add_argument("--verify-interval", type=int, default=25)
    p.add_argument("--port", type=int, default=8770)
    args = p.parse_args()

    cam = LiveCameraCapture(args.device, args.width, args.height, args.rotation)
    cam.start()
    engine = LivePerceptionEngine(cam, args)
    engine.start()
    server = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(engine))
    print("RK3588 live 3D perception server ready on 0.0.0.0:%d" % args.port, flush=True)
    try:
        server.serve_forever()
    finally:
        engine.stop()
        cam.stop()


if __name__ == "__main__":
    main()
