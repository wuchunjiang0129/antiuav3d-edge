"""Step 1 reusable API: calibrated real-camera MonoUAV3D 3D distance & pose verification.

Core function:
    verify_monouav3d_frame(
        image_bgr,
        calib_path="D:/RflyDet/antiuav3d/configs/camera_calib.yaml",
        cls_threshold=0.20,
        true_distance_m=None,
        undistort=True,
        save_dir=None,
        model_bundle=None,
    )
"""
import argparse
from datetime import datetime
import itertools
import json
from pathlib import Path
import sys
import time
from urllib.request import urlopen

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / "upstream" / "AntiUAV3D"
DEPS = ROOT.parent / "deps"
DEFAULT_CALIB = ROOT / "configs" / "camera_calib.yaml"
DEFAULT_CKPT = ROOT / "checkpoints" / "monouav3d" / "val" / "checkpoint_best.pth"
DEFAULT_OUT = ROOT / "outputs" / "calib_verify"

for _p in (str(UP), str(DEPS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from lib.datasets.antiuav3d_real.image_geometry import get_affine_transform
from lib.helpers.decode_helper import decode_detections, extract_dets_from_outputs
from lib.models.monouav3d import build_monouav3d
from lib.models.monouav3d.ops.functions.ms_deform_attn_func import (
    MSDeformAttnFunction,
    ms_deform_attn_core_pytorch,
)

FRONT_EDGES = {(4, 5), (4, 6), (5, 7), (6, 7)}
_CACHED_BUNDLE = None


def _cpu_attention(value, shapes, level_start_index, locations, weights, im2col_step):
    return ms_deform_attn_core_pytorch(value, shapes, locations, weights)


def load_camera_calib(calib_path=DEFAULT_CALIB, target_size=None):
    """Load camera K and distortion coefficients, scaling K automatically if image size differs."""
    data = yaml.safe_load(Path(calib_path).read_text(encoding="utf-8"))
    intr = data["intrinsics"]
    cal_w, cal_h = [int(v) for v in data["image_size"]]
    K = np.array([
        [float(intr["fx"]), 0.0, float(intr["cx"])],
        [0.0, float(intr["fy"]), float(intr["cy"])],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    dist = np.array(data["dist_coeffs"], dtype=np.float64)

    if target_size is not None:
        w, h = int(target_size[0]), int(target_size[1])
        if (w, h) != (cal_w, cal_h):
            sx, sy = w / float(cal_w), h / float(cal_h)
            K[0, 0] *= sx
            K[0, 2] *= sx
            K[1, 1] *= sy
            K[1, 2] *= sy
    return {
        "K": K,
        "dist": dist,
        "calib_size": (cal_w, cal_h),
        "rotation_deg": int(data.get("rotation_deg", 0)),
        "meta": data,
    }


def undistort_image_and_k(image_bgr: np.ndarray, K: np.ndarray, dist: np.ndarray, alpha: float = 0.0):
    """Undistort a wide-angle image and return the exact matching pinhole camera matrix K_new."""
    h, w = image_bgr.shape[:2]
    K_new, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), alpha, (w, h))
    undist_bgr = cv2.undistort(image_bgr, K, dist, None, K_new)
    return undist_bgr, K_new


def load_monouav3d_bundle(checkpoint_path=DEFAULT_CKPT, threads: int = 4):
    """Load official MonoUAV3D once and reuse across frames."""
    global _CACHED_BUNDLE
    ckpt_path = Path(checkpoint_path).resolve()
    if _CACHED_BUNDLE is not None and _CACHED_BUNDLE["checkpoint"] == str(ckpt_path):
        return _CACHED_BUNDLE

    torch.set_num_threads(threads)
    cfg = yaml.safe_load((UP / "configs" / "monouav3d_real_val.yaml").read_text("utf-8"))
    cfg["model"]["pretrained"] = False
    MSDeformAttnFunction.apply = staticmethod(_cpu_attention)
    model = build_monouav3d(cfg).cpu().eval()
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"], strict=True)
    _CACHED_BUNDLE = {"model": model, "cfg": cfg, "checkpoint": str(ckpt_path)}
    return _CACHED_BUNDLE


def capture_rk3588_snapshot(snapshot_url: str = "http://192.168.1.131:8768/snapshot.jpg", timeout: float = 5.0):
    """Grab a clean rotated 1280x720 BGR frame from the RK3588 camera stream server."""
    with urlopen(snapshot_url, timeout=timeout) as resp:
        buf = np.frombuffer(resp.read(), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to decode JPEG from {snapshot_url}")
    return img


@torch.no_grad()
def verify_monouav3d_frame(
    image_bgr: np.ndarray,
    calib_path=DEFAULT_CALIB,
    checkpoint_path=DEFAULT_CKPT,
    cls_threshold: float = 0.20,
    true_distance_m=None,
    undistort: bool = True,
    save_dir=None,
    model_bundle=None,
):
    """Run calibrated MonoUAV3D 3D detection on a single BGR frame and optionally save artifacts.

    Returns:
        dict with keys: timestamp, image_size, K_used, undistorted, forward_ms, max_cls_score,
        threshold_used, true_distance_m, detections, saved_files, overlay_bgr.
    """
    if image_bgr is None or image_bgr.ndim != 3:
        raise ValueError("image_bgr must be a valid HxWx3 BGR numpy array")

    bundle = model_bundle or load_monouav3d_bundle(checkpoint_path)
    model, cfg = bundle["model"], bundle["cfg"]
    h_raw, w_raw = image_bgr.shape[:2]

    calib = load_camera_calib(calib_path, target_size=(w_raw, h_raw))
    if undistort:
        work_bgr, K_used = undistort_image_and_k(image_bgr, calib["K"], calib["dist"], alpha=0.0)
    else:
        work_bgr, K_used = image_bgr.copy(), calib["K"].copy()

    work_rgb = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2RGB)
    raw_pil = Image.fromarray(work_rgb)
    w, h = raw_pil.size
    K_tensor = torch.tensor(K_used[None], dtype=torch.float32)

    net_size = tuple(cfg["dataset"]["IM_RESIZE"])
    _, inv = get_affine_transform(np.array([w, h]) / 2.0, (w, h), net_size)
    net_img = raw_pil.transform(net_size, Image.Transform.AFFINE, inv.flatten(), Image.Resampling.BILINEAR)
    x = np.asarray(net_img, dtype=np.float32) / 255.0
    x = (x - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
    inputs = (
        torch.from_numpy(x.transpose(2, 0, 1)).contiguous()[None],
        K_tensor,
        torch.tensor(inv[None], dtype=torch.float32),
        None,
        torch.tensor([[w, h]]),
    )
    info = {
        "img_size_raw": inputs[-1],
        "img_size_net": [net_size],
        "affine_inv": [inv],
        "img_id": [0],
        "im_path": ["live_capture"],
    }

    t0 = time.perf_counter()
    outputs = model(*inputs)
    forward_ms = (time.perf_counter() - t0) * 1000.0

    rows = extract_dets_from_outputs(outputs, info, cfg["dataset"]["max_objs"]).numpy()
    max_cls = float(rows[0, 0, 1]) if rows.shape[1] > 0 else 0.0
    used_thr = float(cls_threshold)

    annos = {}
    decode_detections(rows, annos, None, info, K_tensor, used_thr)
    a = annos[0]
    cls_scores = [float(r[1]) for r in rows[0] if int(r[0]) != -1 and r[1] >= used_thr]

    draw = ImageDraw.Draw(raw_pil)
    lw = max(2, round(w / 520))
    detections = []

    for idx, (label, comb_score, xyxy, box) in enumerate(
        zip(a["pred_name"], a["confidence"], a["pred_box2d"], a["pred_box9d"])
    ):
        cls_s = cls_scores[idx] if idx < len(cls_scores) else 0.0
        bx, by, bz, bl, bw, bh, br, bp, byaw = map(float, box)
        # Orange = 2D bbox
        draw.rectangle(xyxy.tolist(), outline="#ff8c00", width=lw)

        # Cyan / gold-front = 3D projected wireframe
        corners = np.array(list(itertools.product((-0.5, 0.5), repeat=3))) * [bl, bw, bh]
        u, v, t = Rotation.from_euler("xyz", [br, bp, byaw]).apply(corners).T
        cam = np.stack([v, -t, u], axis=1) + [bx, by, bz]
        projected = bool(min(bl, bw, bh) > 0 and cam[:, 2].min() > 0)
        if projected:
            pts = cam @ K_used.T
            uv = pts[:, :2] / pts[:, 2:]
            for i in range(8):
                for bit in (1, 2, 4):
                    if not (i & bit):
                        j = i | bit
                        col = "#ffd700" if (i, j) in FRONT_EDGES else "#00e5ff"
                        draw.line([tuple(uv[i]), tuple(uv[j])], fill=col, width=lw)

        err_m = None
        err_pct = None
        if true_distance_m is not None and true_distance_m > 0:
            err_m = round(bz - float(true_distance_m), 3)
            err_pct = round(abs(err_m) / float(true_distance_m) * 100.0, 2)
            tag = f"cls={cls_s:.2f} Z={bz:.2f}m (GT {true_distance_m:.2f}m, err {err_m:+.2f}m/{err_pct:.1f}%)"
        else:
            tag = f"cls={cls_s:.2f} Z={bz:.2f}m R/P/Y={np.degrees(br):.0f}/{np.degrees(bp):.0f}/{np.degrees(byaw):.0f}"

        tx, ty = max(4, xyxy[0]), max(28, xyxy[1] - 20)
        draw.text((tx, ty), tag, fill="#ffffff", stroke_width=2, stroke_fill="#000000")

        detections.append({
            "class_id": int(label),
            "cls_score": round(cls_s, 4),
            "combined_score": float(comb_score),
            "xyxy_px": [round(float(val), 1) for val in xyxy],
            "box_h_px": round(float(xyxy[3] - xyxy[1]), 1),
            "xyz_m": [round(bx, 3), round(by, 3), round(bz, 3)],
            "z_m": round(bz, 3),
            "lwh_m": [round(bl, 3), round(bw, 3), round(bh, 3)],
            "rpy_deg": [round(np.degrees(br), 1), round(np.degrees(bp), 1), round(np.degrees(byaw), 1)],
            "error_m": err_m,
            "error_pct": err_pct,
        })

    banner = (
        f"Calib K fx={K_used[0,0]:.1f} fy={K_used[1,1]:.1f} | {w}x{h} | "
        f"dets={len(detections)} (thr={used_thr:.2f}, max_cls={max_cls:.2f}) | {forward_ms:.0f}ms"
    )
    draw.text((10, 8), banner, fill="#ffffff", stroke_width=2, stroke_fill="#000000")
    overlay_bgr = cv2.cvtColor(np.asarray(raw_pil), cv2.COLOR_RGB2BGR)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    saved_files = {}
    if save_dir is not None:
        out_path = Path(save_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        raw_f = out_path / "raw.jpg"
        undist_f = out_path / "undistorted.jpg"
        ov_f = out_path / "overlay.png"
        json_f = out_path / "result.json"
        cv2.imwrite(str(raw_f), image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        cv2.imwrite(str(undist_f), work_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        cv2.imwrite(str(ov_f), overlay_bgr)
        saved_files = {
            "dir": str(out_path),
            "raw": str(raw_f),
            "undistorted": str(undist_f),
            "overlay": str(ov_f),
            "json": str(json_f),
        }

    result = {
        "timestamp": ts,
        "image_size": [w, h],
        "undistorted": bool(undistort),
        "K_used": [[round(float(v), 3) for v in row] for row in K_used],
        "forward_ms": round(forward_ms, 1),
        "max_cls_score": round(max_cls, 4),
        "threshold_used": used_thr,
        "true_distance_m": float(true_distance_m) if true_distance_m is not None else None,
        "detections": detections,
        "saved_files": saved_files,
    }
    if save_dir is not None:
        Path(saved_files["json"]).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    result["overlay_bgr"] = overlay_bgr
    return result


def main():
    parser = argparse.ArgumentParser(description="Step 1 calibrated MonoUAV3D 3D distance check")
    parser.add_argument("--image", type=Path, help="Local image path; omit to capture from RK3588 snapshot URL")
    parser.add_argument("--snapshot-url", default="http://192.168.1.131:8768/snapshot.jpg")
    parser.add_argument("--calib", type=Path, default=DEFAULT_CALIB)
    parser.add_argument("--threshold", type=float, default=0.20)
    parser.add_argument("--true-distance", type=float, default=None, help="Tape-measured true distance in meters")
    parser.add_argument("--no-undistort", action="store_true")
    parser.add_argument("--save-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.image:
        img = cv2.imread(str(args.image))
        if img is None:
            raise SystemExit(f"Cannot read image: {args.image}")
    else:
        img = capture_rk3588_snapshot(args.snapshot_url)

    save_dir = args.save_dir or (DEFAULT_OUT / datetime.now().strftime("%Y%m%d_%H%M%S"))
    res = verify_monouav3d_frame(
        img,
        calib_path=args.calib,
        cls_threshold=args.threshold,
        true_distance_m=args.true_distance,
        undistort=not args.no_undistort,
        save_dir=save_dir,
    )
    res.pop("overlay_bgr", None)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
