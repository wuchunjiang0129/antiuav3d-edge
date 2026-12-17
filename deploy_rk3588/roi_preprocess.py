from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .dynamic_rad_core import DynamicRADObservation
else:
    from dynamic_rad_core import DynamicRADObservation

ROOT = Path(__file__).resolve().parent
CONTRACT = json.loads((ROOT / "contract.json").read_text())


def rectify_box_center_and_size(bbox_xywh, K, dist):
    """Return (u, v, width, height) for a top-left xywh box."""
    x, y, w, h = map(float, bbox_xywh)
    if not np.isfinite([x, y, w, h]).all() or min(w, h) <= 0:
        raise ValueError("Expected finite positive box dimensions")
    u, v = x + w/2, y + h/2
    if dist is None or not np.any(dist):
        return u, v, w, h
    K = np.asarray(K, np.float64)
    pts = np.array([[u, v], [x, v], [x+w, v], [u, y], [u, y+h]])
    p = cv2.undistortPoints(pts[:, None], K, np.asarray(dist, float), P=K)[:, 0]
    return p[0, 0], p[0, 1], abs(p[2, 0]-p[1, 0]), abs(p[4, 1]-p[3, 1])


def build_roi_and_metadata(image_bgr, bbox_xywh, K, dist=None, fast_crop=True):
    K = np.asarray(K, np.float64)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u, v, w, h = rectify_box_center_and_size(bbox_xywh, K, dist)
    if fast_crop:
        x, y, raw_w, raw_h = map(float, bbox_xywh)
        side = max(128, int(round(128.0 * max(1.0, max(raw_w, raw_h) / 112.0))))
        left = round(x + (raw_w - side) / 2)
        top = round(y + (raw_h - side) / 2)
        height, width = image_bgr.shape[:2]
        # Keep one edge pixel even when the entire window is outside the image.
        x0 = min(width - 1, max(0, left))
        y0 = min(height - 1, max(0, top))
        x1 = max(1, min(width, left + side))
        y1 = max(1, min(height, top + side))
        patch = image_bgr[y0:y1, x0:x1]
        if patch.shape[:2] != (side, side):
            pad_x = min(side - 1, x0 - left) if left < 0 else 0
            pad_y = min(side - 1, y0 - top) if top < 0 else 0
            patch = cv2.copyMakeBorder(patch, pad_y, side - (y1-y0) - pad_y,
                                       pad_x, side - (x1-x0) - pad_x, cv2.BORDER_REPLICATE)
        if side > 128:
            patch = cv2.resize(patch, (128, 128), interpolation=cv2.INTER_AREA)
    else:
        step = max(1., max(w, h)/112.)
        # Sample the rectified window directly from the distorted source.
        n = int(np.ceil(128*step))
        grid = (np.arange(n, dtype=np.float32)-(n-1)/2)*(128*step/n)
        X, Y = np.meshgrid(grid+u, grid+v)
        if dist is not None and np.any(dist):
            pts = np.stack(((X-cx)/fx, (Y-cy)/fy, np.ones_like(X)), axis=-1)
            zero = np.zeros(3)
            xy, _ = cv2.projectPoints(pts.reshape(-1, 3), zero, zero, K, np.asarray(dist, float))
            X, Y = cv2.split(xy.reshape(n, n, 2).astype(np.float32))
        patch = cv2.remap(image_bgr, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if step > 1:
            patch = cv2.resize(patch, (128, 128), interpolation=cv2.INTER_AREA)
    roi = (patch.astype(np.float32)-120.)/64.
    w, h = max(w, 1.), max(h, 1.)
    meta = np.array([[(u-cx)/fx, (v-cy)/fy, np.log(w/40), np.log(h/40), .47*fx/w]], np.float32)
    return np.ascontiguousarray(roi.transpose(2, 0, 1)[None]), meta, (u, v)


def validate(values, key):
    spec = CONTRACT[key]
    if len(values) != len(spec):
        raise ValueError("Wrong tensor count for " + key)
    for a, (name, shape) in zip(values, spec):
        if a.dtype != np.float32 or list(a.shape) != shape or not np.isfinite(a).all():
            raise ValueError("Invalid tensor " + name)


def outputs_to_observation(outputs, metadata_1x5, rectified_uv, K):
    validate(outputs, "outputs")
    roll, pitch, yaw, depth = outputs
    K = np.asarray(K)
    return DynamicRADObservation(center_uv=tuple(rectified_uv),
        depth_z=float(metadata_1x5[0, 4])+float(depth[0, 0]),
        log_sigma_depth=float(depth[0, 1]), roll_24=roll[0], pitch_24=pitch[0], yaw_24=yaw[0],
        fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2])
