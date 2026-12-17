"""Optional CPU adapter. Use python -B to keep upstream imports read-only."""
from contextlib import contextmanager
from functools import lru_cache
from threading import RLock
import numpy as np
from .eskf import DynamicRADESKF, DynamicRADObservation

_attention_lock = RLock()


@contextmanager
def _cpu_attention_scope(function, replacement):
    with _attention_lock:
        inherited = "apply" not in vars(function)
        original = vars(function).get("apply")
        function.apply = staticmethod(replacement)
        try:
            yield
        finally:
            if inherited:
                del function.apply
            else:
                function.apply = original


@lru_cache(maxsize=1)
def load_monouav3d_bundle():
    # Upstream's loader also installs a permanent patch and sets Torch threads.
    import torch
    import yaml
    from scripts.calib_3d_verify import UP, DEFAULT_CKPT, build_monouav3d
    cfg = yaml.safe_load((UP / "configs" / "monouav3d_real_val.yaml").read_text("utf-8"))
    cfg["model"]["pretrained"] = False
    model = build_monouav3d(cfg).cpu().eval()
    checkpoint = torch.load(str(DEFAULT_CKPT), map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return dict(model=model, cfg=cfg)


def _best_query(scores, indices, classes, threshold, maxima):
    valid = np.flatnonzero(np.isfinite(scores) & (indices >= 0))
    best = valid[np.argmax(scores[valid])] if valid.size else None
    score = float(scores[best]) if best is not None else 0.
    if maxima is not None:
        maxima.append(score)
    if best is None or score < threshold:
        return None
    return (*divmod(int(indices[best]), classes), score)


def _select_query(outputs, info, limit, threshold, maxima, nms):
    logits = outputs["pred_logits"]
    scores, indices = nms(logits.sigmoid(), outputs["pred_boxes"], info, limit)
    return _best_query(scores[0].numpy(), indices[0].numpy(), logits.shape[-1],
                       threshold, maxima)


def infer_frame(work_bgr, K_used, bundle, cls_threshold=.20, maxima=None):
    """Input must already be rectified, with corresponding pinhole intrinsics."""
    import cv2
    import torch
    from PIL import Image
    from scripts.calib_3d_verify import (get_affine_transform, decode_detections,
                                         MSDeformAttnFunction, _cpu_attention)
    from lib.helpers.decode_helper import nms_pytorch, box_ops
    model, cfg = bundle["model"], bundle["cfg"]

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

    with torch.inference_mode(), _cpu_attention_scope(MSDeformAttnFunction, _cpu_attention):
        outputs = model(*inputs)

    selected = _select_query(outputs, info, cfg["dataset"]["max_objs"],
                             cls_threshold, maxima, nms_pytorch)
    if selected is None:
        return None
    q, label, score = selected
    # Pack only the winning query in upstream decode_detections order.
    box6 = outputs["pred_boxes"][0, q]
    xywh = box_ops.box_xyxy_to_cxcywh(box_ops.box_cxcylrtb_to_xyxy(box6))
    z, log_sigma = outputs["pred_depth"][0, q, :2]
    row = np.concatenate(([label, score], xywh.numpy(), [float(z)],
                          *(outputs[key][0, q].numpy() for key in
                            ("pred_roll", "pred_pitch", "pred_yaw", "pred_3d_dim")),
                          box6[:2].numpy(), [float(torch.exp(-torch.exp(log_sigma)))]))
    annos = {}
    decode_detections(row[None, None], annos, None, info, K_tensor, cls_threshold)
    a = annos[0]
    i = 0
    box = a["pred_box2d"][i]
    pose = a["pred_box9d"][i]
    uv = inv @ np.r_[row[82:84]*net_size, 1.]
    return DynamicRADObservation(
        center_uv=uv, depth_z=float(row[6]), rpy_meas=pose[6:],
        roll_24=row[7:31], pitch_24=row[31:55], yaw_24=row[55:79],
        log_sigma_depth=float(outputs["pred_depth"][0, q, 1]),
        lwh=pose[3:6], box_wh_px=box[2:]-box[:2], box_2d=box,
        fx=K_used[0, 0], fy=K_used[1, 1], cx=K_used[0, 2], cy=K_used[1, 2],
        z_geo=float(outputs["pred_z_geo"][0, q, 0]),
        z_delta=float(outputs["pred_z_delta"][0, q, 0]),
        raw_prediction={"cls_score": score, **{key: a[key][i] for key in
                        ("pred_box9d", "pred_box2d", "pred_name", "confidence")}})


def run_sequence_comparison(frame_paths, timestamps, K, dist=None, *,
                            bundle=None, config=None, cls_threshold=.20, maxima=None):
    """Yield (rectified BGR, intrinsics, observation, result) without buffering video."""
    import cv2
    from scripts.calib_3d_verify import undistort_image_and_k
    bundle = bundle or load_monouav3d_bundle()
    tracker = DynamicRADESKF(config)
    last = None
    for path, t in zip(frame_paths, timestamps, strict=True):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read {path}")
        frame, camera = (image, K) if dist is None else undistort_image_and_k(image, K, dist)
        obs = infer_frame(frame, camera, bundle, cls_threshold, maxima)
        dt = 0. if last is None else t-last
        last = t
        result = tracker.step(obs, dt) if tracker.initialized or obs is not None else None
        yield frame, camera, obs, result
