"""Batch visual showcase of official MonoUAV3D across diverse local UAV datasets."""
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / "upstream" / "AntiUAV3D"
DEPS = ROOT.parent / "deps"
for p in (str(UP), str(DEPS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from lib.datasets.antiuav3d_real.image_geometry import get_affine_transform
from lib.helpers.decode_helper import decode_detections, extract_dets_from_outputs
from lib.models.monouav3d import build_monouav3d
from lib.models.monouav3d.ops.functions.ms_deform_attn_func import (
    MSDeformAttnFunction,
    ms_deform_attn_core_pytorch,
)

# Front face indices of the 8-corner 3D cube (x=+l/2 -> indices 4,5,6,7)
FRONT_EDGES = {(4, 5), (4, 6), (5, 7), (6, 7)}


def cpu_attention(value, shapes, level_start_index, locations, weights, im2col_step):
    return ms_deform_attn_core_pytorch(value, shapes, locations, weights)


def pick_sample_images():
    base = Path(r"D:\RflyDet\data\0-AirTarget")
    targets = [
        ("A2ATracking", base / "A2ATracking" / "video01"),
        ("DET-Fly", base / "DET-Fly"),
        ("DUT-Anti-UAV", base / "DUT Anti-UAV"),
        ("Purdue-U2U", base / "Purdue U2U"),
        ("UAV-Anti-UAV", base / "UAV-Anti-UAV"),
        ("vot_drone_flip", base / "vot_drone_flip"),
    ]
    picked = []
    for label, folder in targets:
        if not folder.exists():
            continue
        imgs = sorted(
            p for p in folder.rglob("*")
            if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
        )
        if not imgs:
            continue
        # Pick a middle frame to avoid empty intro frames
        chosen = imgs[min(len(imgs) // 3, len(imgs) - 1)]
        picked.append((label, chosen))
    return picked


def prepare_image(img_path: Path, cfg):
    raw = Image.open(img_path).convert("RGB")
    w, h = raw.size
    # Reasonable default focal length (~max(w, h)) when camera intrinsics are unknown
    fx = fy = float(max(w, h))
    cx, cy = w / 2.0, h / 2.0
    K = torch.tensor([[[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]], dtype=torch.float32)
    net = tuple(cfg["dataset"]["IM_RESIZE"])
    _, inv = get_affine_transform(np.array(raw.size) / 2.0, raw.size, net)
    img = raw.transform(net, Image.Transform.AFFINE, inv.flatten(), Image.Resampling.BILINEAR)
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
    inputs = (
        torch.from_numpy(x.transpose(2, 0, 1)).contiguous()[None],
        K,
        torch.tensor(inv[None], dtype=torch.float32),
        None,
        torch.tensor([raw.size]),
    )
    info = dict(
        img_size_raw=inputs[-1],
        img_size_net=[net],
        affine_inv=[inv],
        img_id=[0],
        im_path=[str(img_path)],
    )
    return raw, inputs, info


def draw_detections(raw: Image.Image, rows: np.ndarray, annos: dict, K: torch.Tensor, cls_thresh: float):
    a = annos[0]
    draw = ImageDraw.Draw(raw)
    w_img, h_img = raw.size
    lw = max(2, round(w_img / 550))
    # Map rows' 2D cls score (row[1]) alongside decoded boxes
    cls_scores = [float(r[1]) for r in rows[0] if int(r[0]) != -1 and r[1] >= cls_thresh]

    dets = []
    for idx, (label, comb_score, xyxy, box) in enumerate(
        zip(a["pred_name"], a["confidence"], a["pred_box2d"], a["pred_box9d"])
    ):
        cls_s = cls_scores[idx] if idx < len(cls_scores) else 0.0
        x, y, z, l, w, h, r, p, yaw = map(float, box)
        # Orange = 2D bbox
        draw.rectangle(xyxy.tolist(), outline="#ff8c00", width=lw)

        # Cyan / Gold-front = 3D projected bbox
        corners = np.array(list(itertools.product((-0.5, 0.5), repeat=3))) * [l, w, h]
        u, v, t = Rotation.from_euler("xyz", [r, p, yaw]).apply(corners).T
        cam = np.stack([v, -t, u], axis=1) + [x, y, z]
        projected = bool(min(l, w, h) > 0 and cam[:, 2].min() > 0)
        if projected:
            pts = cam @ K[0].numpy().T
            uv = pts[:, :2] / pts[:, 2:]
            for i in range(8):
                for bit in (1, 2, 4):
                    if not (i & bit):
                        j = i | bit
                        color = "#ffd700" if (i, j) in FRONT_EDGES else "#00e5ff"
                        draw.line([tuple(uv[i]), tuple(uv[j])], fill=color, width=lw)

        tag = f"cls={cls_s:.2f} z={z:.1f}m"
        tx, ty = max(4, xyxy[0]), max(4, xyxy[1] - 18)
        draw.text((tx, ty), tag, fill="#ffffff", stroke_width=2, stroke_fill="#000000")
        dets.append({
            "cls_score": round(cls_s, 4),
            "combined_score": float(comb_score),
            "xyxy": [round(float(v), 1) for v in xyxy],
            "z_m": round(z, 2),
            "lwh_m": [round(l, 2), round(w, 2), round(h, 2)],
            "rpy_deg": [round(np.degrees(r), 1), round(np.degrees(p), 1), round(np.degrees(yaw), 1)],
        })
    return dets


@torch.no_grad()
def main():
    out_dir = ROOT / "outputs" / "gallery"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)

    cfg = yaml.safe_load((UP / "configs" / "monouav3d_real_val.yaml").read_text("utf-8"))
    cfg["model"]["pretrained"] = False
    MSDeformAttnFunction.apply = staticmethod(cpu_attention)

    model = build_monouav3d(cfg).cpu().eval()
    ckpt = torch.load(ROOT / "checkpoints" / "monouav3d" / "val" / "checkpoint_best.pth",
                      map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"], strict=True)

    samples = pick_sample_images()
    cls_thresh = 0.25
    summary = []
    thumbs = []

    for label, img_path in samples:
        raw, inputs, info = prepare_image(img_path, cfg)
        t0 = time.perf_counter()
        outputs = model(*inputs)
        ms = (time.perf_counter() - t0) * 1000.0
        rows = extract_dets_from_outputs(outputs, info, cfg["dataset"]["max_objs"]).numpy()
        top1_cls = float(rows[0, 0, 1]) if rows.shape[1] > 0 else 0.0
        used_thresh = cls_thresh if top1_cls >= cls_thresh else max(0.05, top1_cls - 1e-4)
        annos = {}
        decode_detections(rows, annos, None, info, inputs[1], used_thresh)
        dets = draw_detections(raw, rows, annos, inputs[1], used_thresh)

        banner = f"{label} ({img_path.name}) | {raw.size[0]}x{raw.size[1]} | dets={len(dets)} (thr={used_thresh:.2f}, max_cls={top1_cls:.2f}) | {ms:.0f}ms"
        ImageDraw.Draw(raw).text((10, 10), banner, fill="#ffffff", stroke_width=2, stroke_fill="#000000")
        out_img = out_dir / f"{label}.png"
        raw.save(out_img)
        thumbs.append((label, raw.copy()))
        summary.append({
            "dataset": label,
            "source": str(img_path),
            "output": str(out_img),
            "size": list(raw.size),
            "forward_ms": round(ms, 1),
            "max_cls_score": round(top1_cls, 4),
            "threshold_used": round(used_thresh, 3),
            "detections": dets,
        })
        print(banner, flush=True)

    # Compose 2x3 contact sheet
    cell_w, cell_h = 640, 360
    cols = 2
    rows_n = (len(thumbs) + cols - 1) // cols
    grid = Image.new("RGB", (cols * cell_w, rows_n * cell_h), (15, 23, 42))
    for i, (_, im) in enumerate(thumbs):
        im_fit = im.resize((cell_w, cell_h), Image.Resampling.BILINEAR)
        grid.paste(im_fit, ((i % cols) * cell_w, (i // cols) * cell_h))
    grid_path = out_dir / "grid_overview.png"
    grid.save(grid_path)

    (out_dir / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SAVED_GRID:", grid_path)


if __name__ == "__main__":
    main()
