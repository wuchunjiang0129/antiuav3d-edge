"""Offline MonoUAV3D CPU smoke test. Run from the isolated project root."""
import argparse
from collections import Counter
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import statistics
import sys
import time
import warnings

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / "upstream/AntiUAV3D"
OUT = ROOT / "outputs/baseline_smoke"
OFFICIAL = ROOT / "checkpoints/monouav3d/val/checkpoint_best.pth"
SIZE = 501300040
SHA = "6cc727565f5ae4739f61292ef8b4cbb203604a04c9e99e7467337e0ec17d5ff9"
sys.path[:0] = [str(UP), str(ROOT / "deps")]
sys.path.append(r"D:\RflyDet\deps")
os.environ["TORCH_HOME"] = str(ROOT / "outputs/torch")
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
import torch
from torch import nn
import torchvision
import yaml
from lib.models.monouav3d import build_monouav3d
from lib.models.monouav3d.ops.functions.ms_deform_attn_func import (
    MSDeformAttnFunction, ms_deform_attn_core_pytorch)
from lib.datasets.antiuav3d_real.image_geometry import get_affine_transform
from lib.helpers.decode_helper import extract_dets_from_outputs, decode_detections

# Only the current Python process uses this replacement. Keep the six-argument ABI.
def cpu_attention(value, shapes, starts, locations, weights, step):
    return ms_deform_attn_core_pytorch(value, shapes, locations, weights)


def local_file(name):
    path = Path(name).resolve(strict=True)
    if not path.is_relative_to(ROOT) or not path.is_file():
        raise ValueError("Expected a file inside the isolated workspace")
    return path


def load_weights(model, path):
    meta = {"mode": "random", "official_bytes_at_start":
            OFFICIAL.stat().st_size if OFFICIAL.exists() else None}
    if path is None:
        return meta
    size = path.stat().st_size
    meta.update(path=str(path), bytes=size)
    if path == OFFICIAL and size < SIZE:
        print("Download incomplete. Using seeded random weights.")
        return meta
    if path == OFFICIAL and size != SIZE:
        raise ValueError("Unexpected official checkpoint size")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if path == OFFICIAL and digest != SHA:
            raise ValueError("Official checkpoint SHA-256 mismatch")
        stream.seek(0)
        # Historical training metadata may require pickle. Only trust the pinned hash.
        ckpt = torch.load(stream, map_location="cpu", weights_only=digest != SHA)
    state = ckpt.get("model_state", ckpt.get("model", ckpt.get("state_dict", ckpt)))
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=True)
    return dict(meta, mode="checkpoint", sha256=digest)


def group(name):
    if "bbox_embed" in name:
        return "bbox_embed"
    for prefix in ("det2d_transformer.encoder", "det2d_transformer.decoder",
                   "det3d_transformer.decoder", "depth_predictor.depth_encoder"):
        if name.startswith(prefix + ".") or name == prefix:
            return prefix
    return name.split(".")[0]


def profile(model, inputs):
    params, trainable, macs, calls = Counter(), Counter(), Counter(), Counter()
    for name, p in model.named_parameters():
        params[group(name)] += p.numel()
        if p.requires_grad:
            trainable[group(name)] += p.numel()
    total = sum(p.numel() for p in model.parameters())
    assert sum(params.values()) == total
    handles = []

    def hook(name):
        def count(layer, args, output):
            key = group(name)
            if isinstance(layer, nn.MultiheadAttention):
                # All official MHA modules use sequence-first and equal Q/K/V widths.
                q, b, d = args[0].shape
                k = args[1].shape[0]
                macs[key] += b * ((2*q + 2*k)*d*d + 2*q*k*d)
            else:
                macs[key] += output.numel() * layer.weight[0].numel()
            calls[type(layer).__name__] += 1
        return count

    for name, layer in model.named_modules():
        if isinstance(layer, (nn.Conv2d, nn.Linear, nn.MultiheadAttention)):
            handles.append(layer.register_forward_hook(hook(name)))
    try:
        model(*inputs)  # instrumented warm-up only
    finally:
        for h in handles:
            h.remove()
    print("Module                                Parameters          MACs")
    for key in sorted(params):
        print(f"{key:36s} {params[key]:11,d} {macs[key]:15,d}")
    print(f"{'TOTAL':36s} {total:11,d} {sum(macs.values()):15,d}")
    print("Trainable", sum(trainable.values()), "Frozen", total - sum(trainable.values()))
    return dict(parameters=params, trainable_by_group=trainable, total=total, trainable=sum(
        p.numel() for p in model.parameters() if p.requires_grad),
        macs={k: macs[k] for k in params}, total_macs=sum(macs.values()), calls=calls)


def prepare(args, cfg):
    raw = Image.open(args.image).convert("RGB") if args.image else Image.new(
        "RGB", tuple(cfg["dataset"]["IM_SIZE"]), (124, 116, 104))
    w, h = raw.size
    fx, fy, cx, cy = args.intrinsics or (w, w, w/2, h/2)
    if min(fx, fy) <= 0 or not np.isfinite([fx, fy, cx, cy]).all():
        raise ValueError("Expected finite camera parameters and positive focal lengths")
    K = torch.tensor([[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]], dtype=torch.float32)
    net = tuple(cfg["dataset"]["IM_RESIZE"])
    _, inv = get_affine_transform(np.array(raw.size)/2, raw.size, net)
    img = raw.transform(net, Image.Transform.AFFINE, inv.flatten(), Image.Resampling.BILINEAR)
    x = np.asarray(img, dtype=np.float32) / 255
    x = (x - np.float32([.485, .456, .406])) / np.float32([.229, .224, .225])
    inputs = (torch.from_numpy(x.transpose(2, 0, 1)).contiguous()[None], K,
              torch.tensor(inv[None], dtype=torch.float32), None, torch.tensor([raw.size]))
    info = dict(img_size_raw=inputs[-1], img_size_net=[net], affine_inv=[inv],
                img_id=[0], im_path=[str(args.image or "synthetic")])
    return raw, inputs, info


def decode(outputs, info, K, threshold, max_objs, raw):
    rows = extract_dets_from_outputs(outputs, info, max_objs).numpy()
    annos = {}
    decode_detections(rows, annos, None, info, K, threshold)
    a = annos[0]
    draw = ImageDraw.Draw(raw)
    results = []
    for label, score, xyxy, box in zip(a["pred_name"], a["confidence"],
                                      a["pred_box2d"], a["pred_box9d"]):
        x, y, z, l, w, h, r, p, yaw = map(float, box)
        item = dict(class_id=int(label), score=float(score), xyxy_px=xyxy.tolist(),
                    box3d=dict(x=x, y=y, z=z, w=w, h=h, l=l, roll=r, pitch=p, yaw=yaw))
        draw.rectangle(xyxy.tolist(), outline="orange", width=2)
        corners = np.array(list(itertools.product((-0.5, 0.5), repeat=3))) * [l, w, h]
        u, v, t = Rotation.from_euler("xyz", [r, p, yaw]).apply(corners).T
        cam = np.stack([v, -t, u], axis=1) + [x, y, z]
        item["projected"] = bool(min(l, w, h) > 0 and cam[:, 2].min() > 0)
        if item["projected"]:
            pts = cam @ K[0].numpy().T
            uv = pts[:, :2] / pts[:, 2:]
            item["corners_px"] = uv.tolist()
            for i in range(8):
                for bit in (1, 2, 4):
                    if not i & bit:
                        draw.line([tuple(uv[i]), tuple(uv[i | bit])], fill="cyan", width=2)
        results.append(item)
        print(json.dumps({k: v for k, v in item.items() if k != "corners_px"}))
    return results


KEYS = ("pred_logits", "pred_boxes", "pred_3d_dim", "pred_depth",
        "pred_roll", "pred_pitch", "pred_yaw")


class Export(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, K, inv, size):
        out = self.model(x, K, inv, None, size)
        return tuple(out[k] for k in KEYS)


def check_graph(model, inputs, outputs):
    report = {"rknn": "static audit only; no RKNN conversion or board test",
              "native_extension": "MSDeformAttnFunction replaced by torch grid_sample",
              "opset": 17}
    try:
        import onnx
        buf = io.BytesIO()
        values = tuple(x for x in inputs if x is not None)
        names = ["image", "K", "inverse", "size"]
        with warnings.catch_warnings(record=True) as caught:
            torch.onnx.export(Export(model).eval(), values, buf, input_names=names,
                              output_names=list(KEYS), opset_version=17, dynamo=False)
        report["trace_warning_count"] = len(caught)
        graph = onnx.load_model_from_string(buf.getvalue())
        onnx.checker.check_model(graph)
        ops = Counter(n.op_type for n in graph.graph.node)
        report["unsupported_2_3_2"] = {k: ops[k] for k in (
            "GridSample", "CumSum", "Einsum", "ReduceLogSumExp") if ops[k]}
        report["conditional"] = {"If": "constant input only", "RoiAlign": "average, batch 1"}
        report.update(onnx="checker passed", operators=ops,
                      review={k: ops[k] for k in ("GridSample", "RoiAlign", "ScatterND",
                              "Sin", "Cos", "ReduceLogSumExp", "InstanceNormalization")})
        del graph
        import onnxruntime as ort
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = torch.get_num_threads()
        session = ort.InferenceSession(buf.getvalue(), opt, providers=["CPUExecutionProvider"])
        feed = dict(zip(names, values))
        result = session.run(None, {i.name: feed[i.name].numpy() for i in session.get_inputs()})
        report["ort_max_abs"] = {k: float(np.abs(v - outputs[k].numpy()).max())
                                 for k, v in zip(KEYS, result)}
        report["ort_close"] = all(np.allclose(v, outputs[k].numpy(), atol=1e-4, rtol=1e-3)
                                  for k, v in zip(KEYS, result))
    except Exception as exc:
        report["probe_error"] = f"{type(exc).__name__}: {str(exc)[:1200]}"
    return report


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=local_file)
    parser.add_argument("--image", type=local_file)
    parser.add_argument("--intrinsics", type=float, nargs=4, metavar=("FX", "FY", "CX", "CY"))
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.runs, args.threads) < 1:
        parser.error("runs and threads must be positive")
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    cfg = yaml.safe_load((UP / "configs/monouav3d_real_val.yaml").read_text("utf-8"))
    cfg["model"]["pretrained"] = False
    torch.manual_seed(cfg["random_seed"])
    MSDeformAttnFunction.apply = staticmethod(cpu_attention)
    model = build_monouav3d(cfg).cpu().eval()
    weights = load_weights(model, args.checkpoint)
    print(weights)
    raw, inputs, info = prepare(args, cfg)
    report = profile(model, inputs)
    elapsed = []
    for _ in range(args.runs):
        start = time.perf_counter()
        outputs = model(*inputs)
        elapsed.append((time.perf_counter() - start) * 1000)
        for key in KEYS:
            if not torch.isfinite(outputs[key]).all():
                raise FloatingPointError(key)
    threshold = cfg["tester"]["threshold"] if args.threshold is None else args.threshold
    detections = decode(outputs, info, inputs[1], threshold, cfg["dataset"]["max_objs"], raw)
    status = f"{weights['mode']} | {info['im_path'][0] == 'synthetic' and 'synthetic' or 'image'} | {len(detections)} detections"
    if args.intrinsics is None:
        status += " | assumed K"
    ImageDraw.Draw(raw).text((8, 8), status, fill="white", stroke_width=2, stroke_fill="black")
    raw.save(OUT / "overlay.png")
    report.update(python=sys.version, executable=sys.executable, torch=torch.__version__,
                  torchvision=torchvision.__version__, device="cpu", threads=args.threads,
                  weights=weights, image=info["im_path"][0], intrinsic=inputs[1][0].tolist(),
                  assumed_K=args.intrinsics is None, threshold=threshold, input=list(inputs[0].shape),
                  shapes={k: list(outputs[k].shape) for k in KEYS}, finite=True,
                  forward_ms=elapsed, median_ms=statistics.median(elapsed),
                  units="original pixels, camera metres, xyz Euler radians", detections=detections)
    print(status, "forward ms", elapsed, "median", report["median_ms"])
    report["compatibility"] = check_graph(model, inputs, outputs)
    print(report["compatibility"])
    path = OUT / "profile.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()

