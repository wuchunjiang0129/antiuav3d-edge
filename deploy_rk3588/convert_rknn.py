from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter_ns
import cv2
import numpy as np

if __package__:
    from .pose_runtime import ROOT, Ort, Npu, checked, digest, stats, validate
    from .roi_preprocess import build_roi_and_metadata, CONTRACT
    from .rk3588_e2e_pipeline import camera, CAMERA, Board, frames, RECORDING
else:
    from pose_runtime import ROOT, Ort, Npu, checked, digest, stats, validate
    from roi_preprocess import build_roi_and_metadata, CONTRACT
    from rk3588_e2e_pipeline import camera, CAMERA, Board, frames, RECORDING


def convert(args):
    from rknn.api import RKNN
    rk = RKNN()
    try:
        checked(rk.config(target_platform="rk3588"), "config")
        checked(rk.load_onnx(model=str(args.onnx), inputs=["roi", "metadata"],
                             input_size_list=[[1, 3, 128, 128], [1, 5]]), "load_onnx")
        checked(rk.build(do_quantization=False), "build")
        checked(rk.export_rknn(str(args.out)), "export")
    finally:
        rk.release()


def verify_and_time(path, cases, layout, core):
    engine = Npu(path, core, layout)
    try:
        errors = {}
        for label, inputs, expected in cases:
            actual = engine(*inputs)
            validate(actual, "outputs")
            errors[label] = {}
            for (name, _), ref, got in zip(CONTRACT["outputs"], expected, actual):
                errors[label][name] = float(np.max(np.abs(ref-got)))
                np.testing.assert_allclose(got, ref, atol=.05, rtol=.02, err_msg=label+"/"+name)
        for _ in range(100):
            engine(*inputs)
        times = []
        for _ in range(200):
            start = perf_counter_ns()
            engine(*inputs)
            times.append((perf_counter_ns()-start)/1e6)
        return dict(max_abs_error=errors, latency_ms=stats(times), warmup=100, timed=200)
    finally:
        engine.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", type=Path, default=ROOT/"models/C_v2.onnx")
    p.add_argument("--out", type=Path, default=ROOT/"models/C_v2_fp16.rknn")
    p.add_argument("--real-image", help="Upright calibrated BGR image file")
    p.add_argument("--bbox", nargs=4, type=float)
    p.add_argument("--recording", default=RECORDING)
    p.add_argument("--det-format", choices=["xyxy","xywh"], default="xyxy")
    p.add_argument("--camera", default=CAMERA)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sidecar = Path(str(args.out)+".meta.json")
    sidecar.unlink(missing_ok=True)
    # Build RKNN before importing rknnlite (rknnlite mutates logging levels and breaks torch import in rknn.api)
    convert(args)
    images = ([cv2.imread(args.real_image)] if args.real_image
              else frames(args.recording, 1275, 150))
    board = Board(args.det_format) if args.bbox is None else None
    try:
        for image in images:
            if image is None:
                raise ValueError("Cannot read real image")
            bbox = board.detect(image) if board else args.bbox
            if bbox is not None:
                break
        else:
            raise ValueError("No detection for parity. Supply --real-image and --bbox")
    finally:
        if board:
            board.close()
    real = build_roi_and_metadata(image, bbox, *camera(args.camera))[:2]
    rng = np.random.default_rng(3588)
    reference = Ort(args.onnx)
    cases = []
    for i in range(3):
        random_inputs = (rng.uniform(-1.875, 2.11, real[0].shape).astype(np.float32),
                         rng.uniform([-.6,-.4,-1,-1,3], [.6,.4,1,1,25], (1,5)).astype(np.float32))
        cases.append(("random%d" % i, random_inputs))
    cases.append(("real", real))
    cases = [(label, inputs, reference(*inputs)) for label, inputs in cases]
    for _, inputs, outputs in cases:
        validate(inputs, "inputs")
        validate(outputs, "outputs")
    reference.close()
    failures = []
    for layout in ("nchw", "nhwc"):
        try:
            results = {core: verify_and_time(args.out, cases, layout, core) for core in ("0", "012")}
        except Exception as exc:
            failures.append(layout + ": " + str(exc))
            print(failures[-1])
            continue
        report = dict(roi_layout=layout, sha256=digest(args.out), onnx_sha256=digest(args.onnx),
                      benchmarks=results, atol=.05, rtol=.02, failed_attempts=failures)
        data = json.dumps(report, indent=2, allow_nan=False)
        sidecar.write_text(data)
        print(data)
        return
    raise RuntimeError("No verified layout: " + repr(failures))


if __name__ == "__main__":
    main()
