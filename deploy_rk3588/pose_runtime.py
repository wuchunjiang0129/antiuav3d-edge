from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
import numpy as np

if __package__:
    from .roi_preprocess import CONTRACT, ROOT, validate
else:
    from roi_preprocess import CONTRACT, ROOT, validate


def stats(values):
    if not values:
        return None
    return dict(p50=float(np.median(values)), mean=float(np.mean(values)),
                p95=float(np.percentile(values, 95)))


class Ort:
    def __init__(self, path):
        try:
            import onnxruntime as ort
        except ModuleNotFoundError as exc:
            if exc.name != "onnxruntime" or sys.platform != "win32":
                raise
            sys.path.append(str(ROOT.parents[1] / "deps"))
            import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        for key, tensors in (("inputs", self.session.get_inputs()), ("outputs", self.session.get_outputs())):
            if ([[t.name, t.shape] for t in tensors] != CONTRACT[key] or
                    any(t.type != "tensor(float)" for t in tensors)):
                raise ValueError("ONNX contract mismatch in " + key)

    def __call__(self, roi, metadata):
        return self.session.run(None, {"roi": roi, "metadata": metadata})

    def close(self):
        self.session = None


def checked(rc, action):
    if rc != 0:
        raise RuntimeError("%s failed (%s)" % (action, rc))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Npu:
    def __init__(self, path, core, layout=None):
        from rknnlite.api import RKNNLite
        if layout is None:
            meta = json.loads(Path(str(path)+".meta.json").read_text())
            if meta["sha256"] != digest(path) or core not in meta["benchmarks"]:
                raise ValueError("Model or core not verified")
            layout = meta["roi_layout"]
        if layout not in ("nchw", "nhwc"):
            raise ValueError("Invalid ROI layout")
        self.layout = layout
        self.rt = RKNNLite()
        try:
            checked(self.rt.load_rknn(str(path)), "load_rknn")
            mask = {"0": RKNNLite.NPU_CORE_0, "012": RKNNLite.NPU_CORE_0_1_2}[core]
            checked(self.rt.init_runtime(core_mask=mask), "init_runtime")
        except Exception:
            self.close()
            raise

    def __call__(self, roi, metadata):
        if self.layout == "nhwc":
            roi = np.ascontiguousarray(roi.transpose(0, 2, 3, 1))
        outputs = self.rt.inference(inputs=[roi, metadata], data_format=self.layout)
        if outputs is None:
            raise RuntimeError("RKNN inference failed")
        return outputs

    def close(self):
        self.rt.release()
