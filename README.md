# AntiUAV3D · isolated baseline

Work from `D:\RflyDet\antiuav3d`. This project owns its data, checkpoints, code, logs, caches and exports. It has no dependency on tracking code or its datasets, weights or outputs. The only shared inputs are the specified RflySim Python installation and optional read-only packages in `D:\RflyDet\deps`. No installation or change to either is needed for this smoke test.

| Directory | Purpose |
| --- | --- |
| `upstream/AntiUAV3D/` | Read-only official source, configs and demo assets. No in-place build or edits. |
| `scripts/` | Local entry points, starting with `verify_baseline.py` |
| `light_mono3d/` | Reserved for the proposed student in [LIGHTWEIGHT_PLAN.md](LIGHTWEIGHT_PLAN.md) |
| `data/` | Local images and future `antiuav3d-real/{train,val,trainval,test}` |
| `checkpoints/` | Downloaded teacher and future student weights |
| `outputs/baseline_smoke/` | Latest `profile.json` and `overlay.png`, replaced on rerun |
| `deploy_rk3588/` | Reserved for conversion recipes, validation fixtures and board integration |
| `deps/` | Optional project-only dependencies |

## Run in PowerShell

```powershell
Set-Location D:\RflyDet\antiuav3d
$py = 'D:\rfly\RflySim\Python38\python.exe'
$ckpt = 'checkpoints\monouav3d\val\checkpoint_best.pth'
& $py -B scripts\verify_baseline.py
& $py -B scripts\verify_baseline.py --checkpoint $ckpt --image upstream\AntiUAV3D\docs\antiuav3d-real\demo-hillside.gif
# Example only. Replace image and all four pixel values with same-frame calibration.
& $py -B scripts\verify_baseline.py --checkpoint $ckpt --image data\frame.jpg --intrinsics 1600 1600 960 540
```

The verifier prepends upstream to resolve its own `utils`, disables bytecode writes and pretrained downloads, and replaces the CUDA attention call in memory with the repository's PyTorch implementation. It uses torchvision CPU RoIAlign. The installed runtime provides torch, torchvision, NumPy, Pillow, PyYAML, OpenCV and SciPy. ONNX and ONNX Runtime enable a separate in-memory export probe.

Without a checkpoint the model uses seed 4443. The official path is read only. Below 501,300,040 bytes the script falls back to random weights. At full size it requires SHA-256 `6cc727565f5ae4739f61292ef8b4cbb203604a04c9e99e7467337e0ec17d5ff9` before loading the historical training archive. Other local files use restricted weights-only loading. State keys and shapes must match strictly.

Without an image the input is a flat RGB frame. A GIF uses its first frame. The included demos contain graphics and magnified insets. Use them only for execution checks. Without calibration the script assumes fx = fy = original width and a centered principal point. This can substantially bias metric depth. Use the original frame's K for evaluation.

The official decode path applies `--threshold` (default 0.1) to classification before multiplying by depth confidence. Orange denotes the 2D box and cyan the projected cuboid. Empty detections are valid. JSON uses original pixels, camera x/y/z and w/h/l in metres, and roll/pitch/yaw in radians. Class IDs 0/1/2 mean MAV/EVTOL/Helicopter. Random predictions have no accuracy interpretation.

One instrumented warm-up precedes `--runs 3` timed batch-one CPU forwards with `--threads 4`. Timing excludes preprocessing, decoding and export. The report separates unique and trainable parameters, MACs and seven finite output checks. See the plan for counting conventions. Inspect `compatibility` separately for ONNX checker status, ORT comparison, possible probe errors and static RKNN risks. A successful CPU run alone gives no board or dataset accuracy result.
