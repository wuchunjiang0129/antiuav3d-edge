# RK3588 single-target pose benchmark

Copy this directory intact to the board. Run from inside it with the supplied Python 3.8 environment and Toolkit2/Lite 2.3.2.

```sh
cd ~/deploy_rk3588
PY=/home/cat/bvr-tools/rknn-env/bin/python
"$PY" -B convert_rknn.py --onnx models/C_v2.onnx --out models/C_v2_fp16.rknn
"$PY" -B rk3588_e2e_pipeline.py --frames 150 --start 1275 --verify-interval 30 --pose-core 0
"$PY" -B rk3588_e2e_pipeline.py --pose-core 012 --out three_core.json
"$PY" -B rk3588_e2e_pipeline.py --pose-backend ort --out cpu.json
```

Conversion uses the first detection from the rotated recording. To bypass the detector and tracker, append `--real-image upright.jpg --bbox 300 200 44 24` with your own calibrated image and top-left x y width height. No extra normalization or quantization is applied. Three seeded random inputs and one real crop must match ORT on both core masks within atol 0.05 and rtol 0.02. NCHW is tried first, then NHWC for ROI alone. Keep the generated `.rknn.meta.json` beside the model. It records the verified layout, hashes, errors and 100 warmup / 200 timed real-input runs per mask. Runtime refuses missing or mismatched metadata. For v3 use the same contract.json interface, pass the new --onnx and --out to conversion and --rknn to the runner (or --onnx with ORT).

## Board assumptions to check

- The default recording is /home/cat/recordings/csi_realcheck_20261023_174240. Use --recording for a numbered image directory or seekable video. Frames rotate 180 degrees before detection. Set --fps to the recorded cadence (default 30). The default /home/cat/rfly/config/camera.json should contain K and dist in OpenCV pinhole format for the rotated image. Width and height use opposite undistorted edge midpoints. The crop maps rectified pixels back to the source before area downsampling.
- Board adapters are locally mock-tested. Detector.detect or infer should return pixel xyxy boxes with optional score column, or use --det-format xywh. LightFC Runtime should provide init(image, xywh) and track(image) returning xywh or a bbox dictionary. initialize/update are also supported. Check Board if your installed wrappers differ. The highest score refreshes the single target on verification. A missed verification continues tracking. Missing boxes coast and trigger redetection.
- e2e_benchmark.json reports processing time after decode and rotation, excluding model loading and JSON output. Stage statistics omit skipped calls. ORT time appears under pose_ort_ms. Effective FPS uses all frame totals. Track-only FPS uses complete tracked pose frames without detection. ESKF time includes observation decoding and conversion of filtered attitude and velocity to body axes. States include camera position, body-to-camera rotation, body velocity and angular rate.

## PC verification from the repository root

```powershell
D:\rfly\RflySim\Python38\python.exe -B -m unittest deploy_rk3588/test_deploy_local.py
D:\rfly\RflySim\Python38\python.exe -B deploy_rk3588/rk3588_e2e_pipeline.py --dry-run-local --frames 20 --out deploy_rk3588/pc_smoke.json
```

The local executable reports Python 3.12.10. Tests parse all files with Python 3.8 grammar. Windows can use the existing sibling deps directory for ORT. pc_smoke.json uses synthetic moving crops and CPU inference only. Actual board parity, adapter compatibility and NPU latency require the board.
