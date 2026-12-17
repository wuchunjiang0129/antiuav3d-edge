# ROI pose experiment

From the workspace root in PowerShell, using the existing runtime and read-only D:/RflyDet/deps for ORT

```powershell
& D:/rfly/RflySim/Python38/python.exe -B -m roi_pose_exp.run_experiment
& D:/rfly/RflySim/Python38/python.exe -B -m unittest -v roi_pose_exp.test_roi_pose
```

Use --eval to re-evaluate saved weights or --train to train only. The full run overwrites experiment outputs. isolation.py creates the initial outside-tree manifest exclusively, and the isolation test compares against that original workspace state. Do not refresh the manifest to hide later changes.

## Protocol

The unit of comparison is a tracked ROI. Neither YOLO nor LightFC runs here. A synthetic silhouette box supplies the center and dimensions with independent uniform center offsets up to 5% per axis and a shared 5% scale perturbation. Preserve native pixels with a 128-pixel crop, expanding the source window for large objects. The camera has 1050 px focal length and centered pixel coordinates. Background crops are sampled independently, so temporal background motion is not realistic. Foreground geometry, texture and lighting are simplified. Both clips share scenes across the split. The split excludes exact frame and file-content repeats, not correlations between adjacent video frames. Indoor frames end at 23. At each range we replay the same four-second inverse-dynamics maneuver with translated depth, holding out detections 58 through 61. This is one paired trajectory per distance, one training seed, and no validation tuning. No real pose labels or board results are implied.

All backbones start with identical weights. Training uses 1,600 images, 20 epochs, batch 64, AdamW with initial LR .002 and cosine decay. Time includes all training steps, excluding rendering, initialization and serialization. D is a separately trained C with its gate bypassed. It shares initialization and batches. No upstream weights were transplanted. Upstream detector.py uses L1 for selected angle residuals. C follows the requested SmoothL1 with the same angle2class semantics, CE and Laplace factor 1.4142. A uses matrix L1 and metric size and depth L1. B labels visibility as in-crop only, so confidence is nearly constant and does not model self-occlusion. PnP uses all six points and checks solver success, finiteness and cheirality without a ground-truth range cutoff.

## Deployment interface

Input is float32 BGR NCHW (pixels minus 120 divided by 64). A takes a second input [u/f,v/f,ln(w/40),ln(h/40)] with centered pixel coordinates. C appends 0.47*f/w in meters as a nominal width-based range. A outputs two rotation columns before orthogonalization, three dimensions in meters and depth divided by ten. B outputs offsets from ROI center divided by 64 and visibility logits. C returns three bin/residual vectors and [depth correction, log sigma]. CPU decoding and filtering are in evaluate.py. A and B use direct observations. C uses the original filter defaults including fourth harmonic yaw variance and dual-axis depth replacement. The width-based initial estimate and the rotated cuboid used by the filter have different biases. geometry_diagnostic.json recomputes dual-axis depth offline with exact or estimated rotations to expose the mismatch.

The common mask intersects all six main outputs, excluding the gap. The detections section scores each configuration wherever available including B_dyn coasting on invalid PnP. Times use one CPU thread and include normalization, model, decoding and optional filtering. The MAC audit counts Conv2d and Linear only. The 7-op denylist is a static screen. Whole-system speed, memory, quantization and RKNN conversion remain untested. Overlay arrows use the same GT anchor and depth for all methods to isolate attitude. The per-sequence NPZ files store poses as camera XYZ meters followed by local XYZ Euler radians.
