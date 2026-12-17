# ROI pose v3

Run from the workspace root in PowerShell. Use separate Python processes because the package installs a process-wide Python audit hook to reject writes outside this directory. Use -B to suppress bytecode.

~~~powershell
$py = 'D:\rfly\RflySim\Python38\python.exe'
& $py -B -m roi_pose_v3.run_v3_experiment
& $py -B -m roi_pose_v3.run_v3_experiment --eval
& $py -B -m roi_pose_v3.distill_teacher_smoke --refresh
& $py -B -m unittest roi_pose_v3/test_v3.py
~~~

The first command trains and evaluates all four variants. The second replays saved checkpoints. Omit --refresh to reuse outputs/teacher.npz. No external files need editing. The source inventory checks sizes and timestamps at verification, excluding the concurrent deployment worker. Python audit events cannot establish native code write history.

## Findings

Detection MAE across three 116-frame sequences. All 4 missing frames per sequence are predicted only by the two filters. See outputs/v3_metrics.json for separate detections, gap and all-frame scores and outputs/*_seq.npz for trajectories.

| Model | C4 deg | Full yaw deg | Thrust deg | Depth m |
|---|---:|---:|---:|---:|
| v2 raw |21.405|89.723|17.041|0.657|
| v3 raw |20.044|92.940|22.835|0.596|
| v2 cold |23.313|88.070|14.555|0.526|
| v3 cold |23.016|75.362|16.906|0.494|
| v2 quadrant |23.397|91.448|15.374|0.526|
| v3 quadrant |22.928|75.919|15.060|0.487|
| White nose raw |21.026|81.356|23.637|0.615|
| White nose cold |21.597|86.999|15.912|0.491|

The exported checkpoint uses the original gray renderer. Spatial features improve raw C4 over the matched pooled control (21.924 deg) and removing the harmonic raises error to 21.360 deg. Cold C4 remains close to the 22.5 deg chance reference. Full yaw gains depend strongly on sequence and initialization. Cold thrust regressed. Treat these as exploratory single-seed results. The same sequences informed loss revisions. initial_metrics.json records the earlier run without reduction BN or folded CE and with stronger thrust and harmonic weights. train.log is preliminary and predates the final no-harmonic control. Use v3_metrics.json for final numbers.

All variants use 1600 renderer draws, seeds 421/22, batch 64 and 30 cosine AdamW epochs. The pooled control broadcasts gated channel means before the identical spatial head. The no-harmonic control keeps folded CE. The fourth moment includes bin residuals. Thrust uses the third column of the xyz rotation. Cold uses the default ESKF at 30 Hz. Quadrant mode uses only the first true nearest cardinal quadrant. All modes use MAP bins.

White nose changes only face brightness of renderer parts 6 through 17 before occlusion and blur. Cross-testing the same white-trained weights on gray gives 20.974 deg raw C4 versus 21.026 on white. Gray-trained weights give 20.044 on gray and 20.427 on white. These small differences do not establish physical unobservability. The overlay shows projected nose vectors anchored at the crop center.

## Export and teacher

outputs/C_v3.onnx has static opset 17 float32 BGR [1,3,128,128] normalized by (x-120)/64 and metadata [1,5] with normalized center offsets, log width and height relative to 40 px, then nominal depth. Outputs are roll_24, pitch_24, yaw_24 and delta_logsigma. Add delta to nominal depth. Only depth uses GAP. MACs count convolutions and linear layers. ORT CPU timing uses one thread, 20 warmups and 500 calls. No device timing or RKNN conversion was performed.

The frozen official teacher uses the highest-confidence query on each frame and scoped PyTorch CPU attention. The assumed centered pinhole camera has fx=fy=1050 px. The cache includes logits and residuals, official z_delta, total depth, log sigma, crops and metadata. The separate student starts from scratch and uses KL, probability-weighted residual MSE, reconstructed depth L1 and log-sigma L1. The teacher and student geometric baselines differ. The first 20 frames train, the last 10 evaluate. Held-out KL fell from 1.49646 to 0.07528 and depth disagreement from 8.924 to 1.923 m after 50 epochs. This adjacent-frame smoke check measures imitation only. See outputs/distill_smoke_metrics.json.
