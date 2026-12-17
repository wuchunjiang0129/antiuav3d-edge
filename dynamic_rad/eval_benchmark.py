"""Run with python -B -m dynamic_rad.eval_benchmark --mode sim|real."""
import argparse
import json
import os
import time
import warnings
from pathlib import Path
import numpy as np
from . import (P_L2C, DynamicRADESKF, DynamicRADObservation, R_to_rpy_xyz,
               rpy_xyz_to_R, wrap_angle, geodesic_angle_rad, exp_so3, log_so3,
               compute_dual_axis_rad_depth, decode_angle_bins_with_prior)

OUT = Path(__file__).resolve().parent / "outputs" / "dynamic_rad_eval"
RAW, DUAL, PRIOR, FULL = METHODS = ("Raw MonoUAV3D", "Single-Frame Dual-Axis",
                                    "Prior-Guided Only", "Full Dynamic-RAD")
SIZE = np.array([.68, .54, .22])
F = 1100.


def truth(t):
    # Camera-frame sinusoidal figure eight. Invert the translational ODE
    # for specific thrust and solve Rz(yaw) Ry(pitch) Rx(roll) e3 = axis.
    freq = np.array([.85, 1.3, 1.7])
    amp = np.array([3.4, 1.15, 1.55])
    a = amp*np.sin(freq*t)
    v = amp*freq*np.cos(freq*t)
    force = -freq**2*a + .12*v - [0., 9.81, 0.]
    yaw = 1.12*t
    x, y, z = rpy_xyz_to_R(0, 0, yaw).T @ P_L2C.T @ force
    rpy = np.array([np.arctan2(-y, np.hypot(x, z)), np.arctan2(x, z), yaw])
    return a + [0., 0., 14.], rpy, np.linalg.norm(force)


def bins(angle, rng, flip=0, blur=False):
    value = angle + rng.normal(0, .19 if blur else .045)
    i = int(np.round(value*6/np.pi)) % 12
    x = rng.normal(-5, .35, 24)
    x[12:] = rng.normal(0, .07, 12)
    x[i] = 2 if blur else 5
    x[12+i] = wrap_angle(value-i*np.pi/6)
    if flip:
        j = (i+flip) % 12
        x[j], x[12+j] = x[i]+1.7, x[12+i]
    return x


def measure(i, p, angles, rng):
    if 147 <= i < 153:
        return None
    blur = rng.random() < .05
    flip = rng.choice([3, 6, 9]) if i and rng.random() < .2 else 0
    vectors = [bins(x, rng, flip if j == 2 else 0, blur) for j, x in enumerate(angles)]
    ext = np.abs((P_L2C @ rpy_xyz_to_R(*angles))[:2]) @ SIZE
    wh = np.maximum(4., F*ext/p[2]+rng.normal(0, 2.5 if blur else .7, 2))
    uv = F*p[:2]/p[2] + [640, 360] + rng.normal(0, 50 if blur else 1.6, 2)
    sigma = rng.uniform(.3, 1.1)*p[2]/14
    raw_angles = [decode_angle_bins_with_prior(x)["theta_map"] for x in vectors]
    height = np.abs((P_L2C @ rpy_xyz_to_R(*raw_angles))[1]) @ SIZE
    geo = F*height/wh[1]
    delta = rng.normal(0, sigma) + (rng.choice([-7, 7]) if blur else 0)
    return DynamicRADObservation(uv, geo+delta, raw_angles, *vectors, np.log(sigma),
                                 SIZE, wh, F, F, 640, 360, z_geo=geo, z_delta=delta)


def single_frame(o, prior=None, *, raw=False):
    pred = [None]*3 if prior is None else R_to_rpy_xyz(prior)
    rpy = [decode_angle_bins_with_prior(x, a, k)["theta_map"]
           for x, a, k in zip((o.roll_24, o.pitch_24, o.yaw_24), pred, (5, 5, 10))]
    R = rpy_xyz_to_R(*rpy)
    z = o.depth_z if raw else compute_dual_axis_rad_depth(
        R, o.lwh, o.box_wh_px, o.fx, o.fy, o.z_delta)["z_rad_dual"]
    uv = (np.asarray(o.center_uv)-[o.cx, o.cy])/[o.fx, o.fy]
    return z*np.r_[uv, 1.], R


def pack(p, R):
    return np.r_[p, R_to_rpy_xyz(R)]


def score_frames(gt, data, runtime, mask):
    mask = mask & np.isfinite(data).all(axis=1)
    n = int(mask.sum())
    values = dict.fromkeys(("mean_geodesic_deg", "mean_thrust_axis_deg",
                            "yaw_flip_rate_pct", "depth_mae_m", "depth_rmse_m",
                            "ate_mae_m", "ate_rmse_m", "mean_runtime_ms", "p95_runtime_ms"))
    values.update(yaw_flip_count=0, yaw_flip_denominator=n, mean_abs_rpy_deg=[None]*3)
    if not n:
        return values
    diff = data[mask]-gt[mask]
    rpy = np.abs(np.degrees(wrap_angle(diff[:, 3:])))
    flips = int((rpy[:, 2] > 60).sum())
    geo, thrust = [], []
    for a, b in zip(gt[mask, 3:], data[mask, 3:]):
        A, B = rpy_xyz_to_R(*a), rpy_xyz_to_R(*b)
        geo.append(geodesic_angle_rad(A, B))
        thrust.append(np.arccos(np.clip(A[:, 2] @ B[:, 2], -1., 1.)))
    values.update(mean_geodesic_deg=float(np.degrees(np.mean(geo))),
                  mean_thrust_axis_deg=float(np.degrees(np.mean(thrust))),
                  mean_abs_rpy_deg=rpy.mean(0).tolist(), yaw_flip_count=flips,
                  yaw_flip_rate_pct=100*flips/n,
                  mean_runtime_ms=float(np.mean(runtime[mask])),
                  p95_runtime_ms=float(np.percentile(runtime[mask], 95)))
    for key, errors in (("depth", abs(diff[:, 2])), ("ate", np.linalg.norm(diff[:, :3], axis=1))):
        values[key+"_mae_m"] = float(errors.mean())
        values[key+"_rmse_m"] = float(np.sqrt(np.mean(errors**2)))
    return values


def sim_metrics(gt, tracks, runtimes, missing):
    coast = np.isin(np.arange(len(gt)), missing)
    valid = {k: np.isfinite(v).all(axis=1) for k, v in tracks.items()}
    common = ~coast & np.logical_and.reduce(list(valid.values()))
    result = {}
    for section, mask in (("common_detection_frames", common), ("occlusion_coast_frames", coast)):
        result[section] = {k: score_frames(gt, v, runtimes[k], mask) for k, v in tracks.items()}
        result[section]["frame_indices"] = np.flatnonzero(mask).tolist()
        result[section]["count"] = int(mask.sum())
    result["overall_availability"] = {
        k: dict(available_frames=int(m.sum()), total_frames=len(gt), fraction=float(m.mean()))
        for k, m in valid.items()}
    return result


def simulate(seed):
    rng = np.random.default_rng(seed)
    f = DynamicRADESKF()
    tracks = {name: np.full((300, 6), np.nan) for name in METHODS}
    runtimes = {name: np.full(300, np.nan) for name in METHODS}
    gt, history, missing = [], [], []
    suppressed = 0
    for i in range(300):
        p, angles, _ = truth(i/30)
        gt.append(np.r_[p, angles])
        o = measure(i, p, angles, rng)
        if o is None:
            missing.append(i)
        else:
            for name in (RAW, DUAL, PRIOR):
                start = time.perf_counter()
                prior = None
                if name == PRIOR and history:
                    k, prior = history[-1]
                    if len(history) == 2:
                        j, prev = history[0]
                        prior = prior @ exp_so3(log_so3(prev.T @ prior)*(i-k)/(k-j))
                pos, R = single_frame(o, prior, raw=name == RAW)
                if name == PRIOR:
                    history = (history + [(i, R)])[-2:]
                tracks[name][i] = pack(pos, R)
                runtimes[name][i] = (time.perf_counter()-start)*1000
        start = time.perf_counter()
        result = f.step(o, 1/30 if i else 0.)
        if result.initialized:
            tracks[FULL][i] = pack(result.state.p_cam, result.state.R_local)
        runtimes[FULL][i] = (time.perf_counter()-start)*1000
        suppressed += result.decoded.get("yaw", {}).get("symmetry_flip_suppressed", False)
    gt = np.array(gt)
    return gt, tracks, dict(seed=seed, fps=30, frames=len(gt), occlusion_frames=missing,
                            decoder_symmetry_changes=int(suppressed),
                            **sim_metrics(gt, tracks, runtimes, missing))


def overlay(frame, K, raw, filtered, index):
    import cv2
    panels = []
    for name, pose in [(RAW, raw), (FULL, filtered)]:
        im = frame.copy()
        cv2.putText(im, name+"   X forward / Y right / Z up", (16, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, .75, (255, 255, 255), 2, cv2.LINE_AA)
        if np.isfinite(pose).all() and pose[2] > 0:
            A = P_L2C @ rpy_xyz_to_R(*pose[3:])
            xyz = pose[:3, None] + np.column_stack((np.zeros(3), A))*pose[2]*.08
            pix = K @ xyz
            points = np.round((pix[:2]/pix[2]).T).astype(np.int32)
            for end, color in zip(points[1:], [(0, 0, 255), (0, 255, 0), (255, 0, 0)]):
                cv2.arrowedLine(im, tuple(points[0]), tuple(end), color, 3, cv2.LINE_AA,
                                tipLength=.2)
        panels.append(im)
    if not cv2.imwrite(str(OUT / f"keyframe_{index:05}.png"), np.hstack(panels)):
        raise OSError("Unable to save overlay")


def detection_status(count):
    if count < 2:
        warnings.warn(f"Insufficient detections ({count}). At least two are needed for comparison.")
        return "insufficient_detections"
    return "ok"


def calibration(args, size):
    w, h = size
    if args.calib:
        from scripts.calib_3d_verify import load_camera_calib
        cal = load_camera_calib(args.calib, size)
    else:
        cal = dict(K=np.array([[args.fx, 0., w/2], [0., args.fx, h/2], [0., 0., 1.]],
                              dtype=float), dist=None)
    for key, index in zip(("fx", "fy", "cx", "cy"), ((0, 0), (1, 1), (0, 2), (1, 2))):
        if getattr(args, key) is not None:
            cal["K"][index] = getattr(args, key)
    K = cal["K"]
    if not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
        raise ValueError("Invalid camera intrinsics")
    return cal


def real(args):
    import cv2
    import re
    from .monouav3d_adapter import run_sequence_comparison
    files = sorted((p for p in args.seq_dir.iterdir() if p.suffix.lower() in
                    {".jpg", ".png", ".jpeg", ".bmp"}),
                   key=lambda p: [int(s) if s.isdigit() else s.lower()
                                  for s in re.split(r"(\d+)", p.name)])
    if not files:
        raise ValueError("No input frames")
    first = cv2.imread(str(files[0]))
    if first is None:
        raise ValueError(f"Unreadable image: {files[0]}")
    cal = calibration(args, first.shape[1::-1])
    times = np.arange(len(files))/args.fps
    meta = args.seq_dir / "meta.json"
    source = "fps"
    if meta.is_file():
        rows = json.loads(meta.read_text(encoding="utf-8-sig"))
        if isinstance(rows, list) and all(isinstance(r, dict) for r in rows):
            clock = {r["file"]: r["t_mono"] for r in rows if "file" in r and "t_mono" in r}
            if all(p.name in clock for p in files):
                times = np.array([clock[p.name] for p in files], dtype=float)
                if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
                    raise ValueError("Non-monotone or invalid capture timestamps")
                times -= times[0]
                source = "meta.json t_mono"
    maxima = []
    seq = run_sequence_comparison(files, times, cal["K"], cal["dist"],
                                  cls_threshold=args.cls_threshold, maxima=maxima)
    tracks = {RAW: [], FULL: []}
    count = 0
    for i, (frame, K, o, result) in enumerate(seq):
        if o is None:
            raw = np.full(6, np.nan)
        else:
            raw = np.r_[o.raw_prediction["pred_box9d"][:3], o.rpy_meas]
        filtered = (np.full(6, np.nan) if result is None or not result.initialized else
                    pack(result.state.p_cam, result.state.R_local))
        tracks[RAW].append(raw)
        tracks[FULL].append(filtered)
        if o is not None:
            if count % max(1, len(files)//6) == 0:
                overlay(frame, K, raw, filtered, i)
            count += 1
    return None, {k: np.array(v) for k, v in tracks.items()}, dict(
        status=detection_status(count), max_cls_score_per_frame=maxima,
        intrinsics=cal["K"].tolist(), cls_threshold=args.cls_threshold,
        frames=len(files), detections=count, fps=args.fps, sequence=str(args.seq_dir),
        time_source=source, times_s=times.tolist(), calibration=str(args.calib), ground_truth=False)


def report(mode, gt, tracks, metrics):
    os.environ["MPLCONFIGDIR"] = str(OUT / "mpl")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(15, 9), facecolor="#101722", layout="constrained")
    rot, angles, depth = [fig.add_subplot(2, 2, i) for i in range(1, 4)]
    space = fig.add_subplot(224, projection="3d")
    sim = gt is not None
    t = np.asarray(metrics.get("times_s", np.arange(metrics["frames"])/metrics["fps"]))
    colors = {DUAL: "#88aaff", RAW: "#ff9678", PRIOR: "#eac558", FULL: "#4edbd0"}
    if sim:
        space.plot(*gt[:, :3].T, color="white", ls="--", label="Truth")
    for j, (name, data) in enumerate(tracks.items()):
        color = colors[name]
        valid = np.isfinite(data).all(axis=1)
        if not sim:
            metrics[name] = m = dict(available_frames=int(valid.sum()))
        if not valid.any():
            continue
        ref = gt if sim else np.vstack((np.full(6, np.nan), data[:-1]))
        mask = valid & np.isfinite(ref).all(axis=1)
        if sim:
            mask &= np.isin(np.arange(len(t)), metrics["common_detection_frames"]["frame_indices"])
        error = np.full(len(t), np.nan)
        for i in np.flatnonzero(mask):
            error[i] = np.degrees(geodesic_angle_rad(rpy_xyz_to_R(*ref[i, 3:]),
                                                     rpy_xyz_to_R(*data[i, 3:])))
        rot.plot(t, error, color=color, label=name, lw=1.3)
        depth.plot(t, data[:, 2] - gt[:, 2] if sim else data[:, 2], color=color, lw=1.1)
        if mask.any():
            diff = data[mask]-ref[mask]
            rpy = np.abs(np.degrees(wrap_angle(diff[:, 3:])))
            flips = int((rpy[:, 2] > 60).sum())
            if not sim:
                m["frame_change"] = dict(mean_geodesic_deg=float(error[mask].mean()),
                                         mean_absolute_rpy_deg=rpy.mean(0).tolist(),
                                         yaw_over_60_deg=flips)
            angles.bar(np.arange(3)+.22*(j-(len(tracks)-1)/2), rpy.mean(0), .21, color=color,
                       label=f"{name}   {flips} yaw >60 deg")
        space.plot(*data[:, :3].T, color=color, alpha=1 if name == FULL else .42,
                   lw=1.6 if name == FULL else .7, label=name)
        if name == FULL:
            for row in data[valid][::15]:
                axis = P_L2C @ rpy_xyz_to_R(*row[3:])[:, 2]
                space.quiver(*row[:3], *axis, length=.6, color="white")
    rot.set_title("Body geodesic "+("error" if sim else "change per frame")+" (deg)")
    angles.set_title("Mean absolute "+("error" if sim else "frame change")+" (deg)")
    angles.set_xticks(range(3), ["Roll", "Pitch", "Yaw"])
    depth.set_title("Depth error (m)" if sim else "Depth (m)")
    if sim:
        depth.set_xlabel("Time (s)     3D ATE RMSE (m)   " + "   ".join(
            f"{k} {metrics['common_detection_frames'][k]['ate_rmse_m']:.2f}" for k in tracks))
    else:
        depth.set_xlabel("Time (s)")
    rot.set_xlabel("Time (s)")
    space.set(title="Camera trajectory and estimated thrust", xlabel="Right (m)",
              ylabel="Down (m)", zlabel="Forward (m)")
    for ax in (rot, angles, depth, space):
        ax.set_facecolor("#151f2e")
        if ax is not space:
            ax.grid(alpha=.15)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
    fig.savefig(OUT / f"{mode}_comparison.png", dpi=170)
    plt.close(fig)
    (OUT / f"{mode}_metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False),
                                               encoding="utf8")


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["sim", "real"], required=True)
    parser.add_argument("--seq-dir", type=Path)
    parser.add_argument("--calib", type=Path)
    parser.add_argument("--fps", type=float, default=30.)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cls-threshold", type=float, default=.20)
    for key in ("fx", "fy", "cx", "cy"):
        parser.add_argument("--"+key, type=float)
    args = parser.parse_args(argv)
    if args.mode == "real" and (not args.seq_dir or (not args.calib and args.fx is None)
                                or not 0 <= args.cls_threshold <= 1 or not np.isfinite(args.fps)
                                or args.fps <= 0):
        parser.error("Real mode requires --seq-dir, --calib or --fx, positive fps and threshold in [0,1]")
    return args


def main():
    args = parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    report(args.mode, *(simulate(args.seed) if args.mode == "sim" else real(args)))


if __name__ == "__main__":
    main()
