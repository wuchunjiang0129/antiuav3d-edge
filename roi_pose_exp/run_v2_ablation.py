"""Run with -B -m roi_pose_exp.run_v2_ablation [--eval]."""
from .train_v2 import V, OUT, train, images, ROILightRADv2
import json
import sys
import time
from collections import Counter
import numpy as np
import torch
import onnx
import onnxruntime as ort
from .models import ROILightRAD
from .evaluate import decode, BAN
from .quad_renderer import samples, GAP, F, rpy_xyz_to_R
from dynamic_rad import (DynamicRADObservation, DynamicRADESKF, R_to_rpy_xyz,
                         decode_angle_bins_with_prior)
from dynamic_rad.eval_benchmark import pack, score_frames


def decode_v2(y, m):
    a, b, c, rad = [v.numpy()[0].astype(float) for v in y]
    R = rpy_xyz_to_R(*(decode_angle_bins_with_prior(v)['theta_map'] for v in (a, b, c)))
    z = m[4] + rad[0]
    if z <= .05:
        return None, None
    obs = DynamicRADObservation(center_uv=m[:2]*F, depth_z=z, log_sigma_depth=rad[1],
                                rpy_meas=R_to_rpy_xyz(R), fx=F, fy=F, roll_24=a, pitch_24=b, yaw_24=c)
    return pack(np.r_[m[:2], 1]*z, R), obs


def load(path, cls=ROILightRADv2):
    net = cls().eval()
    net.load_state_dict(torch.load(path, weights_only=True))
    return net


def audit(net, inputs):
    counts = {}
    def counter(name):
        def hook(layer, args, out):
            counts[name] = out.numel() * layer.weight[0].numel()
        return hook
    hooks = [layer.register_forward_hook(counter(name)) for name, layer in net.named_modules()
             if isinstance(layer, (torch.nn.Conv2d, torch.nn.Linear))]
    ref = net(*inputs)
    for hook in hooks:
        hook.remove()
    path = str(V / 'C_v2.onnx')
    torch.onnx.export(net, inputs, path, opset_version=17, input_names=['roi', 'metadata'],
                      output_names=['roll_24', 'pitch_24', 'yaw_24', 'delta_logsigma'])
    graph = onnx.load(path)
    onnx.checker.check_model(graph)
    ops = Counter(n.op_type for n in graph.graph.node)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(path, opts, providers=['CPUExecutionProvider'])
    feed = dict(zip(['roi', 'metadata'], [t.numpy() for t in inputs]))
    out = session.run(None, feed)
    diff = max(float(abs(a.numpy()-b).max()) for a,b in zip(ref,out))
    assert diff < 1e-4 and not BAN.intersection(ops)
    for _ in range(20):
        session.run(None, feed)
    start = time.perf_counter()
    for _ in range(500):
        session.run(None, feed)
    ms = (time.perf_counter()-start)*2
    return dict(params=sum(p.numel() for p in net.parameters()), macs_by_layer=counts,
                gmac=sum(counts.values())/1e9, macs=sum(counts.values()), ops=ops, blocked=0,
                blocked_list=sorted(BAN), opset=graph.opset_import[0].version,
                ort_max_abs=diff, ort_cpu_ms=ms)


def quadrant(yaw):
    return int(np.floor(yaw/(np.pi/2)+.5)) % 4


def replay(net, mode, im, m, meta, steps, gap, q0=None):
    filt = DynamicRADESKF()
    track = np.full((len(im), 6), np.nan)
    times = np.zeros(len(im))
    gates = np.zeros(3, int)
    for i in range(len(im)):
        start = time.perf_counter()
        raw = obs = None
        if not gap[i]:
            y = net(images(im[i:i+1]), meta[i:i+1])
            raw, obs = decode('C', y, m[i], steps[i]) if mode == 'legacy' else decode_v2(y, m[i])
        if mode == 'raw':
            if raw is not None:
                track[i] = raw
        else:
            result = filt.step(obs, 1/30)
            gates += [result.uv_gated, result.depth_gated, result.rot_gated]
            if result.initialized:
                state = filt.state
                if i == 0 and q0 is not None:
                    r, p, y0 = R_to_rpy_xyz(state.R_local)
                    state.R_local = rpy_xyz_to_R(r, p, y0 + (q0-quadrant(y0))*np.pi/2)
                track[i] = pack(state.p_cam, state.R_local)
        times[i] = (time.perf_counter()-start)*1000
    return track, times, gates.tolist()


def score(gt, track, times, mask):
    s = score_frames(gt, track, times, mask)
    valid = np.isfinite(track).all(1)
    use = valid & mask
    err = np.degrees(track[use,5]-gt[use,5])
    # Assign each transition to its destination frame, never bridge missing estimates.
    pairs = use[1:] & valid[:-1]
    jumps = abs((np.degrees(np.diff(track[:,5]))[pairs]+180)%360-180)
    s.update(frames=int(mask.sum()), available=int(use.sum()), yaw_mae_deg=s['mean_abs_rpy_deg'][2],
             c4_yaw_mae_deg=float(abs((err+45)%90-45).mean()) if err.size else None,
             jumps_gt60=int((jumps > 60).sum()) if jumps.size else None, pairs=int(pairs.sum()))
    return s


@torch.no_grad()
def evaluate():
    torch.set_num_threads(1)
    nets = [load(OUT/'C.pt', ROILightRAD), load(V/'C_v2.pt'), load(V/'C_v2_e20.pt')]
    report = dict(sequences={}, training={p.stem:json.loads(p.read_text()) for p in
                  (OUT/'C.json', V/'C_v2_e20.json', V/'C_v2.json')},
                  protocol='Independent cosine schedules, seeds 421/22, batch 64. CPU 1 thread. Qinit uses nearest cardinal quadrant only. Jumps assigned to destination frame.')
    panels = []
    for seq,d in zip(('near_seq','mid_seq','far_seq'), (6,12,21)):
        im,m,_,steps,p,r,k,i = zip(*samples(False,d))
        gt = np.column_stack([p,r])
        gap = np.isin(np.arange(120), list(GAP))
        meta = torch.tensor(np.array(m), dtype=torch.float32)
        inputs = images(im[:1]), meta[:1]
        if d == 6:
            report['audit'] = audit(nets[1], inputs)
        tracks = {}
        result = dict(width_mean_px=float(np.mean(40*np.exp(np.array(m)[:,2]))))
        for n,net in enumerate(nets):
            for _ in range(6):
                net(*inputs)
            prefix = ['C_v1','C_v2','C_v2_e20'][n]
            modes = [('raw','raw'), ('dyn','legacy' if n==0 else 'fixed'),
                     ('dyn_fixDepth' if n==0 else 'dyn_qinit','fixed')]
            for suffix,mode in modes:
                name = prefix+'_'+suffix
                q = quadrant(gt[0,5]) if suffix=='dyn_qinit' else None
                tr,t,g = replay(net, mode, im, m, meta, steps, gap, q)
                tracks[name] = tr
                result[name] = dict(detections=score(gt,tr,t,~gap), gap=score(gt,tr,t,gap),
                                    all=score(gt,tr,t,np.ones_like(gap)), gated_uv_depth_rotation=g)
        with np.load(OUT/(seq+'.npz')) as old:
            for key,val in dict(gt=gt,meta=m,clip=k,frame=i,gap=gap,C_raw=tracks['C_v1_raw'],
                                C_dyn=tracks['C_v1_dyn']).items():
                np.testing.assert_array_equal(old[key], val)
        report['sequences'][seq] = result
        np.savez(V/(seq+'.npz'),gt=gt,meta=m,clip=k,frame=i,gap=gap,**tracks)
        panels.append((seq,im,m,steps,gt,tracks))
    (V/'v2_metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    from .plots_v2 import plot
    plot(report,panels)


if __name__ == '__main__':
    if '--eval' not in sys.argv:
        train()
    evaluate()
