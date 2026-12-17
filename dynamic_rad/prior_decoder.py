"""Circular bin inference and orthographic box extents."""
import numpy as np
from .so3_math import P_L2C, wrap_angle

CENTERS = np.arange(12) * (np.pi / 6)


def _softmax(x):
    w = np.exp(x - x.max())
    return w / w.sum()


def decode_angle_bins_with_prior(angle_24, prior_angle=None, prior_kappa=0.,
                                 temperature=1., symmetry_order=1,
                                 min_sigma=np.deg2rad(3), max_sigma=np.pi):
    x = np.asarray(angle_24, dtype=float)
    if x.shape != (24,) or not np.isfinite(x).all():
        raise ValueError("Expected 24 finite values and positive temperature")
    if (not np.isfinite(temperature) or temperature < 1e-6
            or (prior_angle is not None and not np.isfinite(prior_angle))
            or not np.isfinite(prior_kappa) or prior_kappa < 0 or symmetry_order < 1):
        raise ValueError("Invalid temperature, prior or symmetry order")
    logits = x[:12] / temperature
    p = _softmax(logits)
    theta = wrap_angle(CENTERS + x[12:])
    unit = np.exp(1j * theta)
    post = p
    if prior_angle is not None and prior_kappa > 0:
        post = _softmax(logits + prior_kappa * np.cos(theta - prior_angle))
    raw, best = int(p.argmax()), int(post.argmax())
    flip = False
    if symmetry_order > 1 and raw != best:
        period = 2 * np.pi / symmetry_order
        diff = abs(wrap_angle(theta[raw] - theta[best]))
        multiple = round(diff / period)
        flip = multiple > 0 and abs(diff - multiple * period) <= np.deg2rad(25)
    # The visual harmonic aligns equivalent orientations independently of the prior.
    m = int(symmetry_order)
    R_m = float(np.clip(abs(p @ np.exp(1j * m * theta)), 1e-15, 1.0))
    sigma_vis = np.sqrt(-2.0 * np.log(R_m)) / m
    sigma_rad = float(np.clip(sigma_vis, min_sigma, max_sigma))
    entropy = float(-p @ np.log(np.maximum(p, 1e-300)))
    visual_var = max(0., 1 - abs(p @ unit))
    return dict(theta_map=theta[best], best_bin=best, raw_bin=raw,
                theta=theta, p_vis=p, p_post=post,
                entropy=entropy, visual_entropy=entropy,
                circular_variance=visual_var, visual_circular_variance=visual_var,
                posterior_circular_variance=max(0., 1 - abs(post @ unit)),
                symmetry_flip_suppressed=bool(flip),
                sigma_rad=sigma_rad)


def compute_dual_axis_rad_depth(R_local, lwh, box_wh_px, fx, fy, z_delta=0.):
    """Compute dual-axis depth from box dimensions in meters.

    H_rot is the deterministic rotated-box height in meters at R_local.
    Upstream MonoUAV3D reports H_rot in centimeters as an expectation
    over the predicted orientation distribution.
    """
    w, h = np.maximum(box_wh_px, 1.)
    W, H = np.abs((P_L2C @ R_local)[:2]) @ lwh
    zh, zw = fy * H / h, fx * W / w
    return dict(H_rot=H, W_rot=W, z_geo_h=zh, z_geo_w=zw,
                z_rad_dual=(zh*h*h + zw*w*w) / (h*h + w*w) + z_delta)
