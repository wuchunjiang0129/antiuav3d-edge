from __future__ import annotations
"""Single-target right-error ESKF for a stationary calibrated camera."""
from dataclasses import dataclass, field
from copy import copy, deepcopy
import numpy as np
from .so3_math import (P_L2C, E3, skew, exp_so3, log_so3,
                       R_to_rpy_xyz, rpy_xyz_to_R, euler_xyz_right_jacobian)
from .prior_decoder import decode_angle_bins_with_prior, compute_dual_axis_rad_depth

I = np.eye(13)
J = np.eye(3)
S3 = skew(E3)


@dataclass
class DynamicRADConfig:
    g: float = 9.81
    drag: float = .12
    tau_omega: float = 1.5
    tau_thrust: float = .8
    R_cam_from_world: np.ndarray | None = None
    pixel_std: float = 2.5
    min_z_std: float = .15
    max_z_std: float = 20.
    depth_std: float = 1.
    rpy_std: tuple = (.09, .09, .17)
    symmetry_order: int = 4
    # 99.9 percent chi-square thresholds
    gates: tuple = (13.816, 10.828, 16.266)
    # Continuous noise amplitudes for v, theta, omega and thrust
    process_std: tuple = (1.2, .08, 2., 3.)
    depth_fusion_mode: str = "rad_replace"
    ci_weight: float = .5
    require_attitude_for_init: bool = True


@dataclass
class DynamicRADObservation:
    center_uv: object = None
    depth_z: float | None = None
    rpy_meas: object = None
    roll_24: object = None
    pitch_24: object = None
    yaw_24: object = None
    log_sigma_depth: float | None = None
    lwh: object = None
    box_wh_px: object = None
    fx: float = 1.
    fy: float = 1.
    cx: float = 0.
    cy: float = 0.
    box_2d: object = None
    z_geo: float | None = None
    z_delta: float = 0.
    raw_prediction: dict | None = None

    @property
    def z_pred(self):
        return self.depth_z


@dataclass
class DynamicRADState:
    p_cam: np.ndarray = field(default_factory=lambda: np.array([0., 0., 10.]))
    v_cam: np.ndarray = field(default_factory=lambda: np.zeros(3))
    R_local: np.ndarray = field(default_factory=lambda: J.copy())
    omega: np.ndarray = field(default_factory=lambda: np.zeros(3))
    a_T: float = 9.81

    def inject(self, d):
        self.p_cam = self.p_cam + d[:3]
        self.v_cam = self.v_cam + d[3:6]
        self.R_local = self.R_local @ exp_so3(d[6:9])
        self.omega = self.omega + d[9:12]
        self.a_T += d[12]


@dataclass
class DynamicRADStepResult:
    state: DynamicRADState
    P: np.ndarray
    coasting: bool = False
    uv_gated: bool = False
    depth_gated: bool = False
    rot_gated: bool = False
    decoded: dict = field(default_factory=dict)
    z_rad_dual: float | None = None
    z_fused: float | None = None
    initialized: bool = False
    track_lost: bool = False


class _TrackLost(Exception):
    """A prediction or correction left the positive camera half-space."""


def _finite_scalar(value, positive=False):
    if np.ndim(value) != 0:
        raise ValueError("Expected a scalar")
    value = float(value)
    if not np.isfinite(value) or (positive and value <= 0):
        raise ValueError("Invalid scalar measurement")
    return value


def _finite_vector(value, size):
    vector = np.asarray(value, dtype=float)
    if vector.shape != (size,) or not np.isfinite(vector).all():
        raise ValueError(f"Expected {size} finite values")
    return vector


def _validated_observation(obs):
    o = copy(obs)
    o.fx = _finite_scalar(o.fx, positive=True)
    o.fy = _finite_scalar(o.fy, positive=True)
    o.cx = _finite_scalar(o.cx)
    o.cy = _finite_scalar(o.cy)
    if o.depth_z is not None:
        o.depth_z = _finite_scalar(o.depth_z, positive=True)
    for name, size in (("center_uv", 2), ("rpy_meas", 3), ("roll_24", 24),
                       ("pitch_24", 24), ("yaw_24", 24)):
        value = getattr(o, name)
        if value is not None:
            setattr(o, name, _finite_vector(value, size))
    if sum(v is not None for v in (o.roll_24, o.pitch_24, o.yaw_24)) in (1, 2):
        raise ValueError("Angle bins require all three axes")
    return o


def _check_position(p):
    if not np.isfinite(p).all() or p[2] <= .05:
        raise _TrackLost


def projection(p):
    x, y, z = p
    if z <= 0:
        raise ValueError("Projection requires positive depth")
    uv = np.array([x, y]) / z
    return uv, np.array([[1., 0., -uv[0]], [0., 1., -uv[1]]]) / z


class DynamicRADESKF:
    def __init__(self, config=None, state=None, P=None):
        self.config = c = config or DynamicRADConfig()
        if (c.depth_fusion_mode not in ("rad_replace", "covariance_intersection")
                or not 0 <= c.ci_weight <= 1):
            raise ValueError("Invalid depth fusion configuration")
        self.state = deepcopy(state) if state is not None else DynamicRADState(a_T=c.g)
        self.initialized = state is not None
        self.P = (np.diag(np.repeat([4., 9., .25, 2., 4.], [3, 3, 3, 3, 1]))
                  if P is None else np.array(P, dtype=float, copy=True))
        self.Q = np.diag(np.repeat([0., *c.process_std], [3, 3, 3, 3, 1])**2)
        self.gravity = np.array([0., c.g, 0.])
        if c.R_cam_from_world is not None:
            self.gravity = c.R_cam_from_world @ self.gravity

    def transition_jacobian(self, dt):
        s, c = self.state, self.config
        B = P_L2C @ s.R_local
        A = np.zeros((13, 13))
        A[:3, 3:6] = J
        A[3:6, 3:6] = -c.drag * J
        A[3:6, 6:9] = -s.a_T * B @ S3
        A[3:6, 12] = B[:, 2]
        A[6:9, 6:9] = -skew(s.omega)
        A[6:9, 9:12] = J
        A[9:12, 9:12] = -J / c.tau_omega
        A[12, 12] = -1 / c.tau_thrust
        D = A * dt
        return I + D + .5 * (D @ D)

    def predict(self, dt, g_cam=None):
        if not np.isfinite(dt) or dt < 0:
            raise ValueError("Expected finite nonnegative dt")
        s, c = self.state, self.config
        g = self.gravity if g_cam is None else np.asarray(g_cam)
        # Bound integration steps for dropped frames.
        n = max(1, int(np.ceil(dt / .05)))
        h = dt / n
        for _ in range(n):
            F = self.transition_jacobian(h)
            B = P_L2C @ s.R_local
            vm = s.v_cam + .5*h*(g + s.a_T*B[:, 2] - c.drag*s.v_cam)
            wm = s.omega * (1 - .5*h/c.tau_omega)
            tm = s.a_T + .5*h*(c.g - s.a_T)/c.tau_thrust
            axis = B @ (exp_so3(.5*h*s.omega) @ E3)
            position = s.p_cam + h*vm
            _check_position(position)
            s.p_cam = position
            s.v_cam = s.v_cam + h*(g + tm*axis - c.drag*vm)
            s.R_local = s.R_local @ exp_so3(h*wm)
            s.omega = s.omega - h*wm/c.tau_omega
            s.a_T += h*(c.g - tm)/c.tau_thrust
            P = F @ self.P @ F.T + h*self.Q
            self.P = .5*(P + P.T)
        return s

    def _update(self, y, H, V, gate):
        PH = self.P @ H.T
        S = H @ PH + V
        if not np.isfinite(y).all() or not np.isfinite(S).all():
            return True
        try:
            sol = np.linalg.solve(S, np.column_stack((y, PH.T)))
        except np.linalg.LinAlgError:
            return True
        if y @ sol[:, 0] > gate:
            return True
        K = sol[:, 1:].T
        d = K @ y
        _check_position(self.state.p_cam + d[:3])
        self.state.inject(d)
        M = I - K @ H
        P = M @ self.P @ M.T + K @ V @ K.T
        G = J - .5*skew(d[6:9])
        P[6:9] = G @ P[6:9]
        P[:, 6:9] = P[:, 6:9] @ G.T
        self.P = .5*(P + P.T)
        return False

    def _angles(self, o, out):
        c = self.config
        vectors = (o.roll_24, o.pitch_24, o.yaw_24)
        if all(v is None for v in vectors):
            R = None if o.rpy_meas is None else rpy_xyz_to_R(*o.rpy_meas)
            return R, np.array(c.rpy_std)
        prior = R_to_rpy_xyz(self.state.R_local)
        jac = euler_xyz_right_jacobian(*prior[:2])
        if abs(np.cos(prior[1])) < 1e-6:
            # Roll and yaw are inseparable at gimbal lock.
            prior_var = np.full(3, np.inf)
        else:
            inv = np.linalg.inv(jac)
            prior_var = np.diag(inv @ self.P[6:9, 6:9] @ inv.T)
        angles, std = [], []
        for i, name in enumerate(("roll", "pitch", "yaw")):
            order = c.symmetry_order if i == 2 else 1
            cap = 12. if order == 4 else 5.
            k = cap / (1 + cap*prior_var[i]) if self.initialized else 0.
            d = decode_angle_bins_with_prior(vectors[i], prior[i], k, symmetry_order=order)
            out.decoded[name] = d
            angles.append(d["theta_map"])
            std.append(d["sigma_rad"])
        return rpy_xyz_to_R(*angles), np.array(std)

    def _depth(self, o, R, out):
        c = self.config
        sigma = c.depth_std
        if o.log_sigma_depth is not None and np.isfinite(o.log_sigma_depth):
            sigma = np.exp(np.clip(o.log_sigma_depth, -30, 30))
        variance = np.clip(sigma, c.min_z_std, c.max_z_std)**2
        direct = o.depth_z
        if direct is not None and np.isfinite(direct) and direct > .05:
            out.z_fused = direct
        if (o.lwh is None or o.box_wh_px is None or np.shape(o.lwh) != (3,)
                or np.shape(o.box_wh_px) != (2,)):
            return variance if out.z_fused is not None else None
        inputs = np.r_[o.lwh, o.box_wh_px, o.fx, o.fy]
        if not np.isfinite(inputs).all() or np.any(inputs <= 0):
            return variance if out.z_fused is not None else None
        z = compute_dual_axis_rad_depth(R, o.lwh, o.box_wh_px, o.fx, o.fy,
                                        o.z_delta)["z_rad_dual"]
        if not np.isfinite(z) or z <= .05:
            return variance if out.z_fused is not None else None
        out.z_rad_dual = z
        if o.z_geo is not None:
            # The network residual is already included exactly once.
            out.z_fused = z
            return variance
        rel = c.pixel_std / max(1., np.linalg.norm(o.box_wh_px))
        geo_var = max(c.min_z_std, z*np.hypot(rel, .04))**2
        if out.z_fused is None or c.depth_fusion_mode == "rad_replace":
            out.z_fused = z
            return geo_var
        # Covariance intersection for unknown correlation, equal weights by default.
        a, b = c.ci_weight/variance, (1-c.ci_weight)/geo_var
        out.z_fused = (a*direct + b*z)/(a+b)
        return 1/(a+b)

    def step(self, obs, dt):
        if not np.isfinite(dt) or dt < 0:
            raise ValueError("Expected finite nonnegative dt")
        out = DynamicRADStepResult(self.state, self.P, obs is None)
        if obs is not None:
            try:
                obs = _validated_observation(obs)
            except (TypeError, ValueError, OverflowError):
                return DynamicRADStepResult(deepcopy(self.state), self.P.copy(),
                                            coasting=True, initialized=self.initialized)
        try:
            if self.initialized:
                self.predict(dt)
            if obs is not None:
                self._observe(obs, out)
        except _TrackLost:
            self.__init__(self.config)
            out.track_lost = True
        out.initialized = self.initialized
        out.coasting |= not self.initialized
        out.state, out.P = deepcopy(self.state), self.P.copy()
        return out

    def _observe(self, o, out):
        s, c = self.state, self.config
        focal = np.array([o.fx, o.fy], dtype=float)
        center = o.center_uv
        principal = np.array([o.cx, o.cy], dtype=float)
        uv = None
        if center is not None:
            uv = (center-principal)/focal
            V = np.diag((c.pixel_std/focal)**2)
        if self.initialized:
            if uv is not None:
                pred, Hp = projection(s.p_cam)
                out.uv_gated = self._update(uv-pred, Hp @ I[:3], V, c.gates[0])
        elif uv is None:
            return

        try:
            R, std = self._angles(o, out)
        except (TypeError, ValueError):
            out.rot_gated = True
            if not self.initialized:
                return
            R = None
        if R is not None and not np.isfinite(R).all():
            out.rot_gated = True
            if not self.initialized:
                return
            R = None
        if not self.initialized and c.require_attitude_for_init and R is None:
            return
        if R is not None:
            jac = euler_xyz_right_jacobian(*R_to_rpy_xyz(R)[:2])
            V_rot = jac @ np.diag(std**2) @ jac.T
            if self.initialized:
                out.rot_gated = self._update(log_so3(s.R_local.T @ R), I[6:9],
                                             V_rot, c.gates[2])
        attitude = s.R_local if self.initialized or R is None else R
        variance = self._depth(o, attitude, out)
        if variance is None:
            return
        if self.initialized:
            out.depth_gated = self._update(np.array([out.z_fused-s.p_cam[2]]),
                                           I[2:3], np.array([[variance]]), c.gates[1])
            return

        # Commit only after the complete bootstrap measurement is valid.
        position = np.r_[uv, 1.] * out.z_fused
        T = np.column_stack((J[:, :2]*out.z_fused, np.r_[uv, 1.]))
        covariance = T @ np.diag([*V.diagonal(), variance]) @ T.T
        if not np.isfinite(position).all() or not np.isfinite(covariance).all():
            return
        s.p_cam = position
        self.P[:3, :3] = covariance
        self.P[:3, 3:] = self.P[3:, :3] = 0
        if R is not None:
            s.R_local = R
            self.P[6:9, :] = self.P[:, 6:9] = 0
            self.P[6:9, 6:9] = V_rot
        self.initialized = True
