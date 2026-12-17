"""Only proper local rotations enter SO(3) operations."""
import numpy as np
from scipy.spatial.transform import Rotation

P_L2C = np.array([[0., 1., 0.], [0., 0., -1.], [1., 0., 0.]])
E1, E2, E3 = np.eye(3)


def skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def exp_so3(omega):
    W = skew(omega)
    q = np.dot(omega, omega)
    if q < 1e-14:
        a, b = 1 - q / 6, .5 - q / 24
    else:
        t = np.sqrt(q)
        a, b = np.sin(t) / t, 2 * np.sin(t / 2)**2 / q
    return np.eye(3) + a * W + b * (W @ W)


def log_so3(R):
    return Rotation.from_matrix(R).as_rotvec()


def wrap_angle(rad):
    return (np.asarray(rad) + np.pi) % (2 * np.pi) - np.pi


def rpy_xyz_to_R(roll, pitch, yaw):
    return Rotation.from_euler("xyz", [roll, pitch, yaw]).as_matrix()


def R_to_rpy_xyz(R):
    return Rotation.from_matrix(R).as_euler("xyz")


def geodesic_angle_rad(R1, R2):
    return np.linalg.norm(log_so3(R1.T @ R2))


def body_axes_in_camera(R_local):
    A = P_L2C @ R_local
    return dict(zip(("x_fwd_cam", "y_right_cam", "z_up_cam"), A.T)), A


def euler_xyz_right_jacobian(roll, pitch):
    """Map extrinsic XYZ increments to body-frame rotation vectors."""
    sr, cr = np.sin(roll), np.cos(roll)
    sp, cp = np.sin(pitch), np.cos(pitch)
    return np.array([[1., 0., -sp], [0., cr, sr*cp], [0., -sr, cr*cp]])
