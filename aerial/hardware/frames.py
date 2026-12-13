"""Frame conversions from ArduPilot conventions to aerial/spec conventions.

ArduPilot (MAVLink) uses:
  * world frame NED (x north, y east, z down),
  * body frame FRD (x forward, y right, z down).

aerial/spec/interface.py (the sim and the trained policy) uses:
  * world frame ENU, z-up,
  * body frame FLU (x forward, y left, z up),
  * R = rotation matrix body -> world.

Every number that leaves aerial/hardware/ must be in the spec frames.
"""
import numpy as np

# NED -> ENU: swap x/y, flip z. Symmetric, so it is its own inverse.
NED_TO_ENU = np.array([[0.0, 1.0, 0.0],
                       [1.0, 0.0, 0.0],
                       [0.0, 0.0, -1.0]], dtype=np.float64)
# FRD <-> FLU: flip y and z. Also its own inverse.
FRD_TO_FLU = np.diag([1.0, -1.0, -1.0])


def ned_to_enu(v):
    """(3,) vector in NED -> (3,) vector in ENU."""
    v = np.asarray(v, dtype=np.float64).reshape(3)
    return np.array([v[1], v[0], -v[2]])


def frd_to_flu(v):
    """(3,) body vector in FRD -> (3,) body vector in FLU."""
    v = np.asarray(v, dtype=np.float64).reshape(3)
    return np.array([v[0], -v[1], -v[2]])


def quat_wxyz_to_R(q):
    """Unit quaternion (w, x, y, z) -> 3x3 rotation matrix."""
    w, x, y, z = (float(c) for c in q)
    n = w * w + x * x + y * y + z * z
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    return np.array([
        [1 - s * (y * y + z * z), s * (x * y - w * z), s * (x * z + w * y)],
        [s * (x * y + w * z), 1 - s * (x * x + z * z), s * (y * z - w * x)],
        [s * (x * z - w * y), s * (y * z + w * x), 1 - s * (x * x + y * y)],
    ])


def euler_to_R(roll, pitch, yaw):
    """ArduPilot Euler angles (ZYX, FRD->NED) -> 3x3 rotation matrix."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array([
        [cp * cy, sr * sp * cy - cr * sy, cr * sp * cy + sr * sy],
        [cp * sy, sr * sp * sy + cr * cy, cr * sp * sy - sr * cy],
        [-sp, sr * cp, cr * cp],
    ])


def R_frd_ned_to_flu_enu(R_ned_frd):
    """Body(FRD)->NED rotation -> body(FLU)->ENU rotation (spec R)."""
    return NED_TO_ENU @ np.asarray(R_ned_frd, dtype=np.float64) @ FRD_TO_FLU
