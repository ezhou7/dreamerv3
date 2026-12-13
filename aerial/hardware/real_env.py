"""Real-drone environment: live sensor data in the same format as the sim.

RealDroneEnv reads the newest values from the sensor readers
(mavlink_source, lidar_source, camera_source) at a fixed STEP_RATE_HZ
clock and returns Gymnasium-style tuples, so it can be wrapped by
embodied.envs.from_gym.FromGym exactly like Aerial-hover-12in-v0.

Observation keys (all float32 unless noted; NaN never leaves this file):
  vector  (22,)  canonical spec vector, aerial/spec/interface.py. Same
                 layout as the sim, so a trained hover policy reads it
                 unchanged.
  battery (4,)   [voltage V, current A, remaining 0..1, used Ah]
                 (0 where the flight controller does not report it)
  lidar   (2,)   [distance to target m (0 if invalid), valid 0/1]
  status  (4,)   [armed, attitude fresh, position fresh, EKF position ok]
  image   (H,W,3) uint8 RGB, only when a camera is given

Pick keys with `extras`. The trained F450 policy only uses "vector";
Dreamer's encoder picks keys by regex (enc.simple.mlp_keys / cnn_keys),
so extra keys do not disturb it. A model trained with extras needs the
same keys at run time.

READ-ONLY: step() does not send the action to the drone. The action is
only recorded (as last_action in the vector). With action_source=
"measured" the recorded action is rebuilt from the measured body rates
and throttle instead, for logging flights flown by a pilot.
"""
import time

import numpy as np

from aerial.spec.interface import (
    ACTION_DIM, MAX_BODY_RATE_RPY, OBS_DIM, STEP_RATE_HZ, TARGET_POSITION,
    get_obs_vector, upright_from_R,
)
from aerial.spec.reward import RewardState, step_reward

ALL_EXTRAS = ("battery", "lidar", "status", "image")
DEFAULT_EXTRAS = ("battery", "lidar", "status")

# Data older than this is "stale". Attitude/position stream at 50 Hz.
DEFAULT_MAX_AGE_S = {"att": 0.1, "pos": 0.2, "lidar": 0.2, "image": 0.2,
                     "battery": 2.0}
LINK_LOST_S = 1.0          # end the episode if attitude is this old


# --- spaces (Gymnasium if installed; the Orange Pi venv may not have it) ---
try:
    from gymnasium.spaces import Box, Dict as DictSpace
except ImportError:  # pragma: no cover - exercised on the Pi only
    class Box:
        def __init__(self, low, high, shape, dtype):
            self.shape, self.dtype = tuple(shape), np.dtype(dtype)
            self.low = np.full(shape, low, dtype)
            self.high = np.full(shape, high, dtype)

    class DictSpace:
        def __init__(self, spaces):
            self.spaces = dict(spaces)


def _value(state, key, default=None):
    v = state.get(key)
    return default if v is None else v[0]


def _age(state, key, now):
    v = state.get(key)
    return np.inf if v is None else now - v[1]


def _num(x):
    x = float(x)
    return 0.0 if not np.isfinite(x) else x


class RealDroneEnv:
    """Gymnasium-style env over live sensors. See module docstring."""

    metadata = {"render_modes": []}

    def __init__(self, mavlink, lidar=None, camera=None, *,
                 extras=DEFAULT_EXTRAS, image_size=(64, 64),
                 target=TARGET_POSITION, target_mode="spawn",
                 step_hz=STEP_RATE_HZ, max_steps=None,
                 action_source="policy", end_on_disarm=True,
                 max_age_s=None, wait_s=10.0, start=True):
        """
        Args:
          mavlink: MavlinkReader (required: position, attitude, battery).
          lidar, camera: LidarReader / CameraReader, or None.
          extras: observation keys to add next to "vector".
          target: hover target (3,), ENU metres.
          target_mode: "spawn" = target is relative to the position at
            reset() (the sim spawns at the origin with the target 1 m up);
            "origin" = target is relative to the EKF origin.
          action_source: "policy" records the action passed to step();
            "measured" rebuilds it from gyro and throttle.
          max_steps: truncate after this many steps (None = no limit).
          wait_s: reset() waits this long for the first attitude. Position
            may come later (indoors: once visual odometry runs); until then
            the vector holds position 0 and status[2] (position fresh) is 0.
        """
        extras = tuple(extras)
        unknown = set(extras) - set(ALL_EXTRAS)
        if unknown:
            raise ValueError(f"unknown extras {sorted(unknown)}")
        if "image" in extras and camera is None:
            raise ValueError("extras has 'image' but no camera was given")
        if action_source not in ("policy", "measured"):
            raise ValueError("action_source must be 'policy' or 'measured'")
        if target_mode not in ("spawn", "origin"):
            raise ValueError("target_mode must be 'spawn' or 'origin'")

        self.mavlink, self.lidar, self.camera = mavlink, lidar, camera
        self.extras = extras
        self.image_size = tuple(int(s) for s in image_size)
        self.target_offset = np.asarray(target, np.float64).reshape(3)
        self.target_mode = target_mode
        self.dt = 1.0 / float(step_hz)
        self.max_steps = max_steps
        self.action_source = action_source
        self.end_on_disarm = end_on_disarm
        self.max_age_s = {**DEFAULT_MAX_AGE_S, **(max_age_s or {})}
        self.wait_s = float(wait_s)

        self.action_space = Box(-1.0, 1.0, (ACTION_DIM,), np.float32)
        spaces = {"vector": Box(-np.inf, np.inf, (OBS_DIM,), np.float32)}
        if "battery" in extras:
            spaces["battery"] = Box(-np.inf, np.inf, (4,), np.float32)
        if "lidar" in extras:
            spaces["lidar"] = Box(-np.inf, np.inf, (2,), np.float32)
        if "status" in extras:
            spaces["status"] = Box(0.0, 1.0, (4,), np.float32)
        if "image" in extras:
            spaces["image"] = Box(0, 255, (*self.image_size, 3), np.uint8)
        self.observation_space = DictSpace(spaces)

        self._target = self.target_offset.copy()
        self._origin_z = 0.0
        self._anchor_pending = False
        self._last_action = np.zeros(ACTION_DIM, np.float32)
        self._reward_state = RewardState.initial(action_dim=ACTION_DIM)
        self._next_tick = 0.0
        self._steps = 0
        self._was_armed = False
        self.overruns = 0
        if start:
            for r in (mavlink, lidar, camera):
                if r is not None:
                    r.start()

    # --- Gymnasium API ----------------------------------------------------
    def reset(self, *, seed=None, options=None):
        deadline = time.monotonic() + self.wait_s
        while True:
            st = self.mavlink.latest()
            # Attitude is enough to start: indoors there is no position
            # until visual odometry runs. status[2] says if pos is fresh.
            if "R" in st:
                break
            if time.monotonic() > deadline:
                raise TimeoutError(
                    "no attitude from the flight controller after "
                    f"{self.wait_s:.0f} s (device {self.mavlink.device}"
                    f" -> {getattr(self.mavlink, 'port', None)}, "
                    f"error={self.mavlink.error}, "
                    f"messages={self.mavlink.msg_counts})")
            time.sleep(0.05)

        self._target = self.target_offset.copy()
        self._origin_z = 0.0
        # "spawn": anchor the target at the first position we get, now or
        # later in the episode (no position yet = anchor pending).
        self._anchor_pending = self.target_mode == "spawn"
        self._anchor(st)
        self._last_action = np.zeros(ACTION_DIM, np.float32)
        self._reward_state = RewardState.initial(action_dim=ACTION_DIM)
        self._steps = 0
        self._was_armed = bool(_value(st, "armed", False))
        self.overruns = 0
        self._next_tick = time.monotonic() + self.dt
        obs, info, _ = self._observe(self._last_action)
        return obs, info

    def step(self, action):
        action = np.clip(np.asarray(action, np.float32).reshape(ACTION_DIM),
                         -1.0, 1.0)
        self._wait_tick()
        self._steps += 1

        st = self.mavlink.latest()
        if self.action_source == "measured":
            action = self._measured_action(st)
        obs, info, s = self._observe(action)

        reward, terms = step_reward(
            pos_err=s["pos"] - self._target, vel=s["vel"], gyro=s["gyro"],
            up_axis=upright_from_R(s["R"]),
            altitude=s["pos"][2] - self._origin_z,
            action=action, state=self._reward_state)
        info.update({f"reward/{k}": v for k, v in terms.items()})

        armed = bool(_value(st, "armed", False))
        self._was_armed |= armed
        terminated = bool(s["R"][2, 2] < 0.0)          # flipped over
        link_lost = info["age/att"] > LINK_LOST_S
        disarmed = self.end_on_disarm and self._was_armed and not armed
        too_long = self.max_steps is not None and self._steps >= self.max_steps
        truncated = bool(link_lost or disarmed or too_long) and not terminated
        info["end_reason"] = (
            "flipped" if terminated else "link_lost" if link_lost else
            "disarmed" if disarmed else "max_steps" if too_long else "")
        self._last_action = action
        return obs, float(reward), terminated, truncated, info

    def close(self):
        for r in (self.mavlink, self.lidar, self.camera):
            if r is not None:
                r.stop()

    # --- internals --------------------------------------------------------
    def _wait_tick(self):
        now = time.monotonic()
        if now < self._next_tick:
            time.sleep(self._next_tick - now)
            self._next_tick += self.dt
        else:
            # Late: count it and restart the clock instead of bursting.
            if now - self._next_tick > 0.5 * self.dt:
                self.overruns += 1
            self._next_tick = now + self.dt

    def _measured_action(self, st):
        """Best guess of the action a pilot is applying, in [-1, 1]^4."""
        gyro = np.asarray(_value(st, "gyro", np.zeros(3)), np.float64)
        throttle = _num(_value(st, "throttle", 0.0))
        a = np.empty(ACTION_DIM, np.float32)
        a[:3] = gyro / MAX_BODY_RATE_RPY
        a[3] = throttle * 2.0 - 1.0
        return np.clip(a, -1.0, 1.0)

    def _anchor(self, st):
        if self._anchor_pending and "pos" in st:
            pos = np.asarray(_value(st, "pos"), np.float64)
            self._target = pos + self.target_offset
            self._origin_z = float(pos[2])
            self._anchor_pending = False

    def _observe(self, last_action):
        now = time.monotonic()
        st = self.mavlink.latest()
        self._anchor(st)
        s = {
            "pos": np.asarray(_value(st, "pos", np.zeros(3)), np.float64),
            "vel": np.asarray(_value(st, "vel", np.zeros(3)), np.float64),
            "R": np.asarray(_value(st, "R", np.eye(3)), np.float64),
            "gyro": np.asarray(_value(st, "gyro", np.zeros(3)), np.float64),
        }
        age_att = _age(st, "R", now)
        age_pos = _age(st, "pos", now)
        age_bat = _age(st, "battery_v", now)
        info = {
            "time": now,
            "age/att": age_att, "age/pos": age_pos, "age/battery": age_bat,
            "age/heartbeat": _age(st, "heartbeat", now),
            "pos_enu": s["pos"].copy(), "vel_enu": s["vel"].copy(),
            "target_enu": self._target.copy(),
            "target_dist_m": float(np.linalg.norm(s["pos"] - self._target)),
            "armed": bool(_value(st, "armed", False)),
            "mode": _value(st, "mode", ""),
            "throttle": _num(_value(st, "throttle", np.nan)),
            "fc_range_m": _num(_value(st, "fc_range_m", np.nan)),
            "ekf_flags": int(_value(st, "ekf_flags", 0)),
            "measured_action": self._measured_action(st),
            "overruns": self.overruns,
        }

        obs = {"vector": get_obs_vector(
            pos=s["pos"], vel=s["vel"], R=s["R"], gyro=s["gyro"],
            last_action=last_action, target=self._target)}

        if "battery" in self.extras:
            obs["battery"] = np.array([
                _num(_value(st, "battery_v", np.nan)),
                _num(_value(st, "battery_a", np.nan)),
                _num(_value(st, "battery_frac", np.nan)),
                _num(_value(st, "battery_mah", 0.0)) / 1000.0,
            ], np.float32)

        if self.lidar is not None:
            lst = self.lidar.latest()
            dist = float(_value(lst, "distance_m", np.nan))
            age_lidar = _age(lst, "distance_m", now)
            valid = np.isfinite(dist) and age_lidar <= self.max_age_s["lidar"]
            info.update({"lidar_m": _num(dist), "lidar_signal":
                         int(_value(lst, "signal", 0)), "age/lidar": age_lidar})
        else:
            dist, valid = np.nan, False
        if "lidar" in self.extras:
            obs["lidar"] = np.array([dist if valid else 0.0, float(valid)],
                                    np.float32)

        if "status" in self.extras:
            obs["status"] = np.array([
                float(info["armed"]),
                float(age_att <= self.max_age_s["att"]),
                float(age_pos <= self.max_age_s["pos"]),
                float(bool(_value(st, "ekf_pos_ok", False))),
            ], np.float32)

        if "image" in self.extras:
            cst = self.camera.latest()
            frame = _value(cst, "frame")
            info["age/image"] = _age(cst, "frame", now)
            obs["image"] = (self._resize(frame) if frame is not None else
                            np.zeros((*self.image_size, 3), np.uint8))
        return obs, info, s

    def _resize(self, frame):
        import cv2
        h, w = self.image_size
        return cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)


def make_env(device="auto", baud=115200, lidar_bus=5, lidar_address=0x62,
             camera=None, **kwargs):
    """Build RealDroneEnv with the default Orange Pi 5 wiring.

    lidar_bus=None skips the LIDAR; camera=None skips the camera (pass
    "auto" or a device path, and add "image" to extras to use it).
    """
    from aerial.hardware.mavlink_source import MavlinkReader
    mav = MavlinkReader(device, baud)
    lid = cam = None
    if lidar_bus is not None:
        from aerial.hardware.lidar_source import LidarReader
        lid = LidarReader(lidar_bus, lidar_address)
    if camera is not None:
        from aerial.hardware.camera_source import DEFAULT_DEVICE, CameraReader
        cam = CameraReader(DEFAULT_DEVICE if camera == "auto" else camera)
    return RealDroneEnv(mav, lid, cam, **kwargs)


try:  # Register for FromGym('Aerial-real-v0') when Gymnasium is present.
    from gymnasium.envs.registration import register, registry
    if "Aerial-real-v0" not in registry:
        register(id="Aerial-real-v0",
                 entry_point="aerial.hardware.real_env:make_env")
except ImportError:  # pragma: no cover
    pass
