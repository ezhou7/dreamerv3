"""Tests for aerial/hardware: frames, MAVLink parsing, env, recorder.

No drone needed. The MAVLink test sends real MAVLink2 packets over
local UDP, so the parsing path is the same as on the serial port.

Run:  venv/bin/python -m pytest aerial/tests/test_hardware_io.py -q
"""
import os
import socket
import time

import numpy as np
import pytest

from aerial.hardware import frames
from aerial.hardware.real_env import RealDroneEnv
from aerial.hardware.record import EpisodeWriter, load_episode
from aerial.hardware.sources import Reader
from aerial.spec.interface import OBS_DIM, get_obs_vector


# --- frames ---------------------------------------------------------------
def test_level_nose_north_is_yaw_90_in_enu():
    R = frames.R_frd_ned_to_flu_enu(frames.quat_wxyz_to_R((1, 0, 0, 0)))
    np.testing.assert_allclose(R @ [1, 0, 0], [0, 1, 0], atol=1e-12)  # nose N
    np.testing.assert_allclose(R @ [0, 1, 0], [-1, 0, 0], atol=1e-12)  # left W
    assert R[2, 2] == pytest.approx(1.0)                              # upright


def test_roll_right_lifts_left_side():
    # ArduPilot roll +0.3 rad = right side down, so body-left (FLU +y)
    # points up in the world.
    R = frames.R_frd_ned_to_flu_enu(frames.euler_to_R(0.3, 0.0, 0.0))
    assert (R @ [0, 1, 0])[2] == pytest.approx(np.sin(0.3))


def test_pitch_up_raises_nose():
    R = frames.R_frd_ned_to_flu_enu(frames.euler_to_R(0.0, 0.2, 0.0))
    assert (R @ [1, 0, 0])[2] == pytest.approx(np.sin(0.2))


def test_quat_matches_euler():
    rpy = (0.1, -0.2, 2.5)
    cr, sr = np.cos(rpy[0] / 2), np.sin(rpy[0] / 2)
    cp, sp = np.cos(rpy[1] / 2), np.sin(rpy[1] / 2)
    cy, sy = np.cos(rpy[2] / 2), np.sin(rpy[2] / 2)
    q = (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
         cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy)
    np.testing.assert_allclose(frames.quat_wxyz_to_R(q),
                               frames.euler_to_R(*rpy), atol=1e-12)


def test_vectors():
    np.testing.assert_allclose(frames.ned_to_enu([1, 2, 3]), [2, 1, -3])
    np.testing.assert_allclose(frames.frd_to_flu([1, 2, 3]), [1, -2, -3])


# --- MAVLink over UDP -----------------------------------------------------
def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_mavlink_reader_parses_and_requests_streams():
    pytest.importorskip("pymavlink")
    from pymavlink import mavutil
    from aerial.hardware.mavlink_source import MavlinkReader
    mav = mavutil.mavlink

    port = _free_port()
    reader = MavlinkReader(f"udpin:127.0.0.1:{port}").start()
    fc = mavutil.mavlink_connection(f"udpout:127.0.0.1:{port}",
                                    source_system=1, source_component=1)
    try:
        requested, legacy = set(), set()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            fc.mav.heartbeat_send(
                mav.MAV_TYPE_QUADROTOR, mav.MAV_AUTOPILOT_ARDUPILOTMEGA,
                mav.MAV_MODE_FLAG_SAFETY_ARMED
                | mav.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, 0, 0)  # STABILIZE
            fc.mav.attitude_quaternion_send(0, 1, 0, 0, 0, 0.1, 0.2, 0.3)
            fc.mav.local_position_ned_send(0, 1.0, 2.0, -3.0, 0.1, 0.2, -0.3)
            fc.mav.sys_status_send(0, 0, 0, 0, 15800, 1234, 76, 0, 0, 0, 0, 0, 0)
            fc.mav.vfr_hud_send(0, 0, 0, 40, 0, 0)
            fc.mav.distance_sensor_send(0, 10, 4000, 150, 0, 0, 25, 0)
            fc.mav.ekf_status_report_send(0x3F, 0, 0, 0, 0, 0)
            while (m := fc.recv_match(type=["COMMAND_LONG",
                                             "REQUEST_DATA_STREAM"],
                                       blocking=False)):
                if m.get_type() == "REQUEST_DATA_STREAM":
                    legacy.add(int(m.req_stream_id))
                elif m.command == mav.MAV_CMD_SET_MESSAGE_INTERVAL:
                    requested.add(int(m.param1))
            st = reader.latest()
            if requested and legacy and {"R", "pos", "battery_v", "throttle",
                              "fc_range_m", "ekf_pos_ok"} <= set(st):
                break
            time.sleep(0.05)
        st = {k: v[0] for k, v in reader.latest().items()}
    finally:
        reader.stop()
        fc.close()

    assert mav.MAVLINK_MSG_ID_ATTITUDE_QUATERNION in requested
    assert mav.MAVLINK_MSG_ID_LOCAL_POSITION_NED in requested
    # ArduCopter 3.6 ignores SET_MESSAGE_INTERVAL; legacy requests too.
    assert mav.MAV_DATA_STREAM_EXTRA1 in legacy
    assert mav.MAV_DATA_STREAM_POSITION in legacy
    assert st["armed"] is True and st["mode"] == "STABILIZE"
    np.testing.assert_allclose(st["pos"], [2.0, 1.0, 3.0])
    np.testing.assert_allclose(st["vel"], [0.2, 0.1, 0.3], atol=1e-6)
    np.testing.assert_allclose(st["gyro"], [0.1, -0.2, -0.3], atol=1e-6)
    assert st["R"][2, 2] == pytest.approx(1.0)
    assert st["battery_v"] == pytest.approx(15.8)
    assert st["battery_a"] == pytest.approx(12.34)
    assert st["battery_frac"] == pytest.approx(0.76)
    assert st["throttle"] == pytest.approx(0.40)
    assert st["fc_range_m"] == pytest.approx(1.5)
    assert st["ekf_pos_ok"]


# --- env with fake readers ------------------------------------------------
class FakeReader(Reader):
    def __init__(self, **fields):
        super().__init__()
        self.device = "fake"
        self.msg_counts = {}
        self.set(**fields)

    def set(self, **fields):
        self._update(**fields)

    def start(self):
        return self

    def stop(self):
        pass


def _fake_fc(**over):
    fields = dict(pos=np.array([1.0, 2.0, 0.1]), vel=np.zeros(3),
                  R=np.eye(3), gyro=np.array([0.6, 0.0, 0.0]), armed=True,
                  mode="STABILIZE", battery_v=15.9, battery_a=np.nan,
                  battery_frac=0.8, throttle=0.5, ekf_pos_ok=True,
                  heartbeat=True)
    fields.update(over)
    return FakeReader(**fields)


def test_env_vector_matches_spec_and_spawn_target():
    fc = _fake_fc()
    env = RealDroneEnv(fc, FakeReader(distance_m=2.5, signal=100),
                       step_hz=1000)
    obs, info = env.reset()
    assert obs["vector"].shape == (OBS_DIM,)
    # spawn mode: target is 1 m above the reset position
    np.testing.assert_allclose(info["target_enu"], [1.0, 2.0, 1.1])
    a = np.array([0.1, -0.2, 0.3, 0.0], np.float32)
    obs, reward, term, trunc, info = env.step(a)
    expect = get_obs_vector([1.0, 2.0, 0.1], np.zeros(3), np.eye(3),
                            [0.6, 0, 0], a, target=[1.0, 2.0, 1.1])
    np.testing.assert_allclose(obs["vector"], expect, atol=1e-6)
    np.testing.assert_allclose(obs["lidar"], [2.5, 1.0])
    np.testing.assert_allclose(obs["battery"], [15.9, 0.0, 0.8, 0.0],
                               rtol=1e-6)           # NaN current -> 0
    np.testing.assert_allclose(obs["status"], [1, 1, 1, 1])
    assert np.isfinite(reward) and not term and not trunc
    for v in obs.values():
        assert np.all(np.isfinite(v))


def test_env_spaces_match_obs():
    env = RealDroneEnv(_fake_fc(), FakeReader(distance_m=1.0),
                       FakeReader(frame=np.zeros((480, 640, 3), np.uint8)),
                       extras=("battery", "lidar", "status", "image"),
                       image_size=(32, 48), step_hz=1000)
    obs, _ = env.reset()
    spaces = env.observation_space.spaces
    assert set(obs) == set(spaces)
    for k, v in obs.items():
        assert v.shape == spaces[k].shape, k
        assert v.dtype == spaces[k].dtype, k


def test_lidar_invalid_and_stale_become_zero_with_flag():
    lid = FakeReader(distance_m=np.nan)
    env = RealDroneEnv(_fake_fc(), lid, step_hz=1000)
    obs, _ = env.reset()
    np.testing.assert_allclose(obs["lidar"], [0.0, 0.0])
    lid._state["distance_m"] = (3.0, time.monotonic() - 5.0)   # old reading
    obs, *_ = env.step(np.zeros(4))
    np.testing.assert_allclose(obs["lidar"], [0.0, 0.0])


def test_measured_action_and_disarm_ends_episode():
    fc = _fake_fc()
    env = RealDroneEnv(fc, extras=("status",), step_hz=1000,
                       action_source="measured")
    env.reset()
    obs, _, term, trunc, info = env.step(np.zeros(4))
    np.testing.assert_allclose(obs["vector"][18:22], [0.1, 0, 0, 0],
                               atol=1e-6)            # 0.6 rad/s / 6, thr 0.5
    fc.set(armed=False)
    obs, _, term, trunc, info = env.step(np.zeros(4))
    assert trunc and not term and info["end_reason"] == "disarmed"


def test_flipped_is_terminal_and_link_lost_truncates():
    fc = _fake_fc()
    env = RealDroneEnv(fc, extras=(), step_hz=1000)
    env.reset()
    fc.set(R=np.diag([1.0, -1.0, -1.0]))
    *_, term, trunc, info = env.step(np.zeros(4))
    assert term and info["end_reason"] == "flipped"
    env.reset()
    fc.set(R=np.eye(3))
    fc._state["R"] = (np.eye(3), time.monotonic() - 2.0)
    *_, term, trunc, info = env.step(np.zeros(4))
    assert trunc and not term and info["end_reason"] == "link_lost"


def test_reset_times_out_without_flight_controller():
    env = RealDroneEnv(FakeReader(), extras=(), wait_s=0.1)
    with pytest.raises(TimeoutError):
        env.reset()


def test_env_keeps_50hz_clock():
    env = RealDroneEnv(_fake_fc(), extras=())
    env.reset()
    t0 = time.monotonic()
    for _ in range(25):
        env.step(np.zeros(4))
    assert 0.45 < time.monotonic() - t0 < 0.6


# --- recorder -------------------------------------------------------------
def test_writer_roundtrip_and_action_shift(tmp_path):
    fc = _fake_fc()
    env = RealDroneEnv(fc, FakeReader(distance_m=1.0), step_hz=1000,
                       action_source="measured")
    w = EpisodeWriter(str(tmp_path))
    obs, info = env.reset()
    w.add(obs, np.zeros(4), 0.0, True, False, False, info)
    for thr in (0.6, 0.7, 0.8):
        fc.set(throttle=thr)
        obs, r, term, trunc, info = env.step(np.zeros(4))
        w.add(obs, np.zeros(4), r, False, False, term, info)
    path = w.save()
    assert os.path.exists(path)
    with np.load(path) as f:
        assert f["vector"].shape == (4, OBS_DIM)
        assert f["is_first"].tolist() == [True, False, False, False]
        assert f["is_last"].tolist() == [False, False, False, True]
        # row t's action = throttle measured at t+1
        np.testing.assert_allclose(f["action"][:, 3],
                                   [0.2, 0.4, 0.6, 0.6], atol=1e-6)
    steps = list(load_episode(path))
    assert len(steps) == 4 and "log/time" not in steps[0]
    assert set(steps[0]) >= {"vector", "lidar", "action", "reward"}


def test_from_gym_wrapper():
    pytest.importorskip("gymnasium")
    pytest.importorskip("elements")
    from embodied.envs.from_gym import FromGym
    env = FromGym(RealDroneEnv(_fake_fc(), FakeReader(distance_m=1.0),
                               step_hz=1000), obs_key="vector")
    assert {"vector", "battery", "lidar", "status"} <= set(env.obs_space)
    obs = env.step({"action": np.zeros(4, np.float32), "reset": True})
    assert obs["is_first"]
    obs = env.step({"action": np.zeros(4, np.float32), "reset": False})
    assert obs["vector"].shape == (OBS_DIM,) and not obs["is_first"]


def test_starts_without_position_and_anchors_target_later():
    # Indoors before visual odometry: attitude only, no position.
    fc = FakeReader(R=np.eye(3), gyro=np.zeros(3), armed=False)
    env = RealDroneEnv(fc, extras=("status",), step_hz=1000, wait_s=0.5)
    obs, info = env.reset()
    assert obs["status"][1] == 1.0 and obs["status"][2] == 0.0   # att, no pos
    assert np.all(np.isfinite(obs["vector"]))
    fc.set(pos=np.array([3.0, 4.0, 0.2]), vel=np.zeros(3))
    obs, *_ , info = env.step(np.zeros(4))
    np.testing.assert_allclose(info["target_enu"], [3.0, 4.0, 1.2])
    np.testing.assert_allclose(obs["vector"][0:3], [0, 0, -1.0], atol=1e-6)
    assert obs["status"][2] == 1.0


def test_zero_battery_voltage_means_unknown():
    pytest.importorskip("pymavlink")
    from types import SimpleNamespace
    from aerial.hardware.mavlink_source import MavlinkReader
    r = MavlinkReader("unused")
    r._on_SYS_STATUS(SimpleNamespace(voltage_battery=0, current_battery=-1,
                                     battery_remaining=-1))
    assert np.isnan(r.latest()["battery_v"][0])


def test_find_usb_device_prefers_ardupilot_by_id(monkeypatch):
    pytest.importorskip("pymavlink")
    from aerial.hardware import mavlink_source as ms
    fake = {
        "/dev/serial/by-id/usb-ArduPilot_*-if00":
            ["/dev/serial/by-id/usb-ArduPilot_Pixhawk1_32004-if00"],
        "/dev/ttyACM*": ["/dev/ttyACM0"],
    }
    monkeypatch.setattr(ms.glob, "glob", lambda p: fake.get(p, []))
    assert ms.find_usb_device().endswith("usb-ArduPilot_Pixhawk1_32004-if00")
    monkeypatch.setattr(ms.glob, "glob", lambda p: [])
    with pytest.raises(RuntimeError, match="no flight controller on USB"):
        ms.find_usb_device()
