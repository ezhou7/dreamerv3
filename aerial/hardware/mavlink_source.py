"""Read flight-controller state from ArduPilot over MAVLink.

Read-only: this reader asks the flight controller to stream messages
and sends a companion heartbeat. It never sends commands that move the
drone.

Connection (default device "auto"):
  Pixhawk USB port <-> Orange Pi USB. Shows up as /dev/ttyACM0, with a
  stable name under /dev/serial/by-id/ (usb-ArduPilot_<board>_<id>-if00).
  "auto" finds it there on every (re)connect, so it survives Pixhawk
  reboots and renumbering. Baud does not matter on USB. Works in both
  directions with no extra parameters.

Alternative, UART (--device /dev/ttyS0):
  Pixhawk TELEM2 <-> Orange Pi UART0 (/dev/ttyS0, overlay uart0-m2),
  SERIAL2_PROTOCOL = 2 (MAVLink2), SERIAL2_BAUD = 115 (115200),
  BRD_SER2_RTSCTS = 0. The cable has only TX/RX/GND; with flow control
  on, the Pixhawk sends only bursts of noise-triggered data.
  SR2_EXTRA1 / SR2_POSITION / SR2_EXT_STAT / SR2_EXTRA2 > 0 make it stream
  even if our SET_MESSAGE_INTERVAL requests do not reach it.
Any pymavlink connection string also works, e.g. udpin:0.0.0.0:14550
for SITL or MAVProxy.

Everything stored here is already converted to spec frames
(ENU world, FLU body; see frames.py).
"""
import glob
import os
import time

import numpy as np

os.environ.setdefault("MAVLINK20", "1")
from pymavlink import mavutil  # noqa: E402

from aerial.hardware import frames  # noqa: E402
from aerial.hardware.sources import Reader  # noqa: E402

DEFAULT_DEVICE = "auto"
# USB names of ArduPilot boards (ChibiOS builds, then older NuttX builds).
USB_PATTERNS = ("/dev/serial/by-id/usb-ArduPilot_*-if00",
                "/dev/serial/by-id/*PX4*-if00",
                "/dev/ttyACM*")


def find_usb_device():
    """Path of the flight controller's USB serial port, or raise."""
    for pattern in USB_PATTERNS:
        found = sorted(glob.glob(pattern))
        if found:
            return found[0]
    raise RuntimeError("no flight controller on USB (looked for "
                       + ", ".join(USB_PATTERNS) + ")")
DEFAULT_BAUD = 115200
COMPANION_COMPONENT = mavutil.mavlink.MAV_COMP_ID_ONBOARD_COMPUTER  # 191

# Message -> stream rate (Hz) we ask the flight controller for.
STREAM_RATES_HZ = {
    "ATTITUDE_QUATERNION": 50,
    "ATTITUDE": 50,
    "LOCAL_POSITION_NED": 50,
    "VFR_HUD": 10,
    "SYS_STATUS": 5,
    "BATTERY_STATUS": 2,
    "DISTANCE_SENSOR": 20,
    "EKF_STATUS_REPORT": 2,
}
REQUEST_EVERY_S = 10.0     # re-ask, in case the flight controller rebooted

# Older firmware (ArduCopter 3.6.x, found on this Pixhawk 2.4.8) answers
# SET_MESSAGE_INTERVAL with MAV_RESULT_UNSUPPORTED. It does honour the
# legacy REQUEST_DATA_STREAM, which sets the rate of a whole message group
# (same groups as the SRx_* parameters). We send both; newer firmware
# simply applies both.
_S = mavutil.mavlink
LEGACY_STREAM_RATES_HZ = {
    _S.MAV_DATA_STREAM_EXTRA1: 50,           # ATTITUDE (SRx_EXTRA1)
    _S.MAV_DATA_STREAM_POSITION: 50,         # LOCAL_POSITION_NED
    _S.MAV_DATA_STREAM_EXTENDED_STATUS: 5,   # SYS_STATUS
    _S.MAV_DATA_STREAM_EXTRA2: 10,           # VFR_HUD
    _S.MAV_DATA_STREAM_EXTRA3: 2,            # BATTERY_STATUS, EKF, DISTANCE
}

# EKF_STATUS_REPORT flags (MAVLink ESTIMATOR_STATUS_FLAGS).
EKF_ATTITUDE = 1
EKF_VELOCITY_HORIZ = 2
EKF_POS_HORIZ_REL = 8
EKF_POS_VERT_ABS = 32
MAV_SENSOR_ROTATION_PITCH_270 = 25   # rangefinder looking down


class MavlinkReader(Reader):
    """Background MAVLink reader. Fields in latest():

    pos (3,) m ENU, vel (3,) m/s ENU     <- LOCAL_POSITION_NED
    R (3,3) body FLU -> world ENU         <- ATTITUDE_QUATERNION / ATTITUDE
    gyro (3,) rad/s body FLU              <- same messages
    armed (bool), mode (str)              <- HEARTBEAT
    battery_v, battery_a, battery_frac    <- SYS_STATUS (NaN when unknown)
    battery_mah                           <- BATTERY_STATUS, used mAh
    throttle (0..1)                       <- VFR_HUD
    fc_range_m                            <- DISTANCE_SENSOR, down-facing
    ekf_flags (int), ekf_pos_ok (bool)    <- EKF_STATUS_REPORT
    """

    name = "mavlink"

    def __init__(self, device=DEFAULT_DEVICE, baud=DEFAULT_BAUD,
                 source_system=1, stream_rates=None):
        super().__init__()
        self.device = device
        self.baud = int(baud)
        self.source_system = int(source_system)
        self.stream_rates = dict(stream_rates or STREAM_RATES_HZ)
        self._conn = None
        self.port = None             # resolved device path, once opened
        self._target = None          # (sysid, compid) of the autopilot
        self._last_request = -1e9
        self._last_hb_sent = -1e9
        self._have_quat = False
        self.msg_counts = {}

    # --- Reader hooks -----------------------------------------------------
    def _open(self):
        device = find_usb_device() if self.device == "auto" else self.device
        self.port = device
        self._conn = mavutil.mavlink_connection(
            device, baud=self.baud,
            source_system=self.source_system,
            source_component=COMPANION_COMPONENT,
            autoreconnect=True)
        self._target = None
        self._have_quat = False

    def _close(self):
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:  # noqa: BLE001
                pass
            self._conn = None

    def _poll(self):
        now = time.monotonic()
        if now - self._last_hb_sent > 1.0:
            self._send_heartbeat()
            self._last_hb_sent = now
        if self._target is not None and now - self._last_request > REQUEST_EVERY_S:
            self._request_streams()
            self._last_request = now

        msg = self._conn.recv_match(blocking=True, timeout=0.1)
        if msg is None:
            return
        mtype = msg.get_type()
        if mtype == "BAD_DATA":
            return
        self.msg_counts[mtype] = self.msg_counts.get(mtype, 0) + 1
        handler = getattr(self, "_on_" + mtype, None)
        if handler is not None:
            handler(msg)

    # --- outgoing ---------------------------------------------------------
    def _send_heartbeat(self):
        self._conn.mav.heartbeat_send(
            mavutil.mavlink.MAV_TYPE_ONBOARD_CONTROLLER,
            mavutil.mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0)

    def _request_streams(self):
        sysid, compid = self._target
        for name, hz in self.stream_rates.items():
            msg_id = getattr(mavutil.mavlink, "MAVLINK_MSG_ID_" + name)
            interval_us = int(1e6 / hz) if hz > 0 else -1
            self._conn.mav.command_long_send(
                sysid, compid,
                mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
                msg_id, interval_us, 0, 0, 0, 0, 0)
        for stream_id, hz in LEGACY_STREAM_RATES_HZ.items():
            self._conn.mav.request_data_stream_send(
                sysid, compid, stream_id, hz, 1)

    # --- incoming ---------------------------------------------------------
    def _on_HEARTBEAT(self, m):
        # Only the autopilot's heartbeat; ignore GCS / other companions.
        if m.autopilot == mavutil.mavlink.MAV_AUTOPILOT_INVALID:
            return
        if self._target is None:
            self._target = (m.get_srcSystem(), m.get_srcComponent())
            self._last_request = -1e9          # ask for streams now
        armed = bool(m.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
        self._update(armed=armed, mode=mavutil.mode_string_v10(m),
                     heartbeat=True)

    def _on_ATTITUDE_QUATERNION(self, m):
        self._have_quat = True
        R = frames.R_frd_ned_to_flu_enu(
            frames.quat_wxyz_to_R((m.q1, m.q2, m.q3, m.q4)))
        gyro = frames.frd_to_flu((m.rollspeed, m.pitchspeed, m.yawspeed))
        self._update(R=R, gyro=gyro)

    def _on_ATTITUDE(self, m):
        if self._have_quat:      # quaternion has no gimbal lock; prefer it
            return
        R = frames.R_frd_ned_to_flu_enu(
            frames.euler_to_R(m.roll, m.pitch, m.yaw))
        gyro = frames.frd_to_flu((m.rollspeed, m.pitchspeed, m.yawspeed))
        self._update(R=R, gyro=gyro)

    def _on_LOCAL_POSITION_NED(self, m):
        self._update(pos=frames.ned_to_enu((m.x, m.y, m.z)),
                     vel=frames.ned_to_enu((m.vx, m.vy, m.vz)))

    def _on_SYS_STATUS(self, m):
        # 0 mV = battery monitor off (BATT_MONITOR=0); 65535 = unknown.
        volts = (m.voltage_battery / 1000.0
                 if 0 < m.voltage_battery < 65535 else np.nan)
        amps = m.current_battery / 100.0 if m.current_battery >= 0 else np.nan
        frac = m.battery_remaining / 100.0 if m.battery_remaining >= 0 else np.nan
        self._update(battery_v=volts, battery_a=amps, battery_frac=frac)

    def _on_BATTERY_STATUS(self, m):
        if m.id == 0 and m.current_consumed >= 0:
            self._update(battery_mah=float(m.current_consumed))

    def _on_VFR_HUD(self, m):
        self._update(throttle=m.throttle / 100.0)

    def _on_DISTANCE_SENSOR(self, m):
        if m.orientation != MAV_SENSOR_ROTATION_PITCH_270:
            return
        ok = m.min_distance <= m.current_distance <= m.max_distance
        self._update(fc_range_m=m.current_distance / 100.0 if ok else np.nan)

    def _on_EKF_STATUS_REPORT(self, m):
        need = EKF_ATTITUDE | EKF_VELOCITY_HORIZ | EKF_POS_HORIZ_REL | EKF_POS_VERT_ABS
        self._update(ekf_flags=int(m.flags),
                     ekf_pos_ok=(m.flags & need) == need)
