"""Read a Garmin LIDAR-Lite v3 / v3HP over I2C.

Default wiring on this Orange Pi 5: I2C bus 5 (overlay i2c5-m3),
address 0x62. Same sensor and bus as autobot/device_scripts/lidar_test.py.

The user needs read/write access to /dev/i2c-5:
    sudo usermod -aG i2c $USER    # then log out and back in
"""
import time

import numpy as np

from aerial.hardware.sources import Reader

DEFAULT_BUS = 5
DEFAULT_ADDRESS = 0x62

_REG_ACQ_COMMAND = 0x00
_REG_STATUS = 0x01
_REG_SIGNAL_STRENGTH = 0x0E
_REG_DIST_HIGH = 0x0F
_REG_DIST_LOW = 0x10
_CMD_MEASURE_BIAS = 0x04       # measure with receiver bias correction
_STATUS_BUSY = 0x01

MIN_RANGE_M = 0.05
MAX_RANGE_M = 40.0             # datasheet max range


class LidarReader(Reader):
    """Fields in latest(): distance_m (NaN when invalid), signal (0..255).

    distance_m is NaN when the sensor gives no echo, 0, or out-of-range
    readings, so a bad reading never looks like a real distance.
    """

    name = "lidar"

    def __init__(self, bus=DEFAULT_BUS, address=DEFAULT_ADDRESS, rate_hz=50.0):
        super().__init__()
        self.bus_num = int(bus)
        self.address = int(address)
        self.period = 1.0 / float(rate_hz)
        self._bus = None
        self._next = 0.0

    def _open(self):
        from smbus2 import SMBus
        self._bus = SMBus(self.bus_num)

    def _close(self):
        if self._bus is not None:
            try:
                self._bus.close()
            except Exception:  # noqa: BLE001
                pass
            self._bus = None

    def _poll(self):
        now = time.monotonic()
        if now < self._next:
            time.sleep(self._next - now)
        self._next = max(self._next + self.period, time.monotonic())

        b = self._bus
        b.write_byte_data(self.address, _REG_ACQ_COMMAND, _CMD_MEASURE_BIAS)
        deadline = time.monotonic() + 0.05
        while b.read_byte_data(self.address, _REG_STATUS) & _STATUS_BUSY:
            if time.monotonic() > deadline:
                self._update(distance_m=np.nan, signal=0)
                return
            time.sleep(0.001)
        cm = ((b.read_byte_data(self.address, _REG_DIST_HIGH) << 8)
              | b.read_byte_data(self.address, _REG_DIST_LOW))
        signal = b.read_byte_data(self.address, _REG_SIGNAL_STRENGTH)
        dist = cm / 100.0
        if not (MIN_RANGE_M <= dist <= MAX_RANGE_M):
            dist = np.nan
        self._update(distance_m=dist, signal=int(signal))
