# aerial/hardware — live sensor data for Dreamer

Reads the real drone's sensors on the Orange Pi and gives the data to
Dreamer in the same format as the simulator. **Read-only:** nothing here
sends flight commands.

## What it reads

| Sensor | Connection on this Orange Pi 5 | Data |
|---|---|---|
| Pixhawk (ArduPilot) | MAVLink2 over the Pixhawk's USB port (`/dev/serial/by-id/usb-ArduPilot_…`, found automatically). UART0 `/dev/ttyS0` ↔ TELEM2 also works with `--device /dev/ttyS0` | position, velocity, attitude, gyro, armed, mode, battery, throttle, EKF health |
| Garmin LIDAR-Lite v3HP | I2C bus 5, address `0x62` | distance to the target (m) |
| Arducam USB camera | `/dev/v4l/by-id/usb-Arducam_…-video-index0` | RGB frames |

Each sensor has its own background thread (`*_source.py`). A thread
keeps only the newest reading and reconnects by itself if the device
drops out. The env checks how old each reading is.

## Setup (once)

```bash
./aerial/deploy/install_orangepi.sh --hardware   # libraries + user groups
# log out and back in so the dialout / i2c / video groups apply
```

The default connection is the Pixhawk's USB port: plug a USB cable
from the Pixhawk to the Orange Pi; no ArduPilot parameters are needed.
Secure the micro-USB plug against vibration before flying.

Only if you use the TELEM2 UART instead, set these ArduPilot parameters
(reboot the Pixhawk after changing):

| Parameter | Value | Why |
|---|---|---|
| `SERIAL2_PROTOCOL` | `2` | MAVLink2 |
| `SERIAL2_BAUD` | `115` | 115200 baud (the default here; use `--baud` for others) |
| `BRD_SER2_RTSCTS` | `0` | No flow control: the cable has only TX, RX, GND. With it on, data comes only in noisy bursts. |
| `SR2_EXTRA1`, `SR2_POSITION` | `10` or more | Stream attitude / position even if our stream requests are lost |
| `SR2_EXT_STAT`, `SR2_EXTRA2` | `5`, `10` | Battery status, throttle |

Wiring: Pi TX (GPIO4_A3) → Pixhawk RX, Pi RX (GPIO4_A4) ← Pixhawk TX,
GND–GND; both sides are 3.3 V.

Indoors without GPS or visual odometry ArduPilot has no position. The
env still runs on attitude alone: position reads 0, `status[2]` is 0,
and the target is set when the first position arrives.

## Use

```bash
# Look at the live data (nothing saved):
venv/bin/python -m aerial.hardware.record --watch

# Record episodes (one .npz per flight) with LIDAR and camera:
venv/bin/python -m aerial.hardware.record --out data/real --watch \
    --camera auto --extras battery lidar status image

# TELEM2 UART instead of USB:
venv/bin/python -m aerial.hardware.record --device /dev/ttyS0 --watch

# SITL or MAVProxy instead of the serial port:
venv/bin/python -m aerial.hardware.record --device udpin:0.0.0.0:14550 \
    --no-lidar --watch
```

An episode starts at `reset()` and ends when the drone disarms, flips
over, or the MAVLink data stops for 1 s. Ctrl-C saves the episode in
progress.

In Python:

```python
from aerial.hardware.real_env import make_env
env = make_env(camera="auto", extras=("battery", "lidar", "status", "image"))
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(action)   # 50 Hz
```

`step()` waits for the next 50 Hz tick, then returns the newest data.
For Dreamer, wrap it like the sim env: `FromGym(env)`, or use the
registered Gymnasium id `Aerial-real-v0`.

## Observation keys

| Key | Shape | Content |
|---|---|---|
| `vector` | 22 | Same as the sim (`aerial/spec/interface.py`): position − target, velocity, rotation matrix, gyro, last action |
| `battery` | 4 | voltage V, current A, remaining 0..1, used Ah (0 when unknown) |
| `lidar` | 2 | distance m (0 when invalid), valid 0/1 |
| `status` | 4 | armed, attitude fresh, position fresh, EKF position OK (0/1) |
| `image` | H×W×3 uint8 | camera, resized (default 64×64) |

- No NaN ever reaches Dreamer. A missing value becomes 0, and a 0/1 flag
  says whether it is valid.
- All frames match the sim: world = ENU (z up), body = FLU, `R` = body→world.
  ArduPilot's NED/FRD values are converted in `frames.py`.
- Target: by default 1 m above the position at `reset()`, as in the sim
  (`target_mode="spawn"`). `target_mode="origin"` uses the EKF origin.
- The F450 hover policy only uses `vector`. Dreamer chooses keys with
  `enc.simple.mlp_keys` / `cnn_keys`, so extra keys do not change it.
  A model trained with extras needs the same keys when it runs.
- `info` has more: data ages, mode, LIDAR signal, Pixhawk rangefinder,
  reward terms, and `end_reason`.

## Actions and rewards in recordings

The recorder does not fly the drone, so a pilot (or ArduPilot) flies it.
The saved `action` is the pilot's action rebuilt from what was measured:
body rates ÷ 6 rad/s and throttle × 2 − 1. This is close to the action
format, but it is a measured rate, not a commanded one. The reward is the
sim reward (`aerial/spec/reward.py`) computed from the measured state.

Episode file (`.npz`): each observation key, `action`, `reward`,
`is_first`, `is_last`, `is_terminal`, all with T rows, plus `log/*`
arrays. Row t's `action` is the one taken after row t's observation,
which is how Dreamer's replay buffer stores steps.
`record.load_episode(path)` yields step dicts for `replay.add()`.

## Tests

```bash
venv/bin/python -m pytest aerial/tests/test_hardware_io.py -q
```

No hardware needed. The MAVLink test sends real MAVLink2 packets over
local UDP.

## Firmware

Tested with ArduCopter 4.7.3 (Pixhawk1 build) and 3.6.12. ArduCopter
3.6 does not support `SET_MESSAGE_INTERVAL`, so the reader also sends the
older `REQUEST_DATA_STREAM`; newer firmware applies both.
