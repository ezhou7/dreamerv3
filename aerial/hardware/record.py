"""Stream live drone data and save it as Dreamer episodes.

Examples (on the Orange Pi, from the repo root):

  # Just look: one status line, 5 times a second, nothing saved.
  venv/bin/python -m aerial.hardware.record --watch

  # Record pilot-flown episodes with LIDAR + camera to data/real/.
  venv/bin/python -m aerial.hardware.record --out data/real \
      --camera auto --extras battery lidar status image

  # No hardware: SITL / MAVProxy forwarding to UDP 14550.
  venv/bin/python -m aerial.hardware.record --device udpin:0.0.0.0:14550 \
      --no-lidar --watch

Episode file format (one .npz per episode, T = steps incl. the first):
  every observation key (vector, battery, lidar, status, image)  (T, ...)
  action (T, 4)  the action taken after row t's observation. The
                 recorder does not fly, so this is the pilot's action
                 rebuilt from measured body rates and throttle.
  reward (T,)  is_first / is_last / is_terminal (T,)
  log/<name> (T, ...)  extra per-step info: time, ages, armed, ...
Row 0 is the reset() row (is_first=1, reward 0, action 0), the same
layout embodied/FromGym gives Dreamer's replay buffer, so the arrays
can be fed to replay.add() step by step (see load_episode()).
Ctrl-C saves the episode in progress.
"""
import argparse
import datetime
import os
import sys
import time

import numpy as np

from aerial.hardware.real_env import ALL_EXTRAS, DEFAULT_EXTRAS, make_env

LOG_KEYS = ("time", "age/att", "age/pos", "age/battery", "age/heartbeat",
            "age/lidar", "age/image", "pos_enu", "vel_enu", "target_enu",
            "target_dist_m", "armed", "throttle", "fc_range_m", "lidar_m",
            "lidar_signal", "measured_action", "overruns")


class EpisodeWriter:
    def __init__(self, out_dir, measured=True):
        self.out_dir = out_dir
        self.measured = measured
        os.makedirs(out_dir, exist_ok=True)
        self.rows = []

    def add(self, obs, action, reward, first, last, terminal, info):
        row = {k: np.asarray(v) for k, v in obs.items()}
        row.update(action=np.asarray(action, np.float32),
                   reward=np.float32(reward), is_first=bool(first),
                   is_last=bool(last), is_terminal=bool(terminal))
        for k in LOG_KEYS:
            if k in info:
                row["log/" + k] = np.asarray(info[k])
        self.rows.append(row)

    def save(self):
        if len(self.rows) < 2:
            self.rows = []
            return None
        self.rows[-1]["is_last"] = True
        keys = [k for k in self.rows[0] if all(k in r for r in self.rows)]
        data = {k: np.stack([r[k] for r in self.rows]) for k in keys}
        if self.measured and "log/measured_action" in data:
            # Dreamer pairs row t with the action taken AFTER seeing obs t.
            # The action measured at t+1 is the one applied in between.
            m = data["log/measured_action"].astype(np.float32)
            data["action"] = np.concatenate([m[1:], m[-1:]])
        stamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
        path = os.path.join(self.out_dir, f"{stamp}-{len(self.rows)}.npz")
        np.savez_compressed(path, **data)
        self.rows = []
        return path


def load_episode(path):
    """Yield one Dreamer step dict per row (for replay.add)."""
    with np.load(path) as f:
        data = {k: f[k] for k in f.files}
    n = len(data["reward"])
    for i in range(n):
        yield {k: v[i] for k, v in data.items() if not k.startswith("log/")}


def status_line(obs, info):
    v = obs["vector"]
    parts = [
        f"{'ARMED' if info['armed'] else 'disarm'} {info['mode'] or '-':9s}",
        "pos-tgt [{:+.2f} {:+.2f} {:+.2f}] m".format(*v[0:3]),
        "vel [{:+.2f} {:+.2f} {:+.2f}]".format(*v[3:6]),
        f"up {v[14]:+.2f}",
        f"dist {info['target_dist_m']:.2f} m",
    ]
    if "lidar" in obs:
        lid = obs["lidar"]
        parts.append(f"lidar {lid[0]:.2f} m" if lid[1] else "lidar --")
    if "battery" in obs:
        b = obs["battery"]
        parts.append(f"bat {b[0]:.2f} V {b[1]:.1f} A {b[2] * 100:.0f}%")
    parts.append(f"age att {info['age/att'] * 1e3:.0f} ms"
                 f" pos {info['age/pos'] * 1e3:.0f} ms")
    return " | ".join(parts)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--device", default="auto",
                   help="MAVLink connection: 'auto' (Pixhawk USB), a serial "
                        "device such as /dev/ttyS0, or udpin:/tcp: URL")
    p.add_argument("--baud", type=int, default=115200)
    p.add_argument("--lidar-bus", type=int, default=5)
    p.add_argument("--lidar-address", type=lambda s: int(s, 0), default=0x62)
    p.add_argument("--no-lidar", action="store_true")
    p.add_argument("--camera", default=None,
                   help="'auto' (the Arducam USB camera) or a device path")
    p.add_argument("--extras", nargs="*", default=list(DEFAULT_EXTRAS),
                   choices=ALL_EXTRAS)
    p.add_argument("--image-size", type=int, default=64)
    p.add_argument("--target", type=float, nargs=3, default=[0.0, 0.0, 1.0],
                   help="hover target, metres ENU, relative to --target-mode")
    p.add_argument("--target-mode", choices=("spawn", "origin"),
                   default="spawn")
    p.add_argument("--max-steps", type=int, default=None,
                   help="steps per episode (50 per second)")
    p.add_argument("--seconds", type=float, default=None,
                   help="stop after this long")
    p.add_argument("--out", default=None,
                   help="save episodes here (omit to not save)")
    p.add_argument("--watch", action="store_true",
                   help="print a status line 5 times a second")
    p.add_argument("--keep-going", action="store_true",
                   help="do not end episodes on disarm")
    args = p.parse_args(argv)
    if not args.out and not args.watch:
        p.error("give --out to record, --watch to look, or both")

    env = make_env(
        device=args.device, baud=args.baud,
        lidar_bus=None if args.no_lidar else args.lidar_bus,
        lidar_address=args.lidar_address, camera=args.camera,
        extras=args.extras, image_size=(args.image_size, args.image_size),
        target=args.target, target_mode=args.target_mode,
        max_steps=args.max_steps, action_source="measured",
        end_on_disarm=not args.keep_going)
    writer = EpisodeWriter(args.out) if args.out else None
    t_end = time.monotonic() + args.seconds if args.seconds else np.inf
    zero = np.zeros(env.action_space.shape, np.float32)

    try:
        while time.monotonic() < t_end:
            obs, info = env.reset()
            if writer:
                writer.add(obs, zero, 0.0, True, False, False, info)
            last_print = 0.0
            while time.monotonic() < t_end:
                obs, reward, term, trunc, info = env.step(zero)
                if writer:
                    writer.add(obs, zero, reward,
                               False, term or trunc, term, info)
                if args.watch and info["time"] - last_print > 0.2:
                    last_print = info["time"]
                    sys.stdout.write("\r\033[K" + status_line(obs, info))
                    sys.stdout.flush()
                if term or trunc:
                    print(f"\nepisode end: {info['end_reason']}")
                    break
            if writer and (path := writer.save()):
                print(f"\nsaved {path}")
    except KeyboardInterrupt:
        pass
    finally:
        if writer and (path := writer.save()):
            print(f"\nsaved {path}")
        env.close()
        print(f"\noverruns (late steps): {env.overruns}")


if __name__ == "__main__":
    main()
