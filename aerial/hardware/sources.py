"""Shared base for sensor readers.

Each reader runs one daemon thread that talks to one device and keeps
only the newest reading. The env (real_env.py) never blocks on a
device: it copies the newest reading and checks its age.

Times are time.monotonic() seconds on the Orange Pi.
"""
import threading
import time


class Reader:
    """Background thread that keeps the newest reading of one device."""

    name = "reader"

    def __init__(self):
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._state = {}
        self.error = None          # last error text, for status displays
        self.connected = False

    # --- lifecycle --------------------------------------------------------
    def start(self):
        if self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._run_forever, name=self.name, daemon=True)
            self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._close()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    def _run_forever(self):
        # Reconnect on any device error; a loose cable must not kill the
        # whole pipeline. The env sees the data go stale instead.
        while not self._stop.is_set():
            try:
                self._open()
                self.connected = True
                self.error = None
                while not self._stop.is_set():
                    self._poll()
            except Exception as e:  # noqa: BLE001 - keep thread alive
                self.error = f"{type(e).__name__}: {e}"
            finally:
                self.connected = False
                self._close()
            self._stop.wait(1.0)

    # --- subclass hooks ---------------------------------------------------
    def _open(self):
        raise NotImplementedError

    def _poll(self):
        """Read once (may block briefly) and call self._update(...)."""
        raise NotImplementedError

    def _close(self):
        pass

    # --- state ------------------------------------------------------------
    def _update(self, **fields):
        now = time.monotonic()
        with self._lock:
            for k, v in fields.items():
                self._state[k] = (v, now)

    def latest(self):
        """Dict field -> (value, monotonic time of last update)."""
        with self._lock:
            return dict(self._state)
