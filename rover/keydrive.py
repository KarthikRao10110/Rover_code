"""Keyboard / gamepad driving inside the main rover app (same keys as rover/teleop.py).

    W/S or Up/Down   forward / back        A/D or Left/Right   turn
    Shift (hold)     boost                 [ / ]  or 1..9, 0   speed limit
    Space            EMERGENCY STOP (latched, also stops voice moves)   R  release e-stop

Devices are read straight from /dev/input (evdev), so this works whether or not the face
window has focus, and keyboards / gamepads can be plugged in or out while running. The
keyboard is NOT grabbed: the face still gets its own keys (Space, Esc, F, B). Holding a
drive key overrides any voice/LLM move in progress; the ultrasonic sensors still stop the
rover before it hits something.
"""

import select
import threading
import time

from . import config
from .teleop import Controllers, State, mix


class KeyDrive:
    def __init__(self, rover, sensors=None, log=print):
        self.rover = rover
        self.sensors = sensors
        self.log = log
        self.state = State()
        self.alive = True
        self._thread = None

    def start(self):
        self._thread = threading.Thread(target=self._run, name="keydrive", daemon=True)
        self._thread.start()
        return self

    def close(self):
        self.alive = False
        if self._thread:
            self._thread.join(1)

    def _guard(self, throttle, turn):
        """(direction, {sensor: stop cm}) for the way the rover is being driven."""
        if throttle > 0:
            return "forward", config.STOP_CM_FORWARD
        if throttle < 0:
            return "backward", config.STOP_CM_BACKWARD
        way = "right" if turn > 0 else "left"
        return way, config.STOP_CM_TURN.get(way, {})

    def _run(self):
        ctls = Controllers(grab=False, log=lambda m: self.log(f"[keys] {m}"))
        st = self.state
        period = 1.0 / config.CONTROL_HZ
        last = time.monotonic()
        driving = False
        was_estop = False
        blocked_at = {}                      # direction -> last time a sensor said "too close" that way
        try:
            while self.alive:
                if time.monotonic() - ctls.last_scan > 2.0:
                    ctls.scan()
                fds = list(ctls.by_fd)
                ready = select.select(fds, [], [], period)[0] if fds else (time.sleep(period) or [])
                for fd in ready:
                    ctl = ctls.by_fd.get(fd)
                    try:
                        for ev in ctl.dev.read():
                            ctl.handle(ev, st)
                    except OSError:
                        ctls.drop(fd)
                        if driving:
                            self.rover.stop()
                            driving = False
                st.quit = False              # Esc / Start belong to the face, not to driving

                if st.estop != was_estop:
                    was_estop = st.estop
                    self.log("[keys] E-STOP (press R to release)" if st.estop else "[keys] e-stop released")
                if st.estop:
                    if driving or self.rover.busy():
                        self.rover.stop()
                    driving = False
                    continue

                cmd = None
                for ctl in ctls.by_fd.values():
                    cmd = ctl.command()
                    if cmd:
                        break
                now = time.monotonic()
                dt, last = now - last, now
                if cmd:
                    throttle, turn, boost = cmd
                    way, guard = self._guard(throttle, turn)
                    if self.sensors and self.sensors.blocked(guard):
                        blocked_at[way] = now    # stop at once, never wait to confirm a real obstacle
                        if driving:
                            self.rover.stop()
                        driving = False
                        continue
                    if not driving and now - blocked_at.get(way, -1e9) < config.OBSTACLE_RESUME_S:
                        continue                 # too close a moment ago: wait for a steady clear reading
                                                 # instead of restarting on every gap between false readings
                    left, right = mix(throttle, turn, config.BOOST_SPEED if boost else st.speed)
                    self.rover.manual(left, right, dt)
                    driving = True
                elif driving:
                    self.rover.stop()        # key released -> stop right away
                    driving = False
        finally:
            ctls.close()
