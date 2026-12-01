"""Pi 5 hardware PWM through sysfs (/sys/class/pwm), for the motor EN pins.

Same interface as gpiozero's PWMOutputDevice as far as drive.py uses it: `.value` (0..1)
and `.close()`. The PWM block on the Pi 5's RP1 chip makes the pulses, so the timing does not
depend on how busy the CPU is.
"""

import glob
import os
import shutil
import subprocess
import time

from . import config

SYSFS = "/sys/class/pwm"


class HardwarePWMError(RuntimeError):
    pass


def _write(path, value, wait_s=2.0):
    """Write to a sysfs file. Right after export, udev may still be fixing the file's group
    permissions, so retry a moment on PermissionError / missing file."""
    deadline = time.monotonic() + wait_s
    while True:
        try:
            with open(path, "w") as f:
                f.write(str(value))
            return
        except (PermissionError, FileNotFoundError) as e:
            if time.monotonic() > deadline:
                raise HardwarePWMError(f"cannot write {path}: {e}") from e
            time.sleep(0.05)


def pin_in_pwm_mode(gpio):
    """True/False from `pinctrl get N` (Pi 5), None when pinctrl isn't available."""
    exe = shutil.which("pinctrl")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "get", str(gpio)], capture_output=True, text=True, timeout=2).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return "PWM" in out.upper()


def find_chip():
    """Path of the pwmchip that drives GPIO12/13 (the RP1's PWM0, not the fan's PWM1)."""
    if config.HW_PWM_CHIP is not None:
        path = f"{SYSFS}/pwmchip{config.HW_PWM_CHIP}"
        if not os.path.isdir(path):
            raise HardwarePWMError(f"{path} does not exist")
        return path
    chips = []
    for path in sorted(glob.glob(f"{SYSFS}/pwmchip*")):
        if glob.glob(f"{path}/device/consumer:*cooling_fan*"):
            continue                               # the Pi 5 fan header's PWM
        try:
            npwm = int(open(f"{path}/npwm").read().strip())
        except (OSError, ValueError):
            continue
        dev = os.path.realpath(f"{path}/device")
        chips.append((path, npwm, dev))
    pwm0 = [c for c in chips if "98000" in c[2]]   # RP1 PWM0 lives at ...1f00098000
    if len(pwm0) == 1:
        return pwm0[0][0]
    usable = [c for c in chips if c[1] >= 2]
    if len(usable) == 1:
        return usable[0][0]
    if not usable:
        raise HardwarePWMError("no PWM chip found (is the dtoverlay line in /boot/firmware/config.txt?)")
    raise HardwarePWMError("several PWM chips found: " + ", ".join(os.path.basename(c[0]) for c in usable)
                           + "; set HW_PWM_CHIP in rover/local_config.py")


class HardwarePWM:
    def __init__(self, gpio, frequency):
        if gpio not in config.HW_PWM_CHANNELS:
            raise HardwarePWMError(f"GPIO{gpio} has no hardware PWM channel")
        if pin_in_pwm_mode(gpio) is False:
            raise HardwarePWMError(f"GPIO{gpio} is not in PWM mode (add the dtoverlay line and reboot)")
        self.gpio = gpio
        chip = find_chip()
        ch = config.HW_PWM_CHANNELS[gpio]
        self.dir = f"{chip}/pwm{ch}"
        if not os.path.isdir(self.dir):
            _write(f"{chip}/export", ch)
        self.period = int(round(1e9 / frequency))   # ns
        _write(f"{self.dir}/enable", 0)
        _write(f"{self.dir}/duty_cycle", 0)         # duty must never exceed the period
        _write(f"{self.dir}/period", self.period)
        _write(f"{self.dir}/duty_cycle", 0)
        _write(f"{self.dir}/enable", 1)
        self._value = 0.0
        self.label = f"{os.path.basename(chip)}/pwm{ch}"

    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, v):
        v = max(0.0, min(1.0, float(v)))
        _write(f"{self.dir}/duty_cycle", int(round(self.period * v)))   # 1.0 = steady high
        self._value = v

    def close(self):
        try:
            self.value = 0
            _write(f"{self.dir}/enable", 0, wait_s=0.2)
        except HardwarePWMError:
            pass
