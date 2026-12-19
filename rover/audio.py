"""Keep the Bluetooth speaker/mic connected, and switch it between music and call mode.

A Bluetooth speaker can't play in music mode (A2DP: stereo, loud, clear) while its mic is in
use: the mic only works in call mode (HFP: 8-16 kHz, quieter). WirePlumber switches to call mode
by itself ~0.5 s after a recording opens. So the rover closes the mic while it talks and calls
music_mode() before the first word; reopening the mic afterwards switches back to call mode.

Which mic: the system default (Settings / pavucontrol / `wpctl set-default`), unless MIC_SOURCE in
config.py names one. Only when that mic IS the Bluetooth speaker's do we do the call/music mode
dance; with a USB or other mic the speaker is used for sound only and stays in music mode.
"""

import json
import re
import subprocess
import threading
import time

from . import config


def bt_connected(mac=None):
    mac = mac or config.BT_AUDIO_MAC
    if not mac:
        return True
    try:
        out = subprocess.run(["bluetoothctl", "info", mac], capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return False
    return "Connected: yes" in out


def bt_mic_present(mac=None):
    mac = (mac or config.BT_AUDIO_MAC or "").replace(":", "_")
    try:
        out = subprocess.run(["pw-cli", "ls", "Node"], capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return False
    return f"bluez_input.{config.BT_AUDIO_MAC}" in out or f"bluez_input.{mac}" in out


def ensure_bt(log=print, timeout=20):
    """Connect the Bluetooth audio device if needed. Returns True when the mic in use is available
    (always, when the mic is not the speaker's: then the speaker is only needed for sound)."""
    if not config.BT_AUDIO_MAC:
        return True
    need_mic = uses_bt_mic()
    if bt_connected() and (bt_mic_present() or not need_mic):
        return True
    log(f"[audio] Bluetooth audio not connected, connecting {config.BT_AUDIO_MAC}...")
    try:
        subprocess.run(["bluetoothctl", "connect", config.BT_AUDIO_MAC],
                       capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        pass
    end = time.monotonic() + 8
    while time.monotonic() < end:  # the PipeWire nodes appear a moment after connecting
        if bt_connected() and (bt_mic_present() or not need_mic):
            log("[audio] Bluetooth audio connected")
            return True
        time.sleep(0.5)
    log("[audio] could not connect Bluetooth audio (is the speaker on and in range?)")
    return not need_mic


def mic_target():
    """PipeWire source to record from: MIC_SOURCE from config.py, or None = the system default.
    If the system default is not a real mic (a ".monitor" of an output, or an output picked by
    mistake in the desktop sound menu - a USB audio dongle offers both), recording it gives only
    silence and the rover would wrongly blame the Bluetooth speaker and keep reconnecting it.
    Then a real mic is picked instead: an external (USB...) one first, else the speaker's own."""
    forced = getattr(config, "MIC_SOURCE", None)
    if forced:
        return forced
    default = _run("pactl", "get-default-source").strip()
    real = _sources()
    if not getattr(config, "BT_SPEAKER_MIC", True):
        # prefer a separate mic: recording the speaker's own would switch it to call mode
        if default in real and not default.startswith("bluez_input"):
            return None                                   # the default is a separate mic: use it
        external = [n for n in real if not n.startswith("bluez_input")]
        if external:
            return external[0]
        _warn_no_separate_mic()
        # No separate mic plugged in. Recording "the default" anyway left the speaker's mic open
        # while it talked, so the speaker kept flipping to call mode mid-sentence (choppy, broken
        # speech). Fall back to the speaker's own mic the old way: closed while talking.
    if not default or default in real or _configured_default().startswith("bluez_input"):
        return None     # a real mic, or the speaker's own mic (gone while in music mode): as before
    external = [n for n in real if not n.startswith("bluez_input")]
    return (external or list(real) or [None])[0]


_warned = [False]


def _warn_no_separate_mic():
    if not _warned[0]:
        _warned[0] = True
        print("[audio] no separate (USB) mic found: listening through the Bluetooth speaker's mic, "
              "which switches it to call mode between replies. Plug in a USB mic for smoother speech.")


def _run(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return ""


def _configured_default():
    """The mic chosen in the system settings, even if it is unplugged right now."""
    m = re.search(r'default\.configured\.audio\.source.*?"name"\s*:\s*"([^"]+)"',
                  _run("pw-metadata", "0", "default.configured.audio.source"))
    return m.group(1) if m else ""


def _sources():
    """{name: description} of the real inputs (not the ".monitor" copies of outputs)."""
    try:
        return {x.get("name", ""): x.get("description", "") for x in _pactl_json("list", "sources")
                if not x.get("name", "").endswith(".monitor")}
    except Exception:
        return {}


def current_mic():
    """(name, description) of the mic being recorded from right now ("" if there is none)."""
    name = mic_target() or _run("pactl", "get-default-source").strip()
    src = _sources()
    if name in src:
        return name, src[name] or name
    return name, ""


_bt_cache = [0.0, True]


def uses_bt_mic():
    """True when the mic in use is the Bluetooth speaker's own, so it must be in call mode to
    listen. False when the system default is another mic (USB...): the speaker stays in music mode."""
    if not config.BT_AUDIO_MAC:
        return False
    forced = getattr(config, "MIC_SOURCE", None)
    if forced:
        return forced.startswith("bluez_input")
    now = time.monotonic()
    if now - _bt_cache[0] < 2.0:          # asked several times per sentence: cache briefly
        return _bt_cache[1]
    other = [n for n in _sources() if not n.startswith("bluez_input")]
    if not getattr(config, "BT_SPEAKER_MIC", True) and other:
        _bt_cache[:] = [now, False]       # separate mic plugged in: the speaker is for sound only
        return False
    # (BT_SPEAKER_MIC = False with no separate mic plugged in: the speaker's mic is all there is)
    effective = _run("pactl", "get-default-source").strip()
    configured = _configured_default()
    # While the speaker is in music mode its mic doesn't exist, so the effective default may be
    # something else for a moment: the configured choice decides then.
    if other and not configured.startswith("bluez_input") and effective not in _sources():
        result = False      # default is not a real mic: mic_target() records the external one
    else:
        result = configured.startswith("bluez_input") or effective not in other
    _bt_cache[:] = [now, result]
    return result


_mode_lock = threading.Lock()


def _card():
    return "bluez_card." + config.BT_AUDIO_MAC.replace(":", "_")


def _pactl_json(*args):
    out = subprocess.run(["pactl", "-f", "json", *args], capture_output=True, text=True, timeout=5).stdout
    return json.loads(out or "[]")


def _music_ready(card):
    """True when the card is in an A2DP profile and its music-quality sink exists."""
    cards = [c for c in _pactl_json("list", "cards") if c.get("name") == card]
    if not cards or not cards[0].get("active_profile", "").startswith("a2dp-sink"):
        return False, cards[0] if cards else None
    prefix = "bluez_output." + config.BT_AUDIO_MAC.replace(":", "_")
    for sink in _pactl_json("list", "sinks", "short"):
        m = re.search(r"(\d+)Hz", sink.get("sample_specification", ""))
        if sink.get("name", "").startswith(prefix) and m and int(m.group(1)) >= 32000:  # call mode: 8/16 kHz
            return True, cards[0]
    return False, cards[0]


def reconnect_bt(log=print):
    """Disconnect and reconnect the speaker. Its call-mode link sometimes goes bad: switching to
    call mode then hangs and the mic sends only digital silence. A fresh connection fixes it."""
    mac = config.BT_AUDIO_MAC
    log(f"[audio] speaker link stuck, reconnecting {mac}...")
    try:
        subprocess.run(["bluetoothctl", "disconnect", mac], capture_output=True, timeout=10)
        time.sleep(2)
        subprocess.run(["bluetoothctl", "connect", mac], capture_output=True, timeout=20)
    except subprocess.TimeoutExpired:
        pass
    end = time.monotonic() + 8
    while time.monotonic() < end:
        if bt_connected() and bt_mic_present():
            log("[audio] speaker reconnected")
            return True
        time.sleep(0.3)
    log("[audio] speaker did not reconnect (is it on and in range?)")
    return False


def call_mode(timeout=4.0, log=print):
    """Switch the Bluetooth speaker back to call mode (HFP), where its mic works, and wait for
    the mic. WirePlumber is supposed to do this when a recording opens, but after a short phrase
    it sometimes doesn't: the speaker stays in music mode and the mic only delivers silence
    (Lyra then hears nothing at all). Safe to call repeatedly; returns True when the mic is there."""
    if not (config.BT_AUDIO_MAC and getattr(config, "BT_MUSIC_WHILE_SPEAKING", False)):
        return True
    if not uses_bt_mic():
        return True                               # another mic: the speaker can stay in music mode
    with _mode_lock:
        try:
            card = _card()
            cards = [c for c in _pactl_json("list", "cards") if c.get("name") == card]
            if not cards:
                return False                      # speaker not connected
            if cards[0].get("active_profile", "").startswith("headset") and bt_mic_present():
                return True
            name = next((p for p in cards[0].get("profiles", {}) if p.startswith("headset-head-unit")), None)
            if not name:
                return False
            subprocess.run(["pactl", "set-card-profile", card, name], capture_output=True, timeout=5)
            end = time.monotonic() + timeout
            while time.monotonic() < end:
                if bt_mic_present():
                    log("[audio] speaker -> call mode (its mic is on)")   # a switch mid-speech = broken audio
                    return True
                time.sleep(0.05)
            log("[audio] speaker didn't switch back to call mode in time")
        except Exception as e:
            log(f"[audio] call mode switch failed: {e}")
        return reconnect_bt(log)


def music_mode(timeout=4.0, log=print):
    """Switch the Bluetooth speaker to music mode (A2DP) and wait until it's ready.
    Call it only while the mic is closed. Safe to call repeatedly; returns True when ready."""
    if not (config.BT_AUDIO_MAC and getattr(config, "BT_MUSIC_WHILE_SPEAKING", False)):
        return False
    with _mode_lock:
        try:
            card = _card()
            ready, info = _music_ready(card)
            if ready:
                return True
            if not info:
                return False                      # speaker not connected
            profiles = info.get("profiles", {})
            name = "a2dp-sink" if profiles.get("a2dp-sink", {}).get("available", True) else \
                next((p for p in profiles if p.startswith("a2dp-sink")), None)
            if not name:
                return False
            subprocess.run(["pactl", "set-card-profile", card, name], capture_output=True, timeout=5)
            end = time.monotonic() + timeout
            while time.monotonic() < end:
                if _music_ready(card)[0]:
                    time.sleep(0.1)               # let the default sink settle on the new node
                    log("[audio] speaker -> music mode")
                    return True
                time.sleep(0.05)
            log("[audio] speaker didn't switch to music mode in time; speaking in call mode")
        except Exception as e:
            log(f"[audio] music mode switch failed: {e}")
        return False


def set_mic_hardware(log=print):
    """Fix the USB mic's own gain settings (ALSA mixer) at startup.

    Its "Auto Gain Control" turns the gain up whenever the person stops talking, which pulls in
    voices from across the room; and near full gain a close speaker clips (measured 2026-12-19:
    18-41% of samples clipped at 27/28). Every capture card with a 'Mic' control is set."""
    if config.MIC_HW_GAIN is None:
        return
    try:
        out = _run("arecord", "-l")
    except Exception:
        return
    for card in sorted(set(re.findall(r"^card (\d+):", out, re.M))):
        controls = _run("amixer", "-c", card, "scontrols")
        if "'Mic'" not in controls:
            continue
        done = []
        if "'Auto Gain Control'" in controls:
            subprocess.run(["amixer", "-c", card, "sset", "Auto Gain Control",
                            "on" if config.MIC_HW_AGC else "off"], capture_output=True)
            done.append(f"auto gain {'on' if config.MIC_HW_AGC else 'off'}")
        r = subprocess.run(["amixer", "-c", card, "sset", "Mic", "capture", f"{config.MIC_HW_GAIN}%"],
                           capture_output=True)
        if r.returncode == 0:
            done.append(f"gain {config.MIC_HW_GAIN}%")
        if done:
            log(f"[audio] mic (card {card}): " + ", ".join(done))
