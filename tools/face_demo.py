"""Try the face and its "speak now" edge glow without starting the robot (no mic, LLM or motors).

    .venv/bin/python -m tools.face_demo             # fullscreen
    .venv/bin/python -m tools.face_demo --windowed  # in a window
    .venv/bin/python -m tools.face_demo --tour      # show each style for one conversation, in turn

Keys:  1-5  style (aurora, neon, hud, beams, bar = the default)
       L  ready to talk      H  hearing you (fake voice)     W  waiting for the wake word
       S  robot speaking     T  thinking                     A  auto-cycle like a conversation
       F  fullscreen on/off  Esc / Q  quit
Then set the one you like in rover/local_config.py:  FACE_RING_STYLE = "bar"
"""

import argparse
import math
import time
import types

import pyray as rl

from rover import config
from rover.face_rl import FaceRL, RING_STYLES

# (status, ear, seconds) - roughly what a real exchange looks like
CYCLE = [("idle", "listening", 3.0), ("listening", "hearing", 2.5), ("thinking", "busy", 1.5),
         ("speaking", "speaking", 3.0), ("idle", "opening", 0.6)]
KEYS = {rl.KeyboardKey.KEY_L: ("idle", "listening"), rl.KeyboardKey.KEY_H: ("listening", "hearing"),
        rl.KeyboardKey.KEY_W: ("idle", "wake"), rl.KeyboardKey.KEY_S: ("speaking", "speaking"),
        rl.KeyboardKey.KEY_T: ("thinking", "busy")}
VISEMES = ["rest", "aa", "ee", "oo", "mm", "aa", "ff", "ee"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windowed", action="store_true")
    ap.add_argument("--tour", action="store_true", help="switch to the next style after each cycle")
    args = ap.parse_args()
    config.FACE_RING_STYLE = RING_STYLES[0] if args.tour else getattr(config, "FACE_RING_STYLE", RING_STYLES[0])
    st = types.SimpleNamespace(
        alive=True, status="idle", mode="normal", ear="listening", mic_level=0.0, emotion="", info="",
        hint="", moving=False, brain="", mic_name="demo", heard=[], heard_live="", heard_live_t=0.0,
        user_text="", reply_text="", mouth=0.0, viseme="rest", debate_topic="")
    face = FaceRL(st, on_interrupt=lambda: None, on_quit=lambda: setattr(st, "alive", False),
                  fullscreen=not args.windowed)
    auto, step, step_t = True, 0, time.monotonic()
    while st.alive and not rl.window_should_close():
        now = time.monotonic()
        if rl.is_key_pressed(rl.KeyboardKey.KEY_ESCAPE) or rl.is_key_pressed(rl.KeyboardKey.KEY_Q):
            break
        if rl.is_key_pressed(rl.KeyboardKey.KEY_F):
            rl.toggle_borderless_windowed()
        for i, name in enumerate(RING_STYLES):
            if rl.is_key_pressed(rl.KeyboardKey.KEY_ONE + i):
                config.FACE_RING_STYLE = name
        if rl.is_key_pressed(rl.KeyboardKey.KEY_A):
            auto, step, step_t = True, 0, now
        for key, (status, ear) in KEYS.items():
            if rl.is_key_pressed(key):
                auto, st.status, st.ear = False, status, ear
        if auto:
            if now - step_t > CYCLE[step][2]:
                step, step_t = (step + 1) % len(CYCLE), now
                if args.tour and step == 0:
                    i = RING_STYLES.index(config.FACE_RING_STYLE)
                    config.FACE_RING_STYLE = RING_STYLES[(i + 1) % len(RING_STYLES)]
            st.status, st.ear = CYCLE[step][0], CYCLE[step][1]
        # fake voice / mouth so the animations move
        talking = st.ear == "hearing"
        st.mic_level = (0.03 + 0.03 * abs(math.sin(now * 7)) * abs(math.sin(now * 2.3))) if talking else 0.002
        st.user_text = "Nova, what's the weather like today?" if st.ear in ("hearing", "busy", "speaking") else ""
        st.reply_text = "It looks sunny with a light breeze." if st.status == "speaking" else ""
        st.mouth = abs(math.sin(now * 9)) if st.status == "speaking" else 0.0
        st.viseme = VISEMES[int(now * 8) % len(VISEMES)] if st.status == "speaking" else "rest"
        st.info = f"DEMO  style {RING_STYLES.index(config.FACE_RING_STYLE) + 1}: {config.FACE_RING_STYLE}" \
                  f"  -  keys 1-5 style, L/H/W/S/T state, A auto, Q quit"
        rl.begin_drawing()
        face.draw(rl.get_screen_width(), rl.get_screen_height(), min(rl.get_frame_time(), 0.1))
        rl.end_drawing()
    rl.close_window()


if __name__ == "__main__":
    main()
