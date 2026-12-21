"""Rover voice agent: face + ears + brain + voice + wheels, all in one process.

    .venv/bin/python -m rover.main                 # everything, fullscreen face
    .venv/bin/python -m rover.main --windowed      # face in a window (testing on the desktop)
    .venv/bin/python -m rover.main --no-motors --no-sensors
Usually started via ./start_rover.sh or the desktop icon.
"""

import argparse
import os
import signal
import threading
import time

from . import config
from .agent import Agent, State
from .llm import ROOT, Brain

LOG_DIR = os.path.join(ROOT, "logs")


def log(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windowed", action="store_true", help="face in a window instead of fullscreen")
    ap.add_argument("--no-face", action="store_true", help="run without any display")
    ap.add_argument("--face", choices=["raylib", "pygame"], default="raylib",
                    help="raylib = GPU face with expressions + lip sync (default); pygame = simple fallback")
    ap.add_argument("--no-motors", action="store_true")
    ap.add_argument("--no-sensors", action="store_true")
    ap.add_argument("--no-keyboard", action="store_true", help="no keyboard/gamepad driving")
    ap.add_argument("--no-wake-word", action="store_true",
                    help=f'answer everything, not only when called "{config.ROBOT_NAME}"')
    args = ap.parse_args()
    os.chdir(ROOT)
    os.makedirs(LOG_DIR, exist_ok=True)

    state = State()
    parts = {}

    def shutdown(*_):
        if not state.alive:
            return
        log("shutting down")
        state.alive = False

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)

    def interrupt():
        if "agent" in parts:
            parts["agent"].interrupt("screen/space bar")

    def stop_debate():                       # STOP DEBATE button on the face / D key
        if "agent" in parts:
            parts["agent"].end_debate("screen button")

    def reset_chat():                        # hidden RESET button, top left (shows on hover)
        if "agent" in parts and state.status != "starting":
            parts["agent"].reset_conversation()

    def switch_brain():                      # BRAIN button on the face / B key
        if "agent" in parts and state.status != "starting":
            parts["agent"].switch_brain()

    # ------------------------------------------------------------------ boot ------
    def boot():
        try:
            brain = Brain(os.path.join(LOG_DIR, "llm.log"), log=log)
            parts["brain"] = brain
            state.brain = brain.label
            state.info = ("connecting to the cloud brain..." if brain.is_api
                          else f"starting the language model ({brain.label})...")
            llm_ready = threading.Thread(target=brain.start, name="llm-start", daemon=True)
            llm_ready.start()                    # loads while the voice and ears load

            state.info = "loading voice..."
            from .tts import Speaker
            speaker = Speaker()
            parts["speaker"] = speaker

            state.info = "connecting speaker..."
            from .audio import ensure_bt, mic_target
            if not ensure_bt(log):
                state.info = "speaker/mic not connected - turn it on, retrying..."

            state.info = "loading ears..."
            from .audio import set_mic_hardware
            set_mic_hardware(log)                # USB mic: auto gain off, sane gain (no clipping)
            from .stt import Listener, ListenerConfig
            listener = Listener(ListenerConfig(mic_target=mic_target,   # re-checked each time the mic opens
                                               threads=config.STT_THREADS,
                                               min_silence=config.VAD_MIN_SILENCE_S,
                                               gate_db=config.MIC_GATE_DB,
                                               gate_fade_db_s=config.MIC_GATE_FADE_DB_S,
                                               silent_timeout=config.MIC_SILENT_TIMEOUT_S,
                                               save_dir=os.path.join(LOG_DIR, "utterances")
                                               if config.SAVE_UTTERANCES else None),
                                partial_every=config.PARTIAL_EVERY_S)
            parts["listener"] = listener

            from .audio import current_mic
            name, desc = current_mic()
            log(f"[audio] mic: {desc or 'none found'} ({name or '-'})"
                + ("" if mic_target() else " = system default"))
            state.mic_name = desc or name
            usb_mic_name = [state.mic_name]

            if config.PHONE_MIC:            # phone page over Wi-Fi; the USB mic stays the fallback
                from .phone_mic import PhoneMic
                phone = PhoneMic(log=log, state=state)

                def on_mic_switch(source):
                    listener.reset_gate()   # phone and USB mic are not equally loud
                    state.mic_name = "phone" if source == "phone" else usb_mic_name[0]
                phone.on_switch = on_mic_switch

                def on_phone_press():       # hold-to-talk while the robot talks/thinks: cut in
                    if state.ear in ("speaking", "busy") and "agent" in parts:
                        parts["agent"].interrupt("phone talk button", keep_setup=True)
                phone.on_press = on_phone_press
                listener.wrap_chunks = phone.wrap
                parts["phone"] = phone.start()
                state.mic_pref = "phone" if phone.prefer_phone else "usb"

            sensors = None
            if not args.no_sensors:
                try:
                    from .sensors import UltrasonicArray
                    sensors = UltrasonicArray().start()
                except Exception as e:
                    log(f"[sensors] disabled: {e}")
            parts["sensors"] = sensors

            rover = None
            if not args.no_motors:
                try:
                    from .motion import RoverControl
                    rover = RoverControl(sensors=sensors)
                except Exception as e:
                    log(f"[motors] disabled: {e}")
            parts["rover"] = rover
            if rover and config.KEYBOARD_DRIVE and not args.no_keyboard:
                try:
                    from .keydrive import KeyDrive
                    parts["keydrive"] = KeyDrive(rover, sensors, log=log).start()
                except Exception as e:
                    log(f"[keys] keyboard driving disabled: {e}")

            state.info = "waking up the brain..."
            llm_ready.join()
            if not brain.running():
                raise RuntimeError(f"the language model ({brain.label}) didn't start, see logs/llm.log")
            state.brain = brain.label            # (the cloud may have fallen back to the local brain)

            # The other robot says when it starts/stops talking (and repeats "talking" every few
            # seconds), so this one can ignore its mic meanwhile: otherwise its voice, heard
            # through the mic, was taken for a person talking to this robot.
            peer_voice_until = [0.0]

            def on_link_message(m):
                if m.get("type") == "speaking":
                    peer_voice_until[0] = time.monotonic() + (
                        config.PEER_TALKING_HOLD_S if m.get("on") else config.PEER_VOICE_TAIL_S)
                    return {"ok": True}
                return parts["agent"].robot_debate.on_message(m)

            from .link import PeerLink
            link = PeerLink(on_message=on_link_message, log=log)
            agent = Agent(state, speaker, rover, sensors, link=link,
                          wake_word=config.WAKE_WORD and not args.no_wake_word, log=log)
            agent.on_shutdown = shutdown         # voice command "shut down" closes the app
            agent.set_brain(brain)               # cloud or local chat clients
            parts["agent"] = agent
            # Warm up ALL prompt caches before saying "ready" or accepting a robot debate.
            # (Warming the debate slots in the background after "ready" made the first question
            # or the first debate turn wait 50-90 s behind them.)
            state.info = ("connecting to the cloud brain..." if brain.is_api
                          else "warming up the brain (first boot takes ~2 min)...")
            agent.warm_up()
            agent.warm_up(background=True)       # debate slots (runs here, synchronously)
            try:
                link.start()                     # only now can the other robot start a debate
            except OSError as e:
                log(f"[link] robot-to-robot link disabled: {e}")
                agent.link = link = None

            # live transcript while you talk (not while the robot is thinking: it would steal CPU)
            def on_partial(t):
                state.user_text = t + " …"
                state.heard_live, state.heard_live_t = t, time.monotonic()
                agent.user_started_talking()     # cloud: have the API connection open by the time you stop
            listener.on_partial = on_partial
            def on_dropped(why):
                state.log_heard("", why, "drop")
                log(f"[mic] phrase skipped: {why}")   # in the log too, to see why speech was missed
            listener.on_dropped = on_dropped
            listener.partials_enabled = lambda: not agent.busy() and not agent.robot_debate.active
            # Listen only when the robot is done: from the moment it starts thinking until its
            # reply ends, the mic is ignored (no speech detection, no transcription), so all the
            # CPU goes to the reply. (It is muted while talking anyway.) Tap the screen to stop it.
            listener.hold = lambda: agent.busy() or time.monotonic() < peer_voice_until[0]
            # While thinking or in a robot debate, only short phrases ("stop", "stop the debate")
            # are worth transcribing: everything longer is ignored anyway, and transcribing it
            # steals CPU from the LLM (background chatter halved its speed).
            # ...but "Lyra, stop" still works while it talks or thinks (USB mic only: a Bluetooth
            # speaker's own mic is closed while it plays)
            listener.stop_only = lambda: config.STOP_WHILE_TALKING
            listener.stop_every, listener.stop_window = config.STOP_CHECK_EVERY_S, config.STOP_CHECK_WINDOW_S
            listener.on_stop_text = agent.hear_stop_only
            listener.max_phrase_s = lambda: (config.BUSY_MAX_PHRASE_S
                                             if agent.robot_debate.active or agent.busy() else None)

            # strict turn-taking: the mic is muted while the robot talks (+ a short echo tail)
            unmute_timer = [None]

            # Music mode: if the mic is the Bluetooth speaker's own, it is CLOSED while talking so
            # the speaker can switch to A2DP (louder, clearer); reopening it switches back to call
            # mode. With any other mic (the system default can be a USB mic) the speaker simply
            # stays in music mode. Checked again every time, so plugging a mic in/out just works.
            from .audio import music_mode, call_mode, uses_bt_mic
            music = bool(config.BT_AUDIO_MAC and config.BT_MUSIC_WHILE_SPEAKING)
            listener.close_when_muted = music and uses_bt_mic()
            if music:
                speaker.before_stream = lambda: music_mode(log=log)
                if not uses_bt_mic():           # separate mic: put the speaker in music mode now and
                    threading.Thread(target=music_mode, kwargs={"log": log},   # leave it there
                                     name="music-mode", daemon=True).start()

            def on_speaking(active):
                if unmute_timer[0]:
                    unmute_timer[0].cancel()
                if active:
                    listener.muted = True
                    listener.close_when_muted = music and uses_bt_mic()
                    if music:   # start switching while the first sentence is being synthesized
                        threading.Thread(target=lambda: (time.sleep(0.15), music_mode(log=log)),
                                         name="music-mode", daemon=True).start()
                else:
                    unmute_timer[0] = threading.Timer(config.POST_SPEECH_MUTE_S, unmute)
                    unmute_timer[0].start()

            def unmute():
                if speaker.speaking():
                    return
                if music and agent.robot_debate.active and uses_bt_mic():
                    # Robot debate, and the mic is the speaker's own: keep it closed until the
                    # debate ends. Opening it between turns flipped the speaker to call mode and
                    # back before every turn (a pause, then the first words cut off). STOP DEBATE
                    # on the screen still works, and so does "stop the debate" to the other robot.
                    return
                if music:
                    call_mode(log=log)   # don't rely on WirePlumber: switch back ourselves
                if not speaker.speaking():
                    listener.muted = False
            speaker.on_state = on_speaking
            agent.robot_debate.after_stop = lambda: threading.Thread(target=unmute, name="unmute",
                                                                     daemon=True).start()
            if link:
                link.quiet = speaker.speaking
                voice_changed = threading.Event()

                def tell_peer_voice():
                    """Tell the other robot when this one talks, so it doesn't take our voice for a
                    person. Repeated while talking: a lost "stopped" message then only deafens it
                    for config.PEER_TALKING_HOLD_S."""
                    sent, sent_t = None, 0.0
                    while state.alive:
                        on, now = speaker.speaking(), time.monotonic()
                        if on != sent or (on and now - sent_t >= config.PEER_TALKING_REPEAT_S):
                            sent = on if link.tell({"type": "speaking", "on": on}) else None
                            sent_t = now
                        voice_changed.wait(0.25)
                        voice_changed.clear()

                prev_on_state = speaker.on_state
                speaker.on_state = lambda active: (prev_on_state(active), voice_changed.set())
                threading.Thread(target=tell_peer_voice, name="peer-voice", daemon=True).start()

            def listen_loop():
                while state.alive:
                    try:
                        for text in listener.utterances():
                            if not state.alive:
                                return
                            if state.info.startswith("mic"):
                                state.info = ""
                            agent.hear(text)
                    except Exception as e:  # BT dropped / mic unplugged: reconnect and retry
                        log(f"[mic] {e}")
                        state.info = "mic disconnected - reconnecting..."
                        if music and uses_bt_mic() and "only silence" in str(e):
                            from .audio import reconnect_bt
                            reconnect_bt(log)     # the speaker's mic link went bad: start fresh
                        elif music:
                            call_mode(log=log)
                        if ensure_bt(log):
                            state.info = ""
                            from .audio import current_mic
                            name, desc = current_mic()
                            usb_mic_name[0] = desc or name
                            if state.mic_name != "phone":
                                state.mic_name = usb_mic_name[0]
                        else:
                            time.sleep(3)

            threading.Thread(target=listen_loop, name="listen", daemon=True).start()
            threading.Thread(target=agent.run, name="agent", daemon=True).start()
            log(f"ready  (motors: {'yes' if rover else 'no'}, keyboard: {'yes' if 'keydrive' in parts else 'no'}, sensors: {'yes' if sensors else 'no'}, "
                f"wake word: {'yes' if agent.wake_word else 'no'}, "
                f"other robot: {config.PEER_NAME + ' @ bluetooth ' + config.PEER_BT_MAC if link and link.configured() else 'not set'})")
            speaker.say(f"Hi, I'm {config.ROBOT_NAME}. I'm awake and listening.")
            if brain.fell_back:
                speaker.say("I couldn't reach my cloud brain, so I'm using my local one for now.")
        except Exception as e:
            log(f"[boot] FAILED: {type(e).__name__}: {e}")
            state.info = f"startup failed: {e}"

    # ---------------------------------------------------- live status for the face --
    def ear_state(sp, li, ag):
        """What the on-screen ear indicator shows: can the robot hear the user right now?"""
        if not (sp and li and ag) or state.status == "starting":
            return ""
        if sp.speaking():
            return "speaking"                # mic off while talking: tap the screen to stop
        if not li.mic_open:
            return "opening"                 # mic switching back on after talking
        if ag.robot_debate.active:
            return "debate"
        if ag.busy():
            return "busy"
        if li.hearing_speech:
            return "hearing"
        return "listening" if ag.awake() else "wake"

    def status_loop():
        while state.alive:
            sp, li, ag, ro = parts.get("speaker"), parts.get("listener"), parts.get("agent"), parts.get("rover")
            if ag:
                if sp and sp.speaking():
                    state.status = "speaking"
                elif ag.busy():
                    state.status = "thinking"
                elif li and not li.muted and li.hearing_speech:
                    state.status = "listening"
                else:
                    state.status = "idle"
            state.ear = ear_state(sp, li, ag)
            state.mouth = sp.mouth_level() if sp else 0.0
            state.viseme = sp.viseme() if sp and hasattr(sp, "viseme") else "rest"
            if sp:
                state.reply_text = sp.caption()   # subtitles follow the voice, not the LLM
            state.mic_level = li.level if li and not li.muted else 0.0
            state.moving = bool(ro and ro.busy())
            time.sleep(1 / 30)

    def switch_mic():                        # MIC button on the face / M key: Phone <-> USB
        phone = parts.get("phone")
        if phone:
            state.mic_pref = phone.toggle()

    threading.Thread(target=boot, name="boot", daemon=True).start()
    threading.Thread(target=status_loop, name="status", daemon=True).start()

    try:
        if args.no_face:
            while state.alive:
                time.sleep(0.2)
        else:
            face = None
            if args.face == "raylib":
                try:
                    from .face_rl import FaceRL
                    face = FaceRL(state, on_interrupt=interrupt, on_quit=shutdown, fullscreen=not args.windowed,
                                  on_brain=switch_brain, on_stop_debate=stop_debate, on_reset=reset_chat,
                                  on_mic=switch_mic)
                except Exception as e:
                    log(f"[face] raylib face failed ({e}); using the simple face")
            if face is None:
                from .face import Face
                face = Face(state, on_interrupt=interrupt, on_quit=shutdown, fullscreen=not args.windowed,
                            on_brain=switch_brain, on_stop_debate=stop_debate, on_reset=reset_chat)
            face.run()
    finally:
        state.alive = False
        for name in ("keydrive", "rover", "sensors"):
            p = parts.get(name)
            if p:
                try:
                    p.close()
                except Exception:
                    pass
        if parts.get("speaker"):
            parts["speaker"].cancel()
        if parts.get("brain"):
            parts["brain"].stop()
        log("bye")
        os._exit(0)  # don't wait on the blocking mic thread


if __name__ == "__main__":
    main()
