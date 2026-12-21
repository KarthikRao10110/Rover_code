"""Hardware configuration. All pin numbers are BCM GPIO numbers (not physical pins)."""

# --- L298N motor driver -------------------------------------------------------
# Pi -> L298N wires are the same as Nova's (pin 16 -> IN1, 18 -> IN2, 32 -> ENA,
# 36 -> IN3, 40 -> IN4, 33 -> ENB), but the motors are swapped between the outputs:
# OUT1/OUT2 drive the RIGHT motors and OUT3/OUT4 drive the LEFT motors.
# (The variable names keep their old IN numbers so existing local_config.py files still work.)

# Left side: two left motors in parallel on OUT3/OUT4 (L298N channel B)
LEFT_IN1 = 16      # physical pin 36 -> L298N IN3
LEFT_IN2 = 21      # physical pin 40 -> L298N IN4
LEFT_EN = 13       # physical pin 33 -> L298N ENB (PWM, jumper removed)

# Right side: two right motors in parallel on OUT1/OUT2 (L298N channel A)
RIGHT_IN3 = 23     # physical pin 16 -> L298N IN1
RIGHT_IN4 = 24     # physical pin 18 -> L298N IN2
RIGHT_EN = 12      # physical pin 32 -> L298N ENA (PWM, jumper removed)

# Flip these if a side drives backwards when commanded forward
# (run tools/motor_test.py to find out), or swap that side's two wires on its OUT screws.
LEFT_INVERTED = True
RIGHT_INVERTED = False   # right motors on OUT1/OUT2 run the other way round (tested on Lyra 2026-12-02)

# PWM frequency on ENA/ENB in Hz. L298N is happy around 500-2000 Hz.
PWM_FREQUENCY = 1000

# Hardware PWM for ENA/ENB. Software PWM (gpiozero/lgpio) is timed by the CPU, so while the
# LLM / speech models keep the Pi busy the pulses jitter and the motors go "ti ti ti".
# The Pi 5's PWM block keeps perfect time no matter what the CPU does. It needs this line in
# /boot/firmware/config.txt (then reboot):
#     dtoverlay=pwm-2chan,pin=12,func=4,pin2=13,func2=4
# "auto" = use hardware PWM when the overlay is active on the EN pins, otherwise software PWM
# (the log says which). True = hardware only (fail if missing), False = always software.
HARDWARE_PWM = "auto"
HW_PWM_CHIP = None                   # /sys/class/pwm/pwmchipN number; None = find it
HW_PWM_CHANNELS = {12: 0, 13: 1, 18: 2, 19: 3}   # Pi 5 GPIO -> PWM0 channel

# Below this duty cycle the motors usually just buzz without turning.
# Any non-zero command is mapped into [MIN_DUTY, 1.0]. Tune with motor_test.py.
MIN_DUTY = 0.35

# Max change in motor command per second (1.0 = full speed).
# 4.0 means 0 -> full in 0.25 s. Emergency stop bypasses this.
ACCEL_PER_SEC = 4.0
# After a voice/LLM move or turn (and on an obstacle stop) the motors are BRAKED for this long
# instead of left to coast: turns end where they should and obstacle stops are much shorter.
BRAKE_S = 0.15

# --- Ultrasonic sensors (HC-SR04, echo through 1k/2k divider) ------------------
# (trigger, echo). Names are free; the direction each one faces is in ULTRASONIC_ANGLES.
# Only these two are fitted (front: TRIG pin 29 / ECHO pin 31, rear: TRIG pin 38 / ECHO pin 35,
# VCC on 3.3 V: front pin 17, rear pin 1; GND: front pin 39, rear pin 34).
# List ONLY sensors that are really connected: an unconnected echo pin floats, picks up noise
# and reads as random distances (false obstacle stops) while every missing sensor slows the
# sweep down with its 30 ms timeout.
ULTRASONIC = {
    "front": (5, 6),
    "rear": (20, 19),
}

# --- Full power -----------------------------------------------------------------
# True = the motors always get 100% PWM duty whenever they run: voice moves, LLM moves,
# turns, near obstacles, and teleop (the 1..9 / [ ] speed keys are ignored). Needed to move
# with weight on board. Set False (here or in a robot's local_config.py) to use the speed
# settings below again. Obstacle STOPS still work either way; only the slow-down is gone.
FULL_POWER = True

# --- Teleop -----------------------------------------------------------------
DEFAULT_SPEED = 1.0        # speed limit for normal driving (0..1)
BOOST_SPEED = 1.0          # speed while boost is held
TURN_GAIN_MOVING = 0.5     # how hard to turn while driving forward/back (outer side stays at full)
TURN_GAIN_SPIN = 1.0       # speed when spinning in place
STICK_DEADZONE = 0.12
KEY_DEADMAN_SEC = 0.6      # held key with no repeat events for this long -> treat as released
CONTROL_HZ = 50
KEYBOARD_DRIVE = True      # drive with keyboard/gamepad while the main app runs (--no-keyboard to disable)

# --- Ultrasonic tuning ----------------------------------------------------------
# Note: classic HC-SR04 is a 5 V part; powered from 3.3 V many units read nothing or
# are erratic. If so, use 5 V + 1k/2k divider on Echo, or a 3.3 V-capable HC-SR04P / RCWL-1601.
ULTRASONIC_MAX_CM = 300            # readings beyond this = "nothing there"
ULTRASONIC_TIMEOUT_S = 0.03        # ~5 m round trip
ULTRASONIC_GAP_S = 0.012           # pause between sensors to avoid cross-talk
ULTRASONIC_MEDIAN_N = 3            # report the median of this many pings: drops single false short readings
                                   # (2026-12-09: rear read 6 cm once between 105 and 113 cm) and single misses
ULTRASONIC_HOLD_CM = 60            # if a sensor that just saw something closer than this suddenly hears nothing,
ULTRASONIC_HOLD_S = 0.4            # keep reporting that distance this long instead of "clear"
OBSTACLE_STOP_CM = 25              # every move stops when a sensor in the direction of travel is closer than this
                                   # (10 was too short: at 0.5 m/s the rover covered it before the stop took hold)
SLOW_ZONE_CM = 35                  # ...and slows down to AUTO_MIN_SPEED once something is closer than this
OBSTACLE_RESUME_S = 0.5            # keyboard driving: after an obstacle stop, that direction must read clear
                                   # this long before the motors restart (stops the stop-start "ti ti ti"
                                   # stutter when a sensor gives the odd false short reading)

# Mounting: front faces straight ahead, rear faces straight back. Degrees: 0 = ahead,
# + = right, 180 = behind. (Angled corner sensors, e.g. -30 / 30, would also guard turns.)
ULTRASONIC_ANGLES = {"front": 0, "rear": 180}
# Which sensors guard which motion (computed from the angles at the bottom of this file unless a
# robot's local_config.py sets them): forward = sensors facing forward, backward = facing back,
# turning left/right = sensors angled to that side (spinning swings the front corners out first).
STOP_CM_FORWARD = None
STOP_CM_BACKWARD = None
STOP_CM_TURN = None

# --- Autonomous motion (LLM tool calls) ------------------------------------------
# No wheel encoders, so distance/angle are timed. CALIBRATE: drive 1 s at speed 1.0 and
# measure metres; spin 1 s at speed 1.0 and measure degrees.
METRES_PER_SEC_AT_FULL = 0.5
DEGREES_PER_SEC_AT_FULL = 180.0
AUTO_DEFAULT_SPEED = 1.0
AUTO_MIN_SPEED = 1.0                # used near obstacles (SLOW_ZONE_CM); 1.0 = no slow-down
AUTO_MAX_SPEED = 1.0
AUTO_MAX_MOVE_SEC = 6.0            # hard cap per single command
AUTO_MAX_DISTANCE_M = 3.0

# --- Voice agent ------------------------------------------------------------------
LLAMA_SERVER = "/home/maximus/src/llama.cpp/build/bin/llama-server"
# One model at a time does everything (chat, tool calls / driving, debates). Slots each keep their
# own cached prompt: 0 = chat + tools, 1 = debating a person, 2 = debating the other robot.
# Several "brains" can be installed; the BRAIN button on the face (or the B key, or "switch your
# brain") swaps between them. The choice is remembered in logs/brain.txt.
BRAINS = {
    "claude": {"label": "Cloud", "kind": "api"},          # Claude API (models below), needs internet
    "qwen": {"label": "Local Qwen", "model": "models/llm/Qwen3-4B-Instruct-2507-Q4_0.gguf",
             "port": 8082, "ctx": 12288, "slots": 3},
    "lfm":  {"label": "Local LFM", "model": "models/llm/LFM3-Omni-2B-Q4_0.gguf",
             "port": 8082, "ctx": 12288, "slots": 3},
}
# The BRAIN button (B key, "switch your brain") toggles between the cloud and LOCAL_BRAIN.
# "use your cloud brain" / "use your local brain" / "go offline" pick one directly.
BRAIN = "claude"                   # brain every start begins with (cloud; falls back to LOCAL_BRAIN if unreachable)
LOCAL_BRAIN = "qwen"               # the local brain the switch goes to
LLM = BRAINS["qwen"]               # (kept for older code; the running brain is in rover/llm.py)

# --- Cloud brain (Claude) ---------------------------------------------------------------
# Reached through the Vercel AI Gateway (its Anthropic-compatible Messages API) or directly.
# Key: put it in rover/local_config.py (not in git) or export it in the environment:
#   Vercel:    AI_GATEWAY_API_KEY = "..."      (Vercel dashboard -> AI Gateway -> API keys)
#   Anthropic: ANTHROPIC_API_KEY = "sk-ant-..." (or run `ant auth login` on the Pi once)
CLOUD_PROVIDER = "vercel"                  # "vercel" (AI Gateway) or "anthropic" (direct)
AI_GATEWAY_API_KEY = None                  # None = the AI_GATEWAY_API_KEY environment variable
AI_GATEWAY_URL = "https://ai-gateway.vercel.sh"
AI_GATEWAY_ORDER = ["anthropic", "bedrock"]   # which providers behind the gateway to try first
ANTHROPIC_API_KEY = None
# Anthropic model IDs (the gateway's "anthropic/claude-haiku-5.5" form is made from these)
CLAUDE_MODEL_CHAT = "claude-sonnet-5-5"    # chat + driving tools (2026-12-21: Sonnet, follows the one-sentence rule better than Haiku)
CLAUDE_MODEL_DEBATE = "claude-sonnet-5-5"  # debating a person / the other robot: stronger arguments
CLAUDE_EFFORT = "low"                      # low = shortest wait; "medium"/"high" = more careful
CLAUDE_THINKING_OFF = True                 # no hidden reasoning before the first word (where allowed)
CLAUDE_MAX_TOKENS = 1024                   # safety cap per reply (~700 words); the word limits below end it first
# How long the cloud brain talks in normal chat. The prompt asks for one to-the-point sentence (two at
# most); this stops the voice at the first sentence end past the limit, so a chatty answer can't run on.
CLOUD_CHAT_MAX_WORDS = 25                  # normal chat: the voice stops at the FIRST sentence end (hard cap)
# (Debate turns, cloud or local, are one short sentence: see DEBATE_TURN_MAX_WORDS below.)
CLAUDE_HISTORY_TURNS = 8                   # exchanges kept in context on the cloud brain
CLAUDE_TIMEOUT_S = 30
CLAUDE_CONNECT_TIMEOUT_S = 4
CLAUDE_KEEPALIVE_S = 20                    # re-open the HTTPS connection when you start talking after this long
CLAUDE_FALLBACK_TO_LOCAL = True            # no internet / API down -> switch to LOCAL_BRAIN by itself
SLOT_CHAT, SLOT_DEBATE, SLOT_ROBOT_DEBATE = 0, 1, 2
LLM_THREADS_GEN = 3                # 3 beats 4 for generation on Pi 5 (memory bound)
LLM_THREADS_BATCH = 4
HISTORY_TURNS = 6                  # exchanges kept in context (cut back to half once reached)

TTS_ENGINE = "piper"                # "piper" = fast (default). "kokoro" = more natural but too slow on the Pi (2026-12-11)
TTS_KOKORO_DIR = "models/tts-candidates/kokoro-multi-lang-v1_0"   # the full-precision model (int8 is 2x SLOWER on the Pi)
TTS_KOKORO_VOICE = None             # speaker id; None = by robot name (Lyra 3 af_heart, Nova 16 am_michael)
TTS_KOKORO_SPEED = 1.0              # >1 faster
TTS_KOKORO_THREADS = 4
TTS_VOICE = "models/piper/en_US-lessac-medium.onnx"   # Lyra: female. Nova sets a male voice in its local_config.py
TTS_SPEED = 0.9                    # >1 slower, <1 faster (Piper length_scale); chatting is a bit quicker than reading
TTS_EXPRESSION = 0.8               # pitch/intonation variation (Piper noise_scale; voice default 0.667)
TTS_VARIETY = 0.05                 # random tempo/pause drift per sentence so it sounds talked, not read (0 = off)
TTS_PAUSE_S = 0.22                 # breathing gap between sentences (x1.2 after ? and !, half after "Oh!")
TTS_PAUSE_CLAUSE_S = 0.12          # gap after a piece cut at a comma (normal chat only)
TTS_GAIN = 3.0                     # loudness boost via soft limiter (1 = off, 3 = ~+7 dB, 4 = ~+8 dB, rougher)
TTS_RHYTHM = 1.0                   # timing variation between sounds (Piper noise_w; voice default 0.8)
# Cloud voice: on the cloud brain the robot speaks with a natural cloud voice (through the AI Gateway,
# same key); Piper above speaks on the local brain and takes over any sentence the cloud voice misses.
TTS_CLOUD = True                   # False = always Piper
TTS_CLOUD_MODEL = "elevenlabs/eleven-flash-v2.5"   # the fastest gateway voice model (measured 2026-12-18)
TTS_CLOUD_VOICE = None             # ElevenLabs voice id; None = by robot name (Lyra: Bella, Nova: Roger)
TTS_CLOUD_SPEED = 1.0              # 0.7-1.2; 1 = the voice's natural pace
TTS_CLOUD_GAIN = 2.0               # loudness boost (cloud audio starts louder than Piper's, so less than TTS_GAIN)
TTS_CLOUD_TIMEOUT_S = 4.0          # a sentence slower than this is spoken by Piper instead
CONTINUATION_WAIT_S = 0.8          # unfinished-sounding phrase: wait this long for the rest (was 1.5)
VAD_MIN_SILENCE_S = 0.6            # silence that ends a phrase (was 0.9). Lower = answers sooner,
                                   # but a pause mid-sentence may cut you off (it is joined back if
                                   # the phrase sounds unfinished, see CONTINUATION_WAIT_S)
POST_SPEECH_MUTE_S = 0.6           # keep the mic muted briefly after talking (Bluetooth delay + echo tail)
# "speak now" cue on the face, lit only while the mic really hears you: "bar" (colour wave
# along the bottom edge), "aurora", "neon", "hud" or "beams". Try them: python -m tools.face_demo
FACE_RING_STYLE = "bar"

ROBOT_NAME = "Lyra"                # each robot sets its own in rover/local_config.py
# Wake word: in normal conversation the robot only answers when its name is in the sentence,
# then keeps listening without the name for WAKE_WINDOW_S after each reply. (Debate mode with a
# person needs no wake word.) Start with --no-wake-word to answer everything.
WAKE_WORD = True
WAKE_WORDS = None                  # None = the robot's name + common mishearings of it
WAKE_WINDOW_S = 45

# --- Audio device -------------------------------------------------------------------
# Bluetooth speaker to keep connected (None = use whatever PipeWire defaults to).
BT_AUDIO_MAC = "41:42:04:5B:3E:70"   # "Pico" speaker (was AC:EF:92:E6:D6:1A, Xiaomi Sound Outdoor)
# Mic: None = the system default mic (Settings / pavucontrol / `wpctl set-default <id>`). If that
# is the Bluetooth speaker's mic it is switched to call mode to listen; any other mic (USB...)
# leaves the speaker in music mode. Or name a PipeWire source to force one, e.g.
# "bluez_input.41:42:04:5B:3E:70" (the Pico's mic). List them with: pactl list sources short
MIC_SOURCE = None
# False = the mic is a separate device (USB...): the Bluetooth speaker is used for sound only and
# stays in music mode (A2DP) all the time, never switching to call mode, so there is no switching
# delay before each reply. Its own mic is never used, even if the system default points at it.
# True = the speaker's mic may be used (then it switches to call mode to listen).
BT_SPEAKER_MIC = False
BT_MUSIC_WHILE_SPEAKING = True       # speak in music mode (A2DP: louder, clearer); the mic is closed while talking
# Phone as the mic, over Wi-Fi (rover/phone_mic.py). True: the robot serves a page at
# https://<robot-ip>:PHONE_MIC_PORT; open it on a phone on the same Wi-Fi and tap Talk.
# The MIC button on the face (bottom right, shows on hover; or the M key) switches Phone <-> USB.
# On Phone the phone's mic is used while it sends audio, and the USB mic otherwise (it keeps running
# as the fallback). On USB the phone is ignored. MIC_DEFAULT is what every start begins with:
# USB here; Lyra's local_config.py sets "phone".
PHONE_MIC = True
MIC_DEFAULT = "usb"                  # "phone" or "usb"
PHONE_MIC_PORT = 8443
PHONE_MIC_IDLE_S = 4.0               # nothing from the phone for this long -> back to the USB mic. Was 1 s:
                                     # phone Wi-Fi naps (power saving) for over a second at times, and the
                                     # robot flipped phone <-> USB every few seconds, losing the words in between
MIC_SILENT_TIMEOUT_S = 3.0           # no audio data at all for this long -> mic is gone
# USB mic hardware settings, applied at startup. Its Auto Gain Control boosted the gain whenever
# the speaker paused, so voices across the room got in; near full gain a close voice clipped.
MIC_HW_GAIN = 50                     # % of the mic's capture gain (None = leave it alone)
MIC_HW_AGC = False
# Background-voice gate: sound this many dB quieter than the person talking to the robot counts
# as silence, so a phrase ends when they stop instead of running on with other people's voices,
# and a whole phrase that quiet is dropped. The reference level slowly fades (MIC_GATE_FADE_DB_S
# per second of listening) so a softer speaker can still get in. 0 = off.
MIC_GATE_DB = 15.0
MIC_GATE_FADE_DB_S = 1.0
# The other robot tells this one while it talks (over the Bluetooth link), and this robot ignores
# its mic meanwhile, plus this long after (speaker delay / room echo).
PEER_VOICE_TAIL_S = 1.0
PEER_TALKING_REPEAT_S = 3.0          # while talking, repeat "I'm talking" to the other robot this often,
PEER_TALKING_HOLD_S = 7.0            # and it ignores its mic this long after each one (if "stopped" is lost)

# --- Turn-taking ---------------------------------------------------------------------
# Strictly one at a time: the mic is muted while the robot talks and anything heard while it is
# thinking is dropped (except "stop"). There is no talking over the robot.
PARTIAL_EVERY_S = 0.8                # live transcript refresh while you speak
STT_THREADS = 3                      # Parakeet threads: 3 is fastest on a Pi 5 (4 is no faster, and fights the LLM)
STOP_WHILE_TALKING = True            # "Lyra, stop" (name + stop) works while the robot talks or thinks
STOP_CHECK_EVERY_S = 0.8             # how often the last few seconds are checked for it (CPU vs. reaction time)
STOP_CHECK_WINDOW_S = 2.5            # how much audio each check looks at
BUSY_MAX_PHRASE_S = 3.0              # while thinking/debating, skip phrases longer than this (only "stop" matters)
SAVE_UTTERANCES = True               # keep the last 30 heard phrases in logs/utterances/ (debugging STT)

# --- Robot vs robot debate -------------------------------------------------------------
# The two rovers send each other their exact words directly over Bluetooth (pair the Pis once);
# they still speak out loud for the audience. Set PEER_* on each robot in rover/local_config.py.
PEER_NAME = None                     # the other robot's name, e.g. "Nova"
PEER_BT_MAC = None                   # the other Pi's Bluetooth address (`bluetoothctl show` on it)
LINK_BT_CHANNEL = 22                 # RFCOMM channel both robots listen on (1-30)
LINK_KEEPALIVE_S = 5.0               # the link stays connected; ping the other robot this often when idle
LINK_KEY = "change-me"               # shared secret, must be the same on both robots
ROBOT_DEBATE_ROUNDS = 5              # turns per robot (opening, 3 rebuttals, closing); the host's setting is used
ROBOT_DEBATE_WORDS = 20              # each debate turn is ONE sentence; the prompt asks for at most this many words
# Hard limit for one debate turn (with the other robot or with a person, cloud or local brain).
# Long turns made the debate drag and gave the speaker more chances to stutter: a sentence that
# runs past this is cut at its last comma before the limit and ended there with a full stop.
DEBATE_TURN_MAX_WORDS = 25
# Debate with a person: how long it lasts. Both debates on 2026-12-21 ran 20+ turns, went in
# circles after about 10 and never ended on their own. So the robot argues for DEBATE_MAX_TURNS of
# the person's turns, starts heading for common ground DEBATE_WRAP_TURNS before the end, then gives a
# one-sentence closing and goes back to normal chat. After DEBATE_MIN_TURNS, "nice debating", "fair
# enough", "let's agree to disagree" etc. also end it.
DEBATE_MAX_TURNS = 10
DEBATE_WRAP_TURNS = 2
DEBATE_MIN_TURNS = 4
DEBATE_HISTORY_TURNS = 14            # keep the WHOLE debate in context (8 made it forget what was said)
# Topics the robot suggests when asked ("suggest a topic", "you choose", "anything", "any of these").
# (topic as spoken, words that tie it to what was just said). It prefers topics that match the
# request ("something about space") or the recent conversation, and doesn't repeat recent ones.
DEBATE_TOPICS = [
    ("social media is becoming a threat rather than a benefit", "social media instagram youtube tiktok phone internet online"),
    ("human well-being matters more than digital entertainment", "health happy games screen phone entertainment mind"),
    ("Mars missions cost billions that could solve problems on Earth", "space mars rocket nasa money planet poverty"),
    ("protecting Earth should come before escaping to another planet", "space planet earth climate environment mars nature"),
    ("AI will take away more jobs than it creates", "ai artificial intelligence jobs work robots future chatgpt"),
    ("students should be allowed to use AI for homework", "ai chatgpt claude homework school students study"),
    ("robots should never replace teachers", "robot robots teacher teachers school class ai"),
    ("smartphones should be banned in schools", "phone phones mobile school students class"),
    ("children under sixteen should not have social media", "social media kids children teenagers instagram"),
    ("online classes are better than classroom learning", "online school class learning covid internet"),
    ("homework does more harm than good", "homework school study students"),
    ("exams should be replaced by projects", "exam exams test marks school projects"),
    ("video games do more good than harm", "games gaming video play fun"),
    ("influencers are bad role models for teenagers", "influencers youtube instagram social media fame"),
    ("plastic should be completely banned", "plastic environment pollution ocean nature"),
    ("electric cars will not save the planet", "cars electric climate environment pollution"),
    ("junk food should be taxed like cigarettes", "food junk health eating sugar"),
    ("everyone should learn to code", "coding code programming computer technology"),
    ("zoos should be shut down", "animals zoo zoos nature"),
    ("sports matter as much as studies", "sports games study school cricket football"),
]

# --- Per-robot overrides ------------------------------------------------------------------
# rover/local_config.py (not shared between robots) can override anything above: name, pins,
# sensors, calibration, peer address. See rover/local_config.example.py.
try:
    from .local_config import *  # noqa: F401,F403
except ImportError:
    pass

# FULL_POWER wins over any lower speed a robot's local_config.py sets, so every robot gets
# 100% duty whenever its motors run.
if FULL_POWER:
    DEFAULT_SPEED = BOOST_SPEED = TURN_GAIN_SPIN = 1.0
    AUTO_DEFAULT_SPEED = AUTO_MIN_SPEED = AUTO_MAX_SPEED = 1.0


def _angle(name):
    if name in ULTRASONIC_ANGLES:
        return ULTRASONIC_ANGLES[name]
    return 180 if "rear" in name or "back" in name else 0


if STOP_CM_FORWARD is None:
    STOP_CM_FORWARD = {n: OBSTACLE_STOP_CM for n in ULTRASONIC if abs(_angle(n)) < 90}
if STOP_CM_BACKWARD is None:
    STOP_CM_BACKWARD = {n: OBSTACLE_STOP_CM for n in ULTRASONIC if abs(_angle(n)) > 90}
if STOP_CM_TURN is None:
    STOP_CM_TURN = {"left": {n: OBSTACLE_STOP_CM for n in ULTRASONIC if -90 < _angle(n) < 0},
                    "right": {n: OBSTACLE_STOP_CM for n in ULTRASONIC if 0 < _angle(n) < 90}}
# speech-recognition slips of each name (not real words/names, so they can't trigger by accident)
MISHEARD_NAMES = {"lyra": ["lira", "laira", "leira", "lyre", "lyrah", "lera", "leera", "lyla"],
                  "nova": ["novah", "noha", "nohva", "nowa", "nowva", "nava", "novva", "nouva", "knova"],
                  "rover": ["rovers", "rova", "rober"]}
# when the OTHER robot is named in "debate <name>" a looser match is fine (the word "debate" is
# needed too), so a few real words that sound like it count as well
_PEER_EXTRA = {"nova": ["noah", "nover", "novo", "no va", "nor va", "nova's", "lova", "nora", "noa"], "lyra": ["laura", "lara", "lyrics"]}
if TTS_KOKORO_VOICE is None:
    TTS_KOKORO_VOICE = {"lyra": 3, "nova": 16}.get(ROBOT_NAME.lower(), 3)   # 3 af_heart, 16 am_michael
if WAKE_WORDS is None:
    WAKE_WORDS = [ROBOT_NAME.lower()] + MISHEARD_NAMES.get(ROBOT_NAME.lower(), [])
PEER_NAMES = ([PEER_NAME.lower()] + MISHEARD_NAMES.get(PEER_NAME.lower(), []) + _PEER_EXTRA.get(PEER_NAME.lower(), [])
              if PEER_NAME else [])
