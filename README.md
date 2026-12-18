# Rover

Raspberry Pi 5 rover → voice agent with a face, driving, and debate mode. Its brain runs in the
cloud (Claude API) by default for fast, fuller answers; one tap switches to a local model (works offline).
Pin map and all tuning live in `rover/config.py`.

## Setup on a new Pi 5 (e.g. the second rover)
```bash
sudo apt install python3-lgpio python3-gpiozero python3-evdev python3-numpy python3-requests python3-pygame pipewire-bin
git clone https://github.com/KarthikRao10110/Rover_code.git rover_code && cd rover_code
python3 -m venv --system-site-packages .venv && .venv/bin/pip install -r requirements.txt
cp rover/local_config.example.py rover/local_config.py   # then edit: name, pins, sensors, other robot
```
Cloud brain: it reaches Claude through the **Vercel AI Gateway**. Put the gateway key in
`rover/local_config.py` (not in git): `AI_GATEWAY_API_KEY = "..."` (Vercel dashboard → AI Gateway →
API keys), or export `AI_GATEWAY_API_KEY`. To go to Anthropic directly instead, set
`CLOUD_PROVIDER = "anthropic"` and `ANTHROPIC_API_KEY`. Without a key or internet the robot starts on the local brain.

Mic: use a separate mic (USB...), set as the system default. The Bluetooth speaker then stays in
music mode the whole time (`BT_SPEAKER_MIC = False`, the default), so replies start without the
call-mode/music-mode switch. With no separate mic plugged in it falls back to the speaker's own mic
(closed while talking, as before). Set `BT_SPEAKER_MIC = True` to always use the speaker's mic.
Not in git (too big), put them in `models/`:
| file | source |
|---|---|
| `models/llm/Qwen3-4B-Instruct-2507-Q4_0.gguf` | Qwen3-4B-Instruct-2507 GGUF, Q4_0 (Hugging Face) |
| `models/llm/LFM3-Omni-2B-Q4_0.gguf` (optional 2nd brain) | Hugging Face `LiquidAI/LFM3-Omni-2B-GGUF`, Q4_0 |
| `models/parakeet-tdt-0.6b-v2/` (encoder/decoder/joiner `.int8.onnx`, `tokens.txt`) | sherpa-onnx release `sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8` |
| `models/silero_vad.onnx` | sherpa-onnx release `asr-models/silero_vad.onnx` |
| `models/piper/en_US-lessac-medium.onnx` (+ `.onnx.json`) | Hugging Face `rhasspy/piper-voices` (Lyra's female voice, the default) |
| `models/piper/en_US-hfc_male-medium.onnx` (+ `.onnx.json`) | Hugging Face `rhasspy/piper-voices` (Nova's male voice, set by `TTS_VOICE` in its `local_config.py`) |

```bash
# Nova's voice
cd models/piper && for e in onnx onnx.json; do
  curl -fLO https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/hfc_male/medium/en_US-hfc_male-medium.$e; done
```

llama.cpp: build `llama-server` (`cmake -B build -DGGML_NATIVE=ON && cmake --build build -j4 --target llama-server`)
and set `LLAMA_SERVER` in `rover/config.py` if it isn't at `~/src/llama.cpp/build/bin/llama-server`.

## Update to the latest code
```bash
./update_rover.sh                # stop, git pull, install packages, check settings + mic, test the cloud brain, start
```
Or, with Claude Code on the Pi, just ask it to "pull the latest changes and set up the rover"
(`CLAUDE.md` tells it what to do, including asking for the gateway key if it's missing).

## Start / stop
```bash
./start_rover.sh                 # everything, fullscreen face   (or double-click "Rover" on the desktop)
./start_rover.sh --windowed      # face in a window
./start_rover.sh --no-wake-word  # answer everything, not only when called by name
./start_rover.sh --help          # --no-motors --no-sensors --no-face
./stop_rover.sh
```
First start takes seconds on the cloud brain, ~1–2 min on a local one (model load + prompt warm-up).
Logs: `logs/rover.log`, `logs/llm.log`.

Face controls: **Space** or **tap the screen** = stop moving + stop talking (+ stop a robot debate),
**Esc/Q** quit, **F** fullscreen.

## Talking to it
- **Wake word:** say its name ("Lyra, what's photosynthesis?"). After each reply it keeps listening
  without the name for 15 s. In debate mode no name is needed.
- **Strict turn-taking:** you talk, it answers, then it listens again. The mic is muted while it
  speaks and anything said while it's thinking is ignored. Only **"stop"** always gets through.
- **Shut down:** "Lyra, shut down" (also "shutdown", "power off", "turn yourself off",
  "close the app") says bye and closes the whole app, like `./stop_rover.sh`.
- **Debates always confirm the topic first:** "start a debate" → "What should we debate about?" →
  you name it → "Just to check, you want to debate: … Shall we start?" → **yes** starts it,
  **no** (or "no, <other topic>") changes it, "never mind" cancels. Unclear answers (background
  noise) get re-asked; after 3 it gives up, and an unanswered question expires after 40 s.
- Plain driving commands ("go forward one metre", "turn left", "spin twice", "come here",
  "what's in front of you") are executed instantly without the LLM.
- Anything else goes to the LLM, which can drive itself with tools (below).

## How it works
```
mic → Silero VAD → Parakeet STT → wake word → router ─┬ "stop" ─────────→ motors off, voice off (instant)
                                                      ├ driving command → commands.py parser (instant)
                                                      ├ normal chat ────→ brain + tools  (cloud: Haiku 5.5 / local: slot 0)
                                                      ├ debate a person → brain, argues the other side (cloud: Sonnet 5.5 / local: slot 1)
                                                      └ robot debate ───→ robot_debate.py + link.py   (cloud: Sonnet 5.5 / local: slot 2)
LLM text streams → sentence splitter → voice → speaker (starts talking while still writing)
                  (cloud brain: ElevenLabs cloud voice via the AI Gateway; local brain, or a slow cloud sentence: Piper)
```
### Cloud or local brain
The **BRAIN** button in the top-right corner of the face (or **B**, or "Lyra, switch your brain")
toggles between the two. "Lyra, use your cloud brain" / "use your local brain" / "go offline" pick one.
The switch lasts until the next restart: every start tries the cloud first, and uses the local brain only if the cloud can't be reached.

| brain | runs on | notes |
|---|---|---|
| **Cloud** (default) | Claude via the Vercel AI Gateway: Haiku 5.5 for chat + driving, Sonnet 5.5 for debates | first word in well under a second of LLM time, short, to-the-point answers of one or two sentences (`CLOUD_*_MAX_WORDS`), needs internet |
| Local Qwen (the local default) | `models/llm/Qwen3-4B-Instruct-2507-Q4_0.gguf` in llama-server | offline, ~10 s to first word, short answers |
| Local LFM | `models/llm/LFM3-Omni-2B-Q4_0.gguf` | offline, ~1 s, weaker; set `LOCAL_BRAIN = "lfm"` to make the button use it |

On the cloud brain no llama-server runs at all, so the whole Pi is free for listening, speaking and
driving (startup takes seconds, not minutes). If the internet drops mid-conversation it says so and
switches to the local brain by itself (`CLAUDE_FALLBACK_TO_LOCAL`). Models, effort and limits:
`CLAUDE_*` in `rover/config.py`. `logs/rover.log` shows the time to the first word for every reply.

The local brain is one llama-server (port 8082, 3 cached slots) doing everything.

Get LFM3 Omni 2B (1 GB; needs llama.cpp v0.8.0 or newer):
```bash
curl -fL -o models/llm/LFM3-Omni-2B-Q4_0.gguf \
  https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF/resolve/main/LFM3-Omni-2B-Q4_0.gguf
```
Brains are listed in `BRAINS` in `rover/config.py`; one that isn't downloaded is simply skipped.

### LLM tools
| tool | what the model gets back |
|---|---|
| `move(direction, distance_m, speed)` | waits until done → `moved forward about 0.35 m; stopped early: obstacle 9 cm straight ahead; sensors now: ...` |
| `turn(direction, degrees)` | waits until done → `turned left about 90 degrees; finished; sensors now: ...` |
| `stop()` | stops immediately |
| `read_sensors()` | every sensor's distance + `can_move_forward/backward` with free room |
| `set_mode(mode, topic)` | switch to debating the user / back |
| `start_robot_debate(topic, my_side)` | only when the other robot is configured |

Every user message also carries a `[sensors: ahead 85 cm, front left clear, ...]` note, so the
model always knows its surroundings. Moves stop when anything in the direction of travel is
closer than **10 cm** (`OBSTACLE_STOP_CM`). With `FULL_POWER = True` (the default) the motors
always get 100% duty, so there is no slow-down inside 35 cm (`SLOW_ZONE_CM`); set it False to get it back.
Which sensors guard which motion is worked out from `ULTRASONIC_ANGLES`, so the same code runs
both rovers' front + rear sensors (and would handle extra angled ones too).

## Two rovers debating (Lyra and Nova)
Both rovers run this same code; each has its own `rover/local_config.py` (name, motor pins,
sensors, the other robot's address). See `rover/local_config.example.py`.
They send each other their exact words directly over **Bluetooth** (RFCOMM channel 22, Pi to Pi,
no Wi-Fi needed), and still speak out loud for the audience. Every message carries the shared `LINK_KEY`.

Bluetooth setup (once):
1. On each Pi run `bluetoothctl show`. The `Controller` line is its address. Put the *other* Pi's
   address in `PEER_BT_MAC` in `rover/local_config.py` (Lyra: `2C:CF:67:DA:25:71`).
2. Pair them. On Lyra: `bluetoothctl discoverable on`. On Nova:
   `bluetoothctl --timeout 15 scan on`, then `bluetoothctl pair <Lyra MAC>` and `bluetoothctl trust <Lyra MAC>`.
   On Lyra: `bluetoothctl trust <Nova MAC>`. Accept the pairing prompt on both screens if one appears.
3. Restart both rovers and say "Lyra, are you connected to Nova?". It says "over Bluetooth" when it works.

The link stays connected the whole time: each robot connects as soon as it starts, pings the other
every 5 s (`LINK_KEEPALIVE_S`), and reconnects by itself if the other robot is switched off or goes out
of range (retrying every 2 s, slowing to every 30 s). `logs/rover.log` shows "[link] connected to Nova"
or "no Bluetooth link to Nova" whenever that changes.

The same Bluetooth radio also drives the speaker/mic. The debate messages are tiny, so the audio
isn't affected. Keep the Pis within ~10 m.

Speech-recognition slips of the names ("Noha", "Nohva", "Novah", "Noah"...) are in `MISHEARD_NAMES` in `rover/config.py`.

One talks at a time: while one is speaking, the other is already writing its answer, and starts talking as soon as the first one finishes.

Start one:
- by voice: "Lyra, start pair debate" (also "robot debate", "debate each other", or
  "Lyra, debate Nova about whether homework should be banned"; add "you argue against" to swap
  sides). It asks for / repeats the topic and starts only after you say **yes**, or
- from a terminal on either robot: `.venv/bin/python -m tools.debate "Homework should be banned"`
  (`--side against`, `--stop`).

Each robot gets 3 turns (opening, rebuttal, closing). The host announces the topic and wraps up.
Stop it: say "stop the debate", tap the screen, or `tools.debate --stop`.

## Modules
| file | what |
|---|---|
| `rover/main.py` | wires everything together, boot sequence |
| `rover/agent.py` | brain: prompts, tools, routing, wake word, turn-taking |
| `rover/robot_debate.py` | robot vs robot debate (turn order, sides, timing) |
| `rover/link.py` | robot-to-robot messages over Bluetooth (RFCOMM) |
| `rover/local_config.py` | this robot's own settings (name, pins, sensors, peer) |
| `rover/commands.py` | deterministic driving-command parser |
| `rover/llm.py` | brains (cloud / local), llama-server launcher + streaming client |
| `rover/llm_claude.py` | cloud brain: Claude (Vercel AI Gateway or direct) with the same interface |
| `rover/stt.py` | always-on listener (VAD + Parakeet) |
| `rover/tts.py` | streaming voice (Piper locally) + mouth envelope |
| `rover/tts_cloud.py` | cloud voice on the cloud brain: ElevenLabs Flash v2.5 via the AI Gateway (Lyra: Bella, Nova: Roger; `TTS_CLOUD_*` in config.py) |
| `rover/face_rl.py` | animated face (raylib, GPU): expressions + lip sync |
| `rover/face.py` | simple fallback face (pygame) |
| `rover/audio.py` | keeps the Bluetooth speaker/mic connected |
| `rover/motion.py` | timed autonomous moves with obstacle guards |
| `rover/sensors.py` | HC-SR04 array (any number), sequential pings via lgpio alerts |
| `rover/drive.py` | L298N skid-steer drivetrain |
| `rover/teleop.py` | manual keyboard / gamepad driving |

## Tools
```bash
python3 -m rover.teleop                 # manual driving (Phase 0)
python3 -m tools.motor_test             # wheels off the ground: direction check
.venv/bin/python -m rover.sensors       # live ultrasonic readout
.venv/bin/python -m tools.mic_test      # record 5 s + transcribe
.venv/bin/python -m tools.stt_check     # mic accuracy (word error rate)
.venv/bin/python -m tools.sensor_test read   # sensor check; `drive` = drive slowly until 10 cm
.venv/bin/python -m tools.debate "topic"  # start a robot debate
.venv/bin/python -m tools.listen        # live transcription
.venv/bin/python -m rover.commands      # command-parser self-test
.venv/bin/python -m tools.cloud_check   # cloud brain: key works? time to the first word
```

## To calibrate once the rover is assembled
- `METRES_PER_SEC_AT_FULL`, `DEGREES_PER_SEC_AT_FULL` in `rover/config.py` (time 1 s at full speed).
- `MIN_DUTY` (lowest duty where wheels still turn).
- `OBSTACLE_STOP_CM` (10 cm) / `SLOW_ZONE_CM`. Check the robot body doesn't echo into the sensors.

## Motors ticking ("ti ti ti") while the app runs: use hardware PWM
Software PWM is timed by the CPU, so when the language/speech models keep the Pi busy the motor
pulses jitter. The Pi 5's own PWM hardware keeps perfect time. On each robot, once:
```bash
echo 'dtoverlay=pwm-2chan,pin=12,func=4,pin2=13,func2=4' | sudo tee -a /boot/firmware/config.txt
sudo reboot
pinctrl get 12; pinctrl get 13     # both should now say PWM0_CHAN0 / PWM0_CHAN1
ls /sys/class/pwm/                 # the PWM chips the code can use
```
`logs/rover.log` then says `[motors] GPIO12: hardware PWM (...)`. Without the overlay it says
`software PWM (reason)` and keeps working as before. Settings: `HARDWARE_PWM`, `HW_PWM_CHIP`
in `rover/config.py`; set `HW_PWM_CHIP` only if the log says several chips were found.
