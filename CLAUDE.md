# Rover: notes for Claude Code

This repo runs on two Raspberry Pi 5 robots, **Lyra** and **Nova** (same code, each with its own
`rover/local_config.py`). The owner usually runs Claude Code on a Pi and asks it to update the robot.
`README.md` explains how everything works; `rover/config.py` holds every setting.

## "Pull the latest changes" / "update the rover"
Do the whole job, not just `git pull`:

1. Run `./update_rover.sh`. It stops the rover, runs `git pull --ff-only`, installs
   `requirements.txt` into `.venv`, checks this robot's settings and mics, tests the cloud brain
   (`tools/cloud_check.py`), restarts the rover in the background and waits until it reports ready.
   `./update_rover.sh --no-start` skips the restart.
2. Read its output and fix what it flags:
   - **`git pull` failed:** run `git status`. Never discard the owner's local changes without asking.
     `rover/local_config.py` is not in git, so it is never the cause.
   - **Gateway key MISSING:** the cloud brain uses the Vercel AI Gateway. Ask the owner for their
     `AI_GATEWAY_API_KEY` and add the line `AI_GATEWAY_API_KEY = "<key>"` to `rover/local_config.py`.
     Never commit it, print it or put it anywhere else. Then run `./update_rover.sh` again.
   - **`rover/local_config.py` missing:** copy `rover/local_config.example.py` (it is set up as Nova);
     ask the owner which robot this is, and for Lyra fix the name, voice, peer and motor pins
     (Lyra's pins are the defaults in `rover/config.py`).
   - **No separate mic:** the rover listens through a separate (USB) mic, and the Bluetooth speaker is
     only for sound (`BT_SPEAKER_MIC = False`, so it stays in music mode). Ask the owner to plug the
     mic in. If there are several mics, set the right one with `pactl set-default-source <name>`
     (names from `pactl list sources short`, never a `bluez_input...` or `.monitor` one), or put
     `MIC_SOURCE = "<name>"` in `rover/local_config.py`.
   - **Cloud brain not working:** the rover still runs on the local brain (Qwen). The error printed by
     `.venv/bin/python -m tools.cloud_check` says why: no internet, a wrong key, or a model the
     gateway doesn't serve (check the model IDs, which the gateway calls `anthropic/claude-haiku-5.5`).
3. Tell the owner in plain words what changed, the **first word** times from the cloud check, which
   brain the rover started on, and anything they still need to do.

## Running / stopping
- `./start_rover.sh` (fullscreen face, needs the desktop session; fine to launch from SSH, it attaches
  to the display), `./stop_rover.sh`. Logs: `logs/rover.log` (one line per reply with
  "first word ...s"), `logs/llm.log` (local model server).
- To start it in the background from a terminal: `setsid nohup ./start_rover.sh >/dev/null 2>&1 < /dev/null &`.
- Don't run two copies: `start_rover.sh` refuses if one is already running.

## Brains (cloud / local)
- Default: **Cloud**, which is Claude through the Vercel AI Gateway (`CLOUD_PROVIDER = "vercel"`):
  `CLAUDE_MODEL_CHAT` (Haiku 5.5) for chat and driving, `CLAUDE_MODEL_DEBATE` (Sonnet 5.5) for debates.
  Code: `rover/llm_claude.py` (same interface as the local `rover/llm.py` ChatClient).
- The BRAIN button on the face, the B key or "switch your brain" toggles Cloud and `LOCAL_BRAIN` (Qwen).
  A switch lasts until the next restart: every start tries the cloud (`BRAIN`) first and falls back to the local brain only if the cloud can't be reached.
- On the cloud brain, chat replies are one to-the-point sentence, two at most (the prompt asks;
  `CLOUD_CHAT_MAX_WORDS` stops it at a sentence end); on the local brain one or two short sentences.
- Debate turns (with a person or the other robot, either brain) are ONE short sentence: the prompt asks for
  at most `ROBOT_DEBATE_WORDS` (20) words and `DEBATE_TURN_MAX_WORDS` (25) is a hard cut at a comma or word.
- Robot debate over Bluetooth: a robot that hears nothing for `PROBE_AFTER_S` asks the other one for its
  state ("status"), picks up a lost turn/"spoken" message from the answer, and stops when the other one has
  left (`rover/robot_debate.py`). The other robot's words heard through the mic never count as commands.
- Voice: on the cloud brain the robot speaks with a cloud voice (`rover/tts_cloud.py`: ElevenLabs Flash v2.5
  through the AI Gateway, same key; Lyra = Bella, Nova = Roger, `TTS_CLOUD_*` in config.py). A sentence the cloud
  voice can't deliver within `TTS_CLOUD_TIMEOUT_S` is spoken by Piper and the cloud voice rests 60 s
  (`[tts] cloud voice failed` in the log). On the local brain it's always Piper.
- Choppy or broken speech: `logs/rover.log` shows `[audio] speaker -> call mode` / `-> music mode`
  (a switch while it talks breaks the audio: check the USB mic) and `[tts] speaker stream reopened`
  (a gap between sentences).

## Code conventions
- Comments explain *why*, in plain words. Every tunable lives in `rover/config.py` with a comment;
  per-robot overrides go in `rover/local_config.py`.
- Test what you can without hardware: `python -m rover.commands` (parser self-test),
  `python -m tools.cloud_check`, `python -m py_compile rover/*.py`.
