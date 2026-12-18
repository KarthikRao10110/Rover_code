#!/usr/bin/env bash
# Update this rover to the latest code and get it running again (safe to run any time):
#   stop -> git pull -> install Python packages -> check the setup -> test the cloud brain -> start
#   ./update_rover.sh             everything
#   ./update_rover.sh --no-start  update + checks, but don't start the rover afterwards
# Never prints the API key. Exit code 0 = updated and (unless --no-start) started.
set -u
cd "$(dirname "$(readlink -f "$0")")"
START=1
[ "${1:-}" = "--no-start" ] && START=0

step() { printf '\n=== %s\n' "$*"; }
warn() { printf 'WARNING: %s\n' "$*"; WARNINGS=$((WARNINGS + 1)); }
WARNINGS=0

step "stopping the rover"
./stop_rover.sh

step "pulling the latest code"
if ! git pull --ff-only; then
  echo "git pull failed (local changes or a diverged branch?). Fix that first: git status"
  exit 1
fi

step "installing Python packages"
if [ ! -x .venv/bin/python ]; then
  python3 -m venv --system-site-packages .venv
fi
.venv/bin/pip install -q -r requirements.txt || { echo "pip install failed"; exit 1; }

step "checking this robot's settings (rover/local_config.py)"
if [ ! -f rover/local_config.py ]; then
  warn "rover/local_config.py is missing: copy rover/local_config.example.py and edit it (name, pins, peer)"
fi
.venv/bin/python - <<'EOF'
import os
from rover import config
from rover.llm import CHOICE_FILE
from rover.llm_claude import gateway_key
print(f"robot name:     {config.ROBOT_NAME}")
print(f"default brain:  {config.BRAIN} (local brain for the switch: {config.LOCAL_BRAIN})")
try:
    saved = open(CHOICE_FILE).read().strip()
except OSError:
    saved = ""
if saved and saved != config.BRAIN:
    print(f"saved choice:   {saved} -> it starts on that, not {config.BRAIN}. To go back: say "
          f"\"use your cloud brain\", tap BRAIN, or delete {os.path.relpath(CHOICE_FILE)}")
print(f"cloud provider: {config.CLOUD_PROVIDER}")
if config.CLOUD_PROVIDER == "vercel":
    ok = bool(gateway_key())
    print(f"gateway key:    {'set' if ok else 'MISSING (or still the ... placeholder) -> put the real key in AI_GATEWAY_API_KEY in rover/local_config.py'}")
else:
    ok = bool(config.ANTHROPIC_API_KEY or os.environ.get("ANTHROPIC_API_KEY"))
    print(f"anthropic key:  {'set' if ok else 'MISSING (or use ant auth login)'}")
print(f"speaker mic:    {'used (call mode)' if config.BT_SPEAKER_MIC else 'not used: speaker stays in music mode'}")
print(f"mic setting:    {config.MIC_SOURCE or 'system default'}")
EOF

step "microphones (the rover must NOT use the Bluetooth speaker's mic: bluez_input...)"
DEFAULT_SRC=$(pactl get-default-source 2>/dev/null || true)
echo "system default mic: ${DEFAULT_SRC:-none}"
pactl list sources short 2>/dev/null | grep -v '\.monitor' || echo "(pactl not available)"
if ! pactl list sources short 2>/dev/null | grep -v '\.monitor' | grep -vq 'bluez_input'; then
  warn "no separate mic found: plug in the USB mic (the speaker's own mic is not used)"
elif [ -n "$DEFAULT_SRC" ] && [[ "$DEFAULT_SRC" == bluez_input* ]]; then
  echo "(the default is the speaker's mic; the rover picks the separate mic itself)"
fi

step "testing the cloud brain"
if ! .venv/bin/python -m tools.cloud_check -n 2; then
  warn "the cloud brain isn't working: the rover will start on the local brain"
fi

if [ "$START" = 1 ]; then
  step "starting the rover"
  mkdir -p logs && touch logs/rover.log
  BEFORE=$(wc -l < logs/rover.log)          # only look at this run's log lines
  setsid nohup ./start_rover.sh >/dev/null 2>&1 < /dev/null &
  STARTED=0
  for _ in $(seq 1 90); do                   # cloud: seconds; local brain: up to ~3 min
    sleep 2
    NEW=$(tail -n +"$((BEFORE + 1))" logs/rover.log)
    if grep -q "ready  (motors" <<<"$NEW"; then STARTED=1; break; fi
    if grep -q "FAILED" <<<"$NEW"; then break; fi
  done
  tail -n +"$((BEFORE + 1))" logs/rover.log | grep -E "\[brain\]|ready  \(|\[audio\] mic|FAILED" | tail -n 6
  [ "$STARTED" = 1 ] && echo "rover is running" || warn "rover didn't report ready: see logs/rover.log"
fi

step "done ($WARNINGS warning(s))"
exit 0
