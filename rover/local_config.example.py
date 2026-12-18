"""Per-robot settings. Copy to rover/local_config.py on each robot and edit.
Anything in rover/config.py can be overridden here; everything else is shared code.

Below: Nova. Pins match the defaults in config.py except that Nova's motors are on the
"usual" outputs (left motors on OUT1/OUT2, right motors on OUT3/OUT4).
"""

ROBOT_NAME = "Nova"                  # its name is also its wake word ("Nova, what's...")
AI_GATEWAY_API_KEY = "..."           # cloud brain (Claude via the Vercel AI Gateway); this file is not in git
LINK_KEY = "pick-any-secret"         # same on both robots

# its own voice, so the audience can tell the two robots apart: Nova is male, Lyra keeps the
# default female lessac voice
TTS_VOICE = "models/piper/en_US-hfc_male-medium.onnx"
# on the cloud brain it speaks with a cloud voice instead, picked by name (Nova: Roger, male);
# to try another ElevenLabs voice, set its voice id:  TTS_CLOUD_VOICE = "..."

# the other robot
PEER_NAME = "Lyra"
PEER_BT_MAC = "2C:CF:67:DA:25:71"    # Lyra's Bluetooth address (`bluetoothctl show` on Lyra)

# --- motors (L298N, BCM pin numbers) -- set to this robot's wiring
LEFT_IN1, LEFT_IN2, LEFT_EN = 23, 24, 12      # pins 16, 18, 32 -> IN1, IN2, ENA (OUT1/OUT2)
RIGHT_IN3, RIGHT_IN4, RIGHT_EN = 16, 21, 13   # pins 36, 40, 33 -> IN3, IN4, ENB (OUT3/OUT4)
LEFT_INVERTED, RIGHT_INVERTED = True, True
MIN_DUTY = 0.35
METRES_PER_SEC_AT_FULL = 0.5         # calibrate: drive 1 s at full speed, measure
DEGREES_PER_SEC_AT_FULL = 180.0      # calibrate: spin 1 s at full speed, measure

# --- only two ultrasonic sensors: (trigger, echo)
ULTRASONIC = {"front": (5, 6), "rear": (20, 19)}
ULTRASONIC_ANGLES = {"front": 0, "rear": 180}

# Bluetooth speaker of this robot (None = PipeWire default device)
BT_AUDIO_MAC = None
