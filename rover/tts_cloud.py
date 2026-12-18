"""Cloud voice: a natural-sounding voice for the cloud brain, through the Vercel AI Gateway
(the same key and account as the cloud brain).

ElevenLabs Flash v2.5 by default: of the gateway's speech models it was the fastest (measured
2026-12-18, warm connection: ~0.8 s for a short phrase, ~1.3 s for a 15-word sentence; OpenAI
tts-1 took ~2.3 s, Microsoft MAI-Voice-2.1 Flash ~1.7 s, Inworld TTS-2 Flash ~1.5-2.6 s).
A reply's first piece is usually cut at a comma, so the first words come about a second after
the text; the next sentence renders while the current one plays.

Each sentence is one REST call that returns a whole WAV clip. If a call fails or is slow, that
sentence is spoken by Piper instead and the cloud voice rests for a minute, so a bad connection
never leaves the robot silent. Costs ~$0.04 per 1,000 characters (~$0.004 for a 100-character reply).
"""

import base64
import io
import threading
import time
import wave

import numpy as np

from . import config

PATH = "/v4/ai/speech-model"
# ElevenLabs voice ids (the gateway's own docs use these two): Bella, warm female; Roger, relaxed male
VOICES = {"lyra": "hpp4J3VqNfWAUOO0d1Us", "nova": "CwhRBWXzGAHq8TQ4Fs17"}
REST_AFTER_FAIL_S = 60


def default_voice():
    return getattr(config, "TTS_CLOUD_VOICE", None) or VOICES.get(config.ROBOT_NAME.lower(), VOICES["lyra"])


def resample(x, src, dst):
    """float32 mono audio from src Hz to dst Hz (the speaker stream's rate)."""
    if src == dst or not len(x):
        return x
    if src % dst == 0:                      # 44100 -> 22050: average each pair (also filters)
        k = src // dst
        n = len(x) // k
        return x[: n * k].reshape(n, k).mean(axis=1)
    if src > dst:                           # other downsampling: smooth first, so it doesn't alias
        k = max(1, round(src / dst))
        x = np.convolve(x, np.ones(k) / k, mode="same")
    n = int(len(x) * dst / src)
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


class CloudVoice:
    def __init__(self, rate, log=print):
        self.rate = rate                    # clips come back at this rate (the open stream's)
        self.log = log
        self.voice = default_voice()
        self.model = getattr(config, "TTS_CLOUD_MODEL", "elevenlabs/eleven-flash-v2.5")
        self._session = None
        self._lock = threading.Lock()
        self._rest_until = 0.0
        self._warmed = 0.0

    def _key(self):
        if getattr(config, "CLOUD_PROVIDER", "anthropic") != "vercel":
            return None                     # the cloud voice goes through the gateway only
        from .llm_claude import gateway_key
        return gateway_key()

    def ready(self):
        return time.monotonic() >= self._rest_until and bool(self._key())

    def _sess(self):
        with self._lock:
            if self._session is None:
                import requests
                self._session = requests.Session()
            return self._session

    def warm(self):
        """Open the HTTPS connection before it's needed (free: the public model list), at most
        every 20 s, so the first sentence doesn't wait for a TLS handshake."""
        now = time.monotonic()
        if now - self._warmed < 20 or not self.ready():
            return
        self._warmed = now

        def run():
            try:
                self._sess().head(config.AI_GATEWAY_URL.rstrip("/") + "/v1/models", timeout=3)
            except Exception:
                pass
        threading.Thread(target=run, name="tts-cloud-warm", daemon=True).start()

    def render(self, text):
        """text -> float32 mono samples at self.rate, or None (caller speaks it with Piper)."""
        key = self._key()
        if not key or time.monotonic() < self._rest_until:
            return None
        body = {"text": text, "voice": self.voice, "outputFormat": "wav"}
        speed = getattr(config, "TTS_CLOUD_SPEED", 1.0)
        if speed != 1.0:
            body["speed"] = speed
        headers = {"Authorization": "Bearer " + key, "ai-gateway-protocol-version": "0.0.1",
                   "ai-speech-model-specification-version": "4", "ai-model-id": self.model,
                   "Content-Type": "application/json"}
        t = time.monotonic()
        try:
            r = self._sess().post(config.AI_GATEWAY_URL.rstrip("/") + PATH, json=body, headers=headers,
                                  timeout=(3, getattr(config, "TTS_CLOUD_TIMEOUT_S", 4.0)))
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
            w = wave.open(io.BytesIO(base64.b64decode(r.json()["audio"])))
            if w.getsampwidth() != 2:
                raise RuntimeError(f"unexpected sample width {w.getsampwidth()}")
            x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
            if w.getnchannels() > 1:
                x = x.reshape(-1, w.getnchannels()).mean(axis=1)
            self._warmed = time.monotonic()
            return resample(x, w.getframerate(), self.rate)
        except Exception as e:
            self._rest_until = time.monotonic() + REST_AFTER_FAIL_S
            self.log(f"[tts] cloud voice failed after {time.monotonic() - t:.1f}s ({type(e).__name__}: "
                     f"{str(e)[:160]}); using Piper for {REST_AFTER_FAIL_S}s")
            return None
