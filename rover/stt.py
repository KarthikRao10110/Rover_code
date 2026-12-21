"""Always-on listening: mic -> Silero VAD -> Parakeet -> text callback.

    from rover.stt import Listener
    for text in Listener().utterances():
        print(text)
"""

import os
import queue
import select
import subprocess
import threading
import time
from dataclasses import dataclass

import numpy as np
import sherpa_onnx

RATE = 16000
WINDOW = 512  # Silero VAD frame size at 16 kHz (32 ms)
PREROLL_S = 0.4   # VAD fires ~0.25-0.3 s into speech: add this much audio before each phrase
POSTROLL_S = 0.2  # ...and a little after, so trailing soft sounds aren't clipped
RING_S = 70       # seconds of recent audio kept for that
MUTED_LEAD_S = 0.6  # audio kept from just before the mic unmutes: someone who starts talking the
                    # moment the robot stops (before listening resumes) keeps their first words
EARLY_START_S = 1.0 # a phrase the VAD starts this soon after unmuting gets all of that audio
                    # (right after a reset the VAD took ~0.6 s to notice speech already going on)
PAD_S = 0.3         # silence put around a phrase that starts mid-word (no quiet lead-in): Parakeet
                    # returned NOTHING for one (tested 2026-12-19). Phrases that already start
                    # quietly are left alone: padding those changed some words for the worse.
MODELS = "models"


class StopOnlyText(str):
    """Last few seconds heard while the robot talks or thinks. The agent acts on it only if it is
    "<name>, stop" (the robot's own name is required, so its own voice or the other robot can't stop it)."""
    tail = True
    stop_only = True


class TailText(str):
    """Transcript of only the last few seconds of a phrase that was too long to transcribe while
    busy. The agent uses it only to catch "Lyra, stop" said at the end."""
    tail = True


@dataclass
class ListenerConfig:
    mic_target: object = None        # PipeWire source name, a function returning one, or None = default
    vad_threshold: float = 0.5       # speech probability threshold (raise in noisy rooms)
    min_silence: float = 0.9         # seconds of silence that ends a phrase (agent joins unfinished ones)
    min_speech: float = 0.25         # ignore blips shorter than this
    max_speech: float = 45.0         # force a cut on very long monologues
    min_rms: float = 0.004           # drop near-silent segments (VAD false triggers)
    threads: int = 4
    silent_timeout: float = 3.0      # no data at all from the mic for this long -> error
    save_dir: str | None = None      # keep the last few phrases as WAV files (diagnostics)
    save_keep: int = 30
    gate_db: float = 0.0             # background-voice gate: this much quieter than the speaker = silence (0 = off)
    gate_fade_db_s: float = 1.0      # the speaker's reference level fades this fast (per second of listening)


def level_db(x):
    return 20.0 * np.log10(float(np.sqrt(np.mean(x * x))) + 1e-6)


def phrase_level_db(seg):
    """How loud a phrase is: the 80th percentile of its 32 ms frame levels, so pauses between
    words and one loud bang don't count."""
    n = len(seg) // WINDOW
    if n == 0:
        return level_db(seg)
    frames = seg[: n * WINDOW].reshape(n, WINDOW)
    return float(np.percentile(20.0 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-6), 80))


def trim_quiet_end(seg, floor_db, keep_s=0.3):
    """Cut the end of a phrase that is quieter than floor_db (other voices after the speaker
    stopped), keeping keep_s of margin so soft last sounds survive. The start is left alone:
    the recognizer does better with the quiet lead-in."""
    n = len(seg) // WINDOW
    if n == 0:
        return seg
    frames = seg[: n * WINDOW].reshape(n, WINDOW)
    loud = np.flatnonzero(20.0 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-6) >= floor_db)
    if len(loud) == 0:
        return seg
    keep = int(keep_s * RATE)
    return seg[: min(len(seg), (loud[-1] + 1) * WINDOW + keep)]


def make_recognizer(threads=4):
    d = f"{MODELS}/parakeet-tdt-0.6b-v2"
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=f"{d}/encoder.int8.onnx", decoder=f"{d}/decoder.int8.onnx",
        joiner=f"{d}/joiner.int8.onnx", tokens=f"{d}/tokens.txt",
        num_threads=threads, model_type="nemo_transducer")


def make_vad(cfg: ListenerConfig):
    c = sherpa_onnx.VadModelConfig()
    c.silero_vad.model = f"{MODELS}/silero_vad.onnx"
    c.silero_vad.threshold = cfg.vad_threshold
    c.silero_vad.min_silence_duration = cfg.min_silence
    c.silero_vad.min_speech_duration = cfg.min_speech
    c.silero_vad.max_speech_duration = cfg.max_speech
    c.silero_vad.window_size = WINDOW
    c.sample_rate = RATE
    c.num_threads = 1
    return sherpa_onnx.VoiceActivityDetector(c, buffer_size_in_seconds=60)


# The Pico speaker's mic gates a quiet room to exact zeros, so a few seconds of digital silence
# is normal there; only a much longer stretch means the speaker is stuck in music mode.
ZERO_EXTRA_S = 12.0


def mic_chunks(target=None, silent_timeout=3.0, paused=None, grace=4.0):
    """Yield float32 mono 16 kHz chunks of WINDOW samples from PipeWire.

    While paused() is True the recording is CLOSED (so a Bluetooth speaker can stay in music
    mode) and None is yielded every ~50 ms; it reopens when paused() turns False.
    Raises RuntimeError if the mic delivers no data for silent_timeout seconds
    (e.g. Bluetooth dropped: PipeWire then falls back to a source that never sends audio).
    Right after (re)opening, `grace` extra seconds are allowed (Bluetooth profile switch)."""
    cmd = ["pw-record", "--rate", str(RATE), "--channels", "1",
           "--format", "s16", "--raw", "--latency", "32ms"]
    if target:
        cmd += ["--target", target]
    cmd.append("-")
    nbytes = WINDOW * 2
    p = None

    def close():
        nonlocal p
        if p:
            p.terminate()
            try:
                p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                p.kill()
            p = None

    try:
        while True:
            if paused and paused():
                close()
                time.sleep(0.05)
                yield None
                continue
            if p is None:
                p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                deadline = time.monotonic() + silent_timeout + grace
                live_by = time.monotonic() + silent_timeout + grace   # real (non-zero) audio by then
            fd = p.stdout.fileno()
            buf = b""
            while len(buf) < nbytes:
                if paused and paused():
                    break
                ready, _, _ = select.select([fd], [], [], 0.1)
                if not ready:
                    if time.monotonic() > deadline:
                        raise RuntimeError(f"no audio from microphone for {silent_timeout:.0f} s")
                    continue
                chunk = os.read(fd, nbytes - len(buf))
                if not chunk:
                    raise RuntimeError("microphone stream ended (device disconnected?)")
                buf += chunk
                deadline = time.monotonic() + silent_timeout
            if len(buf) < nbytes:
                continue                          # paused mid-read: drop the partial chunk
            if buf.count(0) != len(buf):
                live_by = time.monotonic() + silent_timeout   # a real mic always has a little noise
            elif time.monotonic() > live_by + ZERO_EXTRA_S:
                raise RuntimeError(f"microphone sends only silence for {silent_timeout + ZERO_EXTRA_S:.0f} s "
                                   "(Bluetooth speaker stuck in music mode?)")
            yield np.frombuffer(buf, dtype=np.int16).astype(np.float32) / 32768.0
    finally:
        close()


class Listener:
    """on_partial(text): optional callback with the live transcript of the phrase still being spoken."""

    def __init__(self, cfg: ListenerConfig | None = None, recognizer=None, partial_every=0.8):
        self.cfg = cfg or ListenerConfig()
        self.recognizer = recognizer or make_recognizer(self.cfg.threads)
        self.vad = make_vad(self.cfg)
        self.muted = False          # half-duplex fallback: drop audio while True
        self.close_when_muted = False  # True: close the recording while muted (BT music mode)
        self.last_stats = {}
        self.level = 0.0            # live mic loudness (RMS) for the face
        self.last_audio = 0.0       # monotonic time of the last real mic chunk (mic really open)
        self.partial_every = partial_every
        self.on_partial = None
        self.on_dropped = None      # on_dropped(reason): a phrase was heard but produced no text
        self.partials_enabled = lambda: True   # e.g. off while the LLM is busy (CPU)
        self.max_phrase_s = lambda: None       # skip (don't transcribe) phrases longer than this
        self.hold = lambda: False              # True = ignore the mic for now (robot is thinking)
        self.wrap_chunks = None                # e.g. PhoneMic.wrap: swaps in another source's audio
        self._gate_reset = False
        # While muted/held, still listen for "<name>, stop": every stop_every seconds the last
        # stop_window seconds are transcribed and handed to on_stop_text (a StopOnlyText).
        self.stop_only = lambda: False
        self.on_stop_text = None
        self.stop_every, self.stop_window = 0.8, 2.5
        self._stop_q = queue.Queue(maxsize=1)
        self._stop_quiet_until = 0.0
        threading.Thread(target=self._stop_worker, name="stt-stop", daemon=True).start()
        self._asr_lock = threading.Lock()
        self._partial_q = queue.Queue(maxsize=1)
        threading.Thread(target=self._partial_worker, name="stt-partial", daemon=True).start()

    def transcribe(self, samples):
        with self._asr_lock:
            s = self.recognizer.create_stream()
            head = samples[: int(0.1 * RATE)]
            if len(samples) > RATE and level_db(head) > phrase_level_db(samples) - 6.0:
                pad = np.zeros(int(PAD_S * RATE), dtype=np.float32)
                samples = np.concatenate([pad, samples, pad])
            s.accept_waveform(RATE, samples)
            self.recognizer.decode_stream(s)
            return s.result.text.strip()

    def _partial_worker(self):
        while True:
            gen, samples = self._partial_q.get()
            text = self.transcribe(samples)
            if gen == self._phrase_gen and self.on_partial and text:
                self.on_partial(text)

    def _stop_worker(self):
        while True:
            samples = self._stop_q.get()
            if time.monotonic() < self._stop_quiet_until:
                continue
            text = self.transcribe(samples)
            if text and self.on_stop_text and time.monotonic() >= self._stop_quiet_until:
                if self.on_stop_text(StopOnlyText(text)):
                    self._stop_quiet_until = time.monotonic() + 2.0   # acted: don't fire twice

    def utterances(self, chunks=None):
        """Yield one transcript per spoken phrase. `chunks` defaults to the live mic."""
        chunks = chunks if chunks is not None else mic_chunks(
            self.cfg.mic_target() if callable(self.cfg.mic_target) else self.cfg.mic_target,
            self.cfg.silent_timeout,
            paused=lambda: self.muted and self.close_when_muted)
        if self.wrap_chunks:
            chunks = self.wrap_chunks(chunks)
        self._phrase_gen = 0
        preroll, live, in_speech, since_partial = [], [], False, 0.0
        ring = np.zeros(RING_S * RATE, dtype=np.float32)   # circular buffer of fed audio
        fed = 0                                             # samples fed to the VAD so far
        dt = WINDOW / RATE
        # Background-voice gate. ref_db = how loud the person talking to the robot was (their last
        # phrase, fading slowly); smooth_db = this moment's level (~0.1 s average); phrase_peak =
        # loudest moment of the phrase going on now. When the audio stays far below that for
        # min_silence, the phrase is ended right there (VAD flush), even if others keep talking.
        # The VAD itself always gets the real audio: feeding it silence instead reset its state and
        # made it miss the speaker's next words.
        gate = self.cfg.gate_db
        ref_db, smooth_db, phrase_peak, quiet_s = -120.0, -120.0, -120.0, 0.0
        # While muted (robot talking / thinking) the USB mic keeps recording: the last
        # MUTED_LEAD_S of it is kept and put in front of the ring when listening resumes, so a
        # phrase the VAD starts right away can include words said just before.
        held, held_n = [], int(MUTED_LEAD_S / dt)
        stop_buf, stop_since = [], 0.0          # rolling audio for the "<name>, stop" watcher
        vad_base = 0                                        # ring index of the VAD's sample 0
        for chunk in chunks:
            if chunk is None:                   # recording closed while muted
                self.level = 0.0
                self.vad.reset()
                fed = vad_base = 0
                held = []                       # (recording was closed: nothing to carry over)
                continue
            self.last_audio = time.monotonic()
            if self._gate_reset:                # mic changed (phone <-> USB): its loudness differs
                self._gate_reset = False
                ref_db, phrase_peak, quiet_s = -120.0, -120.0, 0.0
            if self.muted or self.hold():       # not listening now: no VAD, no transcription (CPU)
                if self.stop_only():            # ...except a check for "<name>, stop" now and then
                    stop_buf = (stop_buf + [chunk])[-max(1, int(self.stop_window / dt)):]
                    stop_since += dt
                    if stop_since >= self.stop_every:
                        stop_since = 0.0
                        win = np.concatenate(stop_buf)
                        if float(np.sqrt(np.mean(win**2))) >= self.cfg.min_rms:
                            try:
                                self._stop_q.put_nowait(win)
                            except queue.Full:
                                pass            # previous check still decoding
                else:
                    stop_buf, stop_since = [], 0.0
                self.level = 0.0
                self.vad.reset()
                fed, in_speech, preroll, vad_base = 0, False, [], 0
                phrase_peak, quiet_s = -120.0, 0.0
                held = (held + [chunk])[-held_n:]
                continue
            stop_buf, stop_since = [], 0.0
            if held:                            # just unmuted: the held audio goes first
                lead = np.concatenate(held)
                ring[: len(lead)] = lead
                fed = vad_base = len(lead)
                preroll, held = held[-10:], []
            self.level = float(np.sqrt(np.mean(chunk**2)))
            self.vad.accept_waveform(chunk)
            if gate:
                smooth_db = 0.7 * smooth_db + 0.3 * level_db(chunk)
                ref_db -= self.cfg.gate_fade_db_s * dt
                if self.vad.is_speech_detected():
                    phrase_peak = max(phrase_peak, smooth_db)
                    floor = max(ref_db, phrase_peak - 3.0) - gate   # peak - 3 dB ~ a phrase's typical level
                    quiet_s = quiet_s + dt if smooth_db < floor else 0.0
                    if quiet_s >= self.cfg.min_silence:
                        self.vad.flush()          # the speaker has stopped: end the phrase now
                        quiet_s = 0.0
                else:
                    quiet_s = 0.0
            pos = fed % len(ring)
            ring[pos:pos + len(chunk)] = chunk[: len(ring) - pos]
            if pos + len(chunk) > len(ring):
                ring[: pos + len(chunk) - len(ring)] = chunk[len(ring) - pos:]
            fed += len(chunk)

            # rolling partial transcripts while someone is talking
            if self.vad.is_speech_detected():
                if not in_speech:
                    in_speech, live, since_partial = True, list(preroll), 0.0
                live.append(chunk)
                since_partial += dt
                if self.on_partial and since_partial >= self.partial_every and self.partials_enabled():
                    since_partial = 0.0
                    try:
                        self._partial_q.put_nowait((self._phrase_gen, np.concatenate(live)))
                    except queue.Full:
                        pass  # previous partial still decoding; skip this one
            elif in_speech:
                in_speech = False
            preroll = (preroll + [chunk])[-10:]

            while not self.vad.empty():
                self._phrase_gen += 1  # stale partials for this phrase are dropped
                front = self.vad.front
                seg = np.array(front.samples, dtype=np.float32)
                early = int(front.start) < EARLY_START_S * RATE   # began right as the mic unmuted
                start = int(front.start) + vad_base
                self.vad.pop()
                # widen the phrase with audio from just before/after what the VAD kept
                a = max(0 if early else start - int(PREROLL_S * RATE), fed - len(ring) + 1)
                b = min(fed, start + len(seg) + int(POSTROLL_S * RATE))
                if a < start and b > a:
                    idx = np.arange(a, b) % len(ring)
                    seg = ring[idx].copy()
                rms = float(np.sqrt(np.mean(seg**2)))
                if gate:      # cut the quiet end (other voices after the speaker's words)
                    seg = trim_quiet_end(seg, max(ref_db, phrase_peak - 3.0) - gate)
                    rms = float(np.sqrt(np.mean(seg**2)))
                phrase_peak = -120.0
                if rms < self.cfg.min_rms:
                    if self.on_dropped:
                        self.on_dropped("too quiet, skipped")
                    continue
                if gate:
                    lvl = phrase_level_db(seg)
                    if lvl < ref_db - gate:
                        if self.on_dropped:
                            self.on_dropped(f"background voice ({ref_db - lvl:.0f} dB quieter), skipped")
                        continue
                limit = self.max_phrase_s()
                tail = bool(limit and len(seg) / RATE > limit)
                if tail:        # too long to transcribe while busy: only check how it ENDS
                    seg = seg[-int(limit * RATE):]
                t = time.perf_counter()
                text = self.transcribe(seg)
                self.last_stats = {"audio_s": len(seg) / RATE, "stt_s": time.perf_counter() - t, "rms": rms}
                if self.cfg.save_dir:
                    self._save(seg, text)
                if text:
                    if gate:   # follow this voice from now on (also a softer one that got through)
                        ref_db = lvl
                    yield TailText(text) if tail else text
                elif self.on_dropped:
                    self.on_dropped("noise, no words")

    def _save(self, seg, text):
        try:
            import soundfile as sf
            os.makedirs(self.cfg.save_dir, exist_ok=True)
            name = time.strftime("%Y%m%d_%H%M%S")
            sf.write(os.path.join(self.cfg.save_dir, name + ".wav"), seg, RATE)
            with open(os.path.join(self.cfg.save_dir, name + ".txt"), "w") as f:
                f.write(text + "\n")
            files = sorted(f for f in os.listdir(self.cfg.save_dir) if f.endswith(".wav"))
            for old in files[: -self.cfg.save_keep]:
                for ext in (".wav", ".txt"):
                    try:
                        os.remove(os.path.join(self.cfg.save_dir, old[:-4] + ext))
                    except OSError:
                        pass
        except Exception as e:
            print(f"[stt] could not save phrase: {e}")

    def reset_gate(self):
        """Forget how loud the last speaker was (call when the mic changes)."""
        self._gate_reset = True

    @property
    def mic_open(self):
        """Audio is really coming in (not muted, and the Bluetooth mic has switched back on)."""
        return not self.muted and time.monotonic() - self.last_audio < 0.5

    @property
    def hearing_speech(self):
        return self.vad.is_speech_detected()
