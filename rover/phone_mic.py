"""Phone as the robot's mic, over Wi-Fi: hold-to-talk.

The robot serves a small HTTPS page (https://<robot-ip>:PHONE_MIC_PORT). Open it on a phone on the
same Wi-Fi. Hold the round button and talk; let go and the phrase is sent. The page also shows what
the robot heard (live, then what it did with each phrase) and what it answered.

How it fits in: the USB mic keeps recording all the time and stays the clock. For every USB chunk,
wrap() hands the listener a phone chunk instead while a phone is connected (and the MIC button on
the face is on Phone). Between presses the phone is "quiet" (a whisper of noise), so the room is NOT
heard; the robot only hears what is said while the button is held. When the phone goes away (page
closed, screen locked, Wi-Fi gone: no ping for PHONE_MIC_IDLE_S) the robot is back on the USB mic.

Pressing the button while the robot talks or thinks interrupts it (like tapping its face), so the
person can always cut in. Only one phone is heard at a time: while one holds the button, another
one's press is refused ("someone else is talking"); otherwise the last phone to press has the mic.

HTTPS is required because phone browsers only allow the mic on secure pages. A self-signed
certificate is made on first start (certs/), so each phone shows a warning once.
"""

import asyncio
import collections
import json
import os
import socket
import subprocess
import threading
import time

import numpy as np

from . import config

RATE = 16000
CERT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "certs")
JITTER_CHUNKS = 3      # phone audio buffered before it is used (~100 ms): Wi-Fi delivers in bursts
MAX_BUFFER_S = 5.0     # safety cap only. A Wi-Fi nap delivers late audio in one burst: it is kept
                       # and played into the listener at double speed (catch-up), never dropped
CATCHUP_S = 0.25       # more than this queued: hand over two chunks per USB chunk until caught up
QUIET_RMS = 3e-4       # "button not held" audio: faint noise, not exact zeros (the VAD handles
                       # digital silence badly), far below MIC min_rms so it is never a phrase


def local_ips():
    """This robot's Wi-Fi/LAN addresses (for the certificate and the log line)."""
    try:
        out = subprocess.run(["hostname", "-I"], capture_output=True, text=True, timeout=3).stdout
        return [a for a in out.split() if ":" not in a]
    except Exception:
        return []


def ensure_cert(log=print):
    """Self-signed certificate for the page, made once. Covers the current IPs and <hostname>.local;
    if the robot's IP changes the page still works, the phone just shows the warning again."""
    crt, key = os.path.join(CERT_DIR, "phone_mic.crt"), os.path.join(CERT_DIR, "phone_mic.key")
    if os.path.exists(crt) and os.path.exists(key):
        return crt, key
    os.makedirs(CERT_DIR, exist_ok=True)
    host = socket.gethostname()
    san = ",".join([f"DNS:{host}.local", "DNS:localhost", "IP:127.0.0.1"] + [f"IP:{ip}" for ip in local_ips()])
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "3650",
                    "-keyout", key, "-out", crt, "-subj", f"/CN={config.ROBOT_NAME} phone mic",
                    "-addext", f"subjectAltName={san}"], check=True, capture_output=True, timeout=60)
    os.chmod(key, 0o600)
    log(f"[phone] made a certificate in {CERT_DIR}")
    return crt, key


class PhoneMic:
    """state: the robot's shared State (what the page shows: ear, heard rows, live text, reply).
    on_switch(source): called with "phone" or "usb" when the audio source changes.
    on_press(): called when someone presses the talk button (main.py interrupts the robot)."""

    def __init__(self, port=None, idle_s=None, log=print, state=None):
        self.port = port or config.PHONE_MIC_PORT
        self.idle_s = idle_s or config.PHONE_MIC_IDLE_S
        self.log = log
        self.state = state
        self.on_switch = None
        self.on_press = None
        self.prefer_phone = getattr(config, "MIC_DEFAULT", "usb") == "phone"   # the MIC button
        self._buf = collections.deque()        # int16 samples from the phone, oldest first
        self._lock = threading.Lock()
        self._seen = {}                        # websocket -> monotonic time of its last message
        self._owner = None                     # the phone that has the mic (last to press)
        self._owner_name = ""
        self._pressing = False                 # the owner is holding the button now
        self._primed = False
        self._using = "usb"
        self._rng = np.random.default_rng()
        self._boot = f"{time.time():.0f}"     # a restarted robot = a new chat on the phone page too

    # ------------------------------------------------------------------ audio side ---
    @property
    def live(self):
        """A phone has the mic, is still there, and the MIC button is on Phone."""
        o = self._owner
        return (self.prefer_phone and o is not None
                and time.monotonic() - self._seen.get(o, 0.0) < self.idle_s)

    def toggle(self):
        """MIC button: Phone <-> USB. Returns the new choice."""
        self.prefer_phone = not self.prefer_phone
        self.log(f"[phone] mic button -> {'phone' if self.prefer_phone else 'usb'}")
        return "phone" if self.prefer_phone else "usb"

    def _push(self, data):
        a = np.frombuffer(data[: len(data) // 2 * 2], dtype="<i2")
        with self._lock:
            self._buf.extend(a.tolist())
            extra = len(self._buf) - int(MAX_BUFFER_S * RATE)
            for _ in range(max(0, extra)):      # (only if something is badly stuck)
                self._buf.popleft()

    def _pop(self, n):
        with self._lock:
            if not self._primed:
                if len(self._buf) < n * JITTER_CHUNKS:
                    return None
                self._primed = True
            if len(self._buf) < n:
                self._primed = False            # ran dry: wait for a fresh cushion
                return None
            out = np.array([self._buf.popleft() for _ in range(n)], dtype=np.int16)
        return out.astype(np.float32) / 32768.0

    def _clear(self):
        with self._lock:
            self._buf.clear()
            self._primed = False

    def _quiet(self, n):
        return (self._rng.standard_normal(n) * QUIET_RMS).astype(np.float32)

    def _switch(self, source):
        if source != self._using:
            self._using = source
            self.log(f"[phone] mic -> {source}" + (f" ({self._owner_name})" if source == "phone" else ""))
            if self.on_switch:
                try:
                    self.on_switch(source)
                except Exception as e:
                    self.log(f"[phone] on_switch failed: {e}")

    def wrap(self, chunks):
        """Pass the USB mic's chunks through, or phone audio (quiet between presses) while a phone has the mic."""
        for chunk in chunks:
            if chunk is None:                   # recording paused (muted): nothing to swap
                self._clear()
                yield None
                continue
            if self.live:
                self._switch("phone")
                ph = self._pop(len(chunk))
                # not held, or a short gap in the Wi-Fi stream: quiet, never the USB mic (no
                # jumping between a voice up close and the whole room)
                yield ph if ph is not None else self._quiet(len(chunk))
                while ph is not None and len(self._buf) > CATCHUP_S * RATE:
                    ph = self._pop(len(chunk))  # behind after a Wi-Fi nap: catch up, lose nothing
                    if ph is not None:
                        yield ph
            else:
                if self._using == "phone":
                    self._clear()
                self._switch("usb")
                yield chunk

    # ------------------------------------------------------------------ web side ---
    def start(self):
        threading.Thread(target=self._run, name="phone-mic", daemon=True).start()
        return self

    def _run(self):
        try:
            from aiohttp import web
            import ssl
            crt, key = ensure_cert(self.log)
            ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
            ctx.load_cert_chain(crt, key)
            app = web.Application()
            app.router.add_get("/", self._page)
            app.router.add_get("/ws", self._ws)
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            runner = web.AppRunner(app, access_log=None)
            loop.run_until_complete(runner.setup())
            loop.run_until_complete(web.TCPSite(runner, "0.0.0.0", self.port, ssl_context=ctx).start())
            where = ", ".join(f"https://{ip}:{self.port}" for ip in local_ips()) or f"port {self.port}"
            self.log(f"[phone] phone mic page: {where}  (or https://{socket.gethostname()}.local:{self.port})")
            loop.run_forever()
        except Exception as e:
            self.log(f"[phone] phone mic disabled: {type(e).__name__}: {e}")

    async def _page(self, request):
        from aiohttp import web
        html = PAGE.replace("{{NAME}}", config.ROBOT_NAME)
        return web.Response(text=html, content_type="text/html", headers={"Cache-Control": "no-store"})

    async def _ws(self, request):
        from aiohttp import web, WSMsgType
        ws = web.WebSocketResponse(heartbeat=10, max_msg_size=1 << 20)
        await ws.prepare(request)
        ua = request.headers.get("User-Agent", "")
        name = ("iPhone" if "iPhone" in ua else "Android" if "Android" in ua else "phone") + f" {request.remote}"
        self._seen[ws] = time.monotonic()
        status_task = asyncio.ensure_future(self._send_status(ws))
        try:
            async for msg in ws:
                self._seen[ws] = time.monotonic()
                if msg.type == WSMsgType.BINARY:
                    if self._owner is ws and self._pressing:
                        self._push(msg.data)
                    continue
                if msg.type != WSMsgType.TEXT:
                    continue
                try:
                    m = json.loads(msg.data)
                except ValueError:
                    continue
                t = m.get("type")
                if t == "press":
                    if self._owner is not None and self._owner is not ws and self._pressing \
                            and time.monotonic() - self._seen.get(self._owner, 0.0) < self.idle_s:
                        await ws.send_json({"type": "busy"})
                        continue
                    if self._owner is not ws:
                        self.log(f"[phone] {name} has the mic")
                    self._owner, self._owner_name, self._pressing = ws, name, True
                    self._clear()
                    await ws.send_json({"type": "granted"})
                    if self.on_press and self.prefer_phone:
                        try:
                            self.on_press()
                        except Exception as e:
                            self.log(f"[phone] on_press failed: {e}")
                elif t == "release" and self._owner is ws:
                    self._pressing = False
        finally:
            status_task.cancel()
            self._seen.pop(ws, None)
            if self._owner is ws:
                self._owner, self._pressing = None, False
                self._clear()
                self.log(f"[phone] {name} left")
        return ws

    def _snapshot(self, ws):
        st = self.state
        rows = []
        if st is not None:
            for r in list(st.heard)[-10:]:
                rows.append({"id": r.get("id", 0), "text": r["text"], "tag": r["tag"],
                             "kind": r["kind"], "n": r["n"]})
        other = self._owner is not None and self._owner is not ws and self._pressing
        return {"type": "status",
                "chat": f"{self._boot}:{getattr(st, 'chat_epoch', 0)}",
                "ear": getattr(st, "ear", "") if st else "",
                "live": getattr(st, "heard_live", "") if st else "",
                "reply": getattr(st, "reply_text", "") if st else "",
                "heard": rows,
                "mine": self._owner is ws,
                "other": other,
                "usb": not self.prefer_phone}

    async def _send_status(self, ws):
        """Tell the phone what the robot is doing and hearing, ~4 times a second."""
        last = None
        while not ws.closed:
            try:
                snap = self._snapshot(ws)
                if snap != last:
                    await ws.send_json(snap)
                    last = snap
            except Exception:
                return
            await asyncio.sleep(0.25)


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover, user-scalable=no">
<meta name="theme-color" content="#0b0f14">
<title>{{NAME}} mic</title>
<style>
:root { --bg:#0b0f14; --panel:#131a22; --line:#1f2a36; --fg:#e8eef5; --dim:#7d8a99;
  --acc:#38d39f; --blue:#5aa9ff; --amber:#f5a524; --bad:#ef5d5d; }
* { box-sizing:border-box; -webkit-tap-highlight-color:transparent; }
html,body { margin:0; height:100%; background:var(--bg); color:var(--fg);
  font:15px/1.4 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; overscroll-behavior:none; }
body { display:flex; flex-direction:column; height:100dvh; }
header { display:flex; align-items:center; gap:10px; padding:14px 16px 10px;
  padding-top:max(14px, env(safe-area-inset-top)); border-bottom:1px solid var(--line); }
header h1 { margin:0; font-size:17px; font-weight:650; flex:1; }
.pill { font-size:12.5px; font-weight:600; padding:4px 10px; border-radius:999px;
  background:var(--panel); color:var(--dim); border:1px solid var(--line); white-space:nowrap; }
.pill.listen { color:var(--acc); border-color:rgba(56,211,159,.4); }
.pill.talk { color:var(--blue); border-color:rgba(90,169,255,.4); }
.pill.think { color:var(--amber); border-color:rgba(245,165,36,.4); }
.dot { display:inline-block; width:7px; height:7px; border-radius:50%; background:currentColor;
  margin-right:6px; vertical-align:1px; }
.pill.hear .dot, .pill.talk .dot { animation:blink 1s infinite; }
@keyframes blink { 50% { opacity:.25; } }
#warn { display:none; margin:10px 16px 0; padding:10px 12px; border-radius:10px; font-size:13.5px;
  background:rgba(245,165,36,.1); color:var(--amber); border:1px solid rgba(245,165,36,.35); }
#log { flex:1; overflow-y:auto; padding:14px 16px 8px; display:flex; flex-direction:column; gap:10px; }
#empty { margin:auto; text-align:center; color:var(--dim); max-width:260px; }
.msg { max-width:86%; padding:9px 12px; border-radius:14px; word-wrap:break-word; }
.you { align-self:flex-end; background:#1d3b31; border-bottom-right-radius:4px; }
.you.ignored, .you.drop { background:var(--panel); color:var(--dim); }
.you.live { background:transparent; border:1px dashed rgba(56,211,159,.5); color:var(--acc); font-style:italic; }
.bot { align-self:flex-start; background:var(--panel); border:1px solid var(--line); border-bottom-left-radius:4px; }
.tag { display:block; font-size:11.5px; margin-top:3px; color:var(--dim); text-align:right; }
.you.sent .tag { color:var(--acc); } .you.stop .tag { color:var(--bad); } .you.wait .tag { color:var(--amber); }
.bot .who { display:block; font-size:11.5px; color:var(--blue); margin-bottom:2px; font-weight:600; }
footer { display:flex; flex-direction:column; align-items:center; gap:10px; padding:14px 16px;
  padding-bottom:max(18px, env(safe-area-inset-bottom)); border-top:1px solid var(--line); }
#hint { font-size:13.5px; color:var(--dim); min-height:1.3em; text-align:center; }
#hint.bad { color:var(--bad); } #hint.warn { color:var(--amber); }
#wrap { position:relative; width:132px; height:132px; display:grid; place-items:center; }
#ring { position:absolute; inset:0; border-radius:50%; background:rgba(56,211,159,.18);
  transform:scale(1); transition:transform .08s linear, opacity .2s; opacity:0; }
#btn { position:relative; width:112px; height:112px; border-radius:50%; border:3px solid #2b3a48;
  background:radial-gradient(circle at 50% 40%, #1b2630, #10161d); color:var(--fg); touch-action:none;
  -webkit-user-select:none; user-select:none; -webkit-touch-callout:none; cursor:pointer;
  display:grid; place-items:center; transition:border-color .15s, transform .1s, background .15s; }
#btn svg { width:40px; height:40px; fill:none; stroke:currentColor; stroke-width:2; stroke-linecap:round; }
#btn.down { border-color:var(--acc); background:radial-gradient(circle at 50% 40%, #1f4a3b, #123127);
  transform:scale(.96); color:var(--acc); }
#btn.down + #ring, #wrap.down #ring { opacity:1; }
#btn.blocked { border-color:var(--bad); color:var(--bad); }
#label { font-size:13px; font-weight:600; color:var(--dim); letter-spacing:.02em; }
</style></head>
<body>
<header>
  <h1>{{NAME}}</h1>
  <span id="pill" class="pill"><span class="dot"></span><span id="pilltxt">Connecting...</span></span>
</header>
<div id="warn"></div>
<div id="log"><div id="empty">Hold the button below and talk to {{NAME}}. What {{NAME}} hears and says shows up here.</div></div>
<footer>
  <div id="hint">Hold to talk, let go to send.</div>
  <div id="wrap">
    <div id="ring"></div>
    <button id="btn" aria-label="Hold to talk">
      <svg viewBox="0 0 24 24"><rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3"/></svg>
    </button>
  </div>
  <div id="label">HOLD TO TALK</div>
</footer>
<script>
const NAME = "{{NAME}}";
const $ = (id) => document.getElementById(id);
const btn = $("btn"), wrap = $("wrap"), ring = $("ring"), logEl = $("log"), hint = $("hint");
let ws = null, ctx = null, stream = null, node = null, lock = null;
let holding = false, sending = false, releaseTimer = null, retry = null, mine = false;
const EMPTY = $("empty").outerHTML;
const replies = {};            // heard-row id -> what NAME answered to it
let lastSentId = 0, lastSnap = null, chatKey = null;

const EAR = {
  hearing: ["Hearing you", "listen hear"], listening: ["Listening", "listen"],
  wake: [`Say "${NAME}"`, "listen"], speaking: [`${NAME} is talking`, "talk"],
  opening: ["Mic coming back", ""], busy: ["Thinking", "think"], debate: ["Robot debate", "think"] };

function setHint(t, cls) { hint.textContent = t; hint.className = cls || ""; }

// AudioWorklet, the phone's whole sound chain (hands-free: phone at arm's length or on a table):
//  1. resample to 16 kHz properly (low-pass filter first: a plain average left a muddy, lispy sound;
//     skipped when the browser already runs at 16 kHz and did it itself, which is best)
//  2. cut rumble below ~100 Hz (hand noise, wind, motors) that only eats loudness
//  3. auto-level: quiet or distant voices are raised up to 8x (+18 dB) to a strong level
//  4. soft limiter: loud bursts are rounded off instead of clipping (clipping garbles words)
// and posts 512-sample Int16 chunks (32 ms) to the page.
const WORKLET = `class Mic extends AudioWorkletProcessor {
  constructor() { super();
    this.r = sampleRate / 16000; this.pos = 0; this.prev = 0;
    const N = this.r > 1.01 ? Math.round(32 * this.r) : 0, fc = 7000 / sampleRate;     // low-pass taps (windowed sinc)
    this.taps = new Float32Array(N + 1); let sum = 0;
    for (let i = 0; i <= N; i++) { const t = i - N / 2;
      const sinc = t === 0 ? 2 * fc : Math.sin(2 * Math.PI * fc * t) / (Math.PI * t);
      const w = 0.42 - 0.5 * Math.cos(2 * Math.PI * i / N) + 0.08 * Math.cos(4 * Math.PI * i / N);
      this.taps[i] = sinc * w; sum += this.taps[i]; }
    for (let i = 0; i <= N; i++) this.taps[i] /= sum || 1;
    this.hist = new Float32Array(N + 1); this.hi = 0;
    this.hpA = Math.exp(-2 * Math.PI * 100 / 16000); this.hp = [0, 0, 0, 0];      // two stages
    this.env = 0.02; this.gain = 2;
    this.out = new Int16Array(512); this.k = 0; this.sq = 0; }
  lowpass(x) { const N = this.taps.length; if (N <= 1) return x;
    this.hist[this.hi] = x; let y = 0, j = this.hi;
    for (let i = 0; i < N; i++) { y += this.taps[i] * this.hist[j]; j = j === 0 ? N - 1 : j - 1; }
    this.hi = (this.hi + 1) % N; return y; }
  emit(v) {
    const h = this.hp, A = this.hpA;                                                       // high-pass
    let y = A * (h[1] + v - h[0]); h[0] = v; h[1] = y; v = y;
    y = A * (h[3] + v - h[2]); h[2] = v; h[3] = y; v = y;
    const a = Math.abs(v);
    this.env = a > this.env ? this.env + (a - this.env) * 0.02 : this.env * 0.99985;      // peak follower
    const want = Math.max(1, Math.min(8, 0.6 / Math.max(this.env, 1e-4)));
    this.gain += (want - this.gain) * (want < this.gain ? 0.02 : 0.0004);                 // fast down, slow up
    v *= this.gain;
    const m = Math.abs(v); if (m > 0.7) v = Math.sign(v) * (0.7 + 0.29 * Math.tanh((m - 0.7) / 0.29));
    this.sq += v * v; this.out[this.k++] = Math.round(v * 32767);
    if (this.k === 512) { this.port.postMessage({ pcm: this.out.buffer, rms: Math.sqrt(this.sq / 512) });
      this.out = new Int16Array(512); this.k = 0; this.sq = 0; } }
  process(inputs) { const x = inputs[0][0]; if (!x) return true;
    for (let i = 0; i < x.length; i++) {
      const f = this.lowpass(x[i]);
      if (this.r <= 1.01) { this.emit(f); continue; }
      this.pos += 1;                                   // step through input; emit at 16 kHz points
      while (this.pos >= this.r) { this.pos -= this.r;
        const frac = 1 - this.pos;                     // where the 16 kHz point sits between samples
        this.emit(this.prev + (f - this.prev) * frac); }
      this.prev = f; }
    return true; } }
registerProcessor("mic", Mic);`;

async function openMic() {
  if (stream) { if (ctx && ctx.state === "suspended") await ctx.resume(); return; }
  // Echo cancellation OFF: the phone plays nothing and Lyra is quiet while the button is held, and
  // it switches the phone to its narrow "call" sound. Noise suppression and auto gain stay on.
  stream = await navigator.mediaDevices.getUserMedia({ audio: {
    echoCancellation: false, noiseSuppression: true, autoGainControl: true, channelCount: 1 } });
  const AC = window.AudioContext || window.webkitAudioContext;
  let src = null;
  try {                                             // let the browser resample (best quality)
    ctx = new AC({ sampleRate: 16000 }); src = ctx.createMediaStreamSource(stream);
  } catch (e) {                                     // (Firefox can't mix rates: do it ourselves)
    if (ctx) ctx.close().catch(() => {});
    ctx = new AC(); src = ctx.createMediaStreamSource(stream);
  }
  await ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([WORKLET], { type: "application/javascript" })));
  node = new AudioWorkletNode(ctx, "mic");
  node.port.onmessage = (e) => {
    if (!sending) return;
    ring.style.transform = `scale(${1 + Math.min(0.35, e.data.rms * 2)})`;
    if (ws && ws.readyState === 1 && ws.bufferedAmount < 64000) ws.send(e.data.pcm);
  };
  src.connect(node);
  if (ctx.state === "suspended") await ctx.resume();
}

function closeMic() {
  if (stream) stream.getTracks().forEach(t => t.stop());
  if (ctx) ctx.close().catch(() => {});
  stream = ctx = node = null;
}

async function keepAwake() { try { lock = await navigator.wakeLock.request("screen"); } catch (e) {} }

async function press(e) {
  e.preventDefault();
  if (holding) return;
  try { btn.setPointerCapture(e.pointerId); } catch (_) {}
  holding = true; clearTimeout(releaseTimer);
  if (!window.isSecureContext || !navigator.mediaDevices) { setHint("Open this page with https:// to use the mic.", "bad"); holding = false; return; }
  try { await openMic(); }
  catch (err) { holding = false; setHint("Mic blocked: allow microphone access for this page, then try again.", "bad"); return; }
  if (!lock) keepAwake();
  if (!holding) return;                       // let go while the permission prompt was up
  if (!ws || ws.readyState !== 1) { setHint("Not connected to " + NAME + " yet...", "warn"); holding = false; return; }
  ws.send(JSON.stringify({ type: "press" }));
  sending = true;
  btn.classList.add("down"); wrap.classList.add("down"); $("label").textContent = "RELEASE TO SEND";
  setHint("Talking to " + NAME + "...", "");
  if (navigator.vibrate) navigator.vibrate(15);
}

function release(e) {
  if (!holding) return;
  holding = false;
  btn.classList.remove("down"); wrap.classList.remove("down"); $("label").textContent = "HOLD TO TALK";
  ring.style.transform = "scale(1)";
  // keep sending a moment longer: the last word is often still in the pipeline
  releaseTimer = setTimeout(() => {
    sending = false;
    if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: "release" }));
    setHint("Sent. Hold again to say more.", "");
  }, 300);
}

btn.addEventListener("pointerdown", press);
btn.addEventListener("pointerup", release);
btn.addEventListener("pointercancel", release);
btn.addEventListener("contextmenu", (e) => e.preventDefault());

function connect() {
  clearTimeout(retry);
  ws = new WebSocket(`wss://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => { setHint("Hold to talk, let go to send.", ""); };
  ws.onmessage = (e) => {
    const m = JSON.parse(e.data);
    if (m.type === "busy") {
      sending = false; btn.classList.add("blocked");
      setHint("Someone else is talking on another phone. Wait for them to let go.", "warn");
      setTimeout(() => btn.classList.remove("blocked"), 1200);
    } else if (m.type === "status") render(m);
  };
  ws.onclose = () => { setPill("Reconnecting...", ""); retry = setTimeout(connect, 1500); };
}
setInterval(() => { if (ws && ws.readyState === 1) ws.send('{"type":"ping"}'); }, 500);

function setPill(text, cls) { $("pilltxt").textContent = text; $("pill").className = "pill " + (cls || ""); }

function esc(s) { return String(s).replace(/[&<>"]/g, c => ({ "&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;" }[c])); }

function render(m) {
  if (m.chat !== chatKey) {                   // fresh start or robot restarted: new, empty chat
    if (chatKey !== null) setHint("Fresh start.", "");
    chatKey = m.chat; lastSentId = 0; lastSnap = null;
    for (const k in replies) delete replies[k];
  }
  const ear = EAR[m.ear] || ["Ready", ""];
  setPill(ear[0], ear[1]);
  mine = m.mine;
  const w = $("warn");
  if (m.usb) { w.style.display = "block"; w.textContent = `${NAME} is on its USB mic. Tap MIC on ${NAME}'s screen (bottom right) to switch to Phone.`; }
  else if (m.other) { w.style.display = "block"; w.textContent = "Someone else is talking on another phone."; }
  else w.style.display = "none";

  // remember which reply belongs to which phrase: the reply under the latest SENT phrase
  for (const r of m.heard) if (r.kind === "sent" && r.id > lastSentId) lastSentId = r.id;
  if (m.reply && lastSentId) {
    const old = replies[lastSentId] || "";
    if (m.reply.length >= old.length || !m.reply.startsWith(old.slice(0, 10))) replies[lastSentId] = m.reply;
  }
  let html = "";
  for (const r of m.heard) {
    const text = r.text ? esc(r.text) : "<i>(no words)</i>";
    const n = r.n > 1 ? ` &times;${r.n}` : "";
    html += `<div class="msg you ${r.kind}">${text}<span class="tag">${esc(r.tag)}${n}</span></div>`;
    if (replies[r.id]) html += `<div class="msg bot"><span class="who">${NAME}</span>${esc(replies[r.id])}</div>`;
  }
  if (m.live) html += `<div class="msg you live">${esc(m.live)}...</div>`;
  if (!html) html = EMPTY;
  if (html !== lastSnap) {
    const atBottom = logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight < 60;
    logEl.innerHTML = html; lastSnap = html;
    if (atBottom) logEl.scrollTop = logEl.scrollHeight;
  }
}

document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "hidden") { if (holding) release(); closeMic(); lock = null; }
  else if (!ws || ws.readyState > 1) connect();
});
connect();
</script>
</body></html>
"""
