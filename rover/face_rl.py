"""GPU-rendered robot face (raylib / OpenGL ES). Vector/EMO-style procedural eyes.

Each eye is drawn column by column as a rounded rectangle whose top and bottom edges are
clipped by "eyelids". That one shape covers every expression: angled lids (determined),
curved lower lid (happy crescent), half-closed (sleepy), wide (surprised). All parameters
ease toward their target with critically-damped smoothing, so expressions flow into each
other. The mouth lip-syncs from Piper phoneme timings (visemes).

Same interface as face.Face:  FaceRL(state, on_interrupt, on_quit, fullscreen).run()
Keys: Space / tap = interrupt, Esc or Q = quit, F = toggle fullscreen.
"""

import math
import random
import time

import pyray as rl

from . import config

FONT_BOLD = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"

BG = (6, 9, 14)
NORMAL = (70, 205, 255)
DEBATE = (255, 150, 60)
THINK = (165, 135, 255)
LISTEN = (90, 230, 200)
SAD = (110, 140, 220)
WHITE = (238, 242, 247)
DIM = (125, 135, 150)
RED = (235, 85, 85)
AMBER = (240, 180, 80)

# under the eyes: colour of the tag that says what happened to what it heard
HEARD_COLOR = {"sent": LISTEN, "ignored": AMBER, "stop": RED, "wait": NORMAL, "drop": DIM, "info": DIM}
# mic status line at the top of the panel, from state.ear
EAR_TEXT = {
    "hearing": "MIC: hearing you...",
    "listening": "MIC: listening",
    "wake": 'MIC: listening for "{name}"',
    "speaking": "MIC: off while I talk",
    "opening": "MIC: switching back on...",
    "busy": "MIC: off while I think",
    "debate": 'MIC: robot debate (say "stop")',
}


# expression -> eye parameters
#   w,h: size multipliers   top: top-lid closure 0..1   tilt: lid slope (+ = angry, - = sad)
#   happy: lower-lid crescent 0..1   lx,ly: gaze   asym: left/right size difference (curious)
#   smile: idle mouth curvature (-1 frown .. 1 big smile)
EXPR = {
    "neutral":    dict(w=1.00, h=1.00, top=0.00, tilt=0.00, happy=0.00, lx=0.0, ly=0.0, asym=0.0, smile=0.35),
    "happy":      dict(w=1.05, h=0.95, top=0.00, tilt=0.00, happy=0.30, lx=0.0, ly=0.0, asym=0.0, smile=0.9),
    "listening":  dict(w=1.04, h=1.10, top=0.00, tilt=-0.05, happy=0.0, lx=0.0, ly=0.05, asym=0.0, smile=0.25),
    # hearing you right now: big eyes, head tilted toward you
    "hearing":    dict(w=1.08, h=1.16, top=0.00, tilt=-0.08, happy=0.0, lx=0.0, ly=0.04, asym=0.14, smile=0.3),
    # mic open, waiting for you to talk: bright eyes looking straight at you
    "attentive":  dict(w=1.05, h=1.06, top=0.00, tilt=-0.02, happy=0.08, lx=0.0, ly=0.0, asym=0.0, smile=0.5),
    # only answers to its name: relaxed, lids half down, eyes wander
    "dozy":       dict(w=1.00, h=0.94, top=0.30, tilt=-0.03, happy=0.0, lx=0.0, ly=0.1, asym=0.0, smile=0.25),
    "thinking":   dict(w=0.95, h=0.80, top=0.18, tilt=0.05, happy=0.0, lx=0.55, ly=-0.55, asym=0.12, smile=0.0),
    "speaking":   dict(w=1.02, h=1.00, top=0.02, tilt=0.00, happy=0.00, lx=0.0, ly=0.0, asym=0.0, smile=0.4),
    "determined": dict(w=1.05, h=0.92, top=0.30, tilt=0.42, happy=0.0, lx=0.0, ly=0.0, asym=0.0, smile=-0.1),
    "debating":   dict(w=1.05, h=0.95, top=0.22, tilt=0.30, happy=0.00, lx=0.0, ly=0.0, asym=0.0, smile=0.1),
    "surprised":  dict(w=1.12, h=1.28, top=0.00, tilt=-0.08, happy=0.0, lx=0.0, ly=-0.08, asym=0.0, smile=-0.2),
    "sleepy":     dict(w=1.00, h=0.90, top=0.58, tilt=-0.05, happy=0.0, lx=0.0, ly=0.2, asym=0.0, smile=0.0),
    "sad":        dict(w=0.95, h=0.92, top=0.22, tilt=-0.35, happy=0.0, lx=0.0, ly=0.25, asym=0.0, smile=-0.6),
    "curious":    dict(w=1.02, h=1.05, top=0.05, tilt=0.10, happy=0.0, lx=0.25, ly=-0.1, asym=0.22, smile=0.2),
}

# viseme -> (mouth width, mouth height) relative units
MOUTH = {
    "rest": (0.50, 0.05), "MBP": (0.46, 0.02), "FV": (0.56, 0.12), "TH": (0.58, 0.16),
    "L": (0.55, 0.30), "O": (0.34, 0.50), "U": (0.26, 0.30), "AA": (0.66, 0.70),
    "E": (0.68, 0.38), "I": (0.74, 0.20), "C": (0.58, 0.24),
}


def col(rgb, a=255):
    return rl.Color(int(rgb[0]), int(rgb[1]), int(rgb[2]), int(max(0, min(255, a))))


def mixc(c1, c2, t):
    return tuple(c1[i] + (c2[i] - c1[i]) * t for i in range(3))


def ease(cur, target, dt, speed=10.0):
    return cur + (target - cur) * (1 - math.exp(-dt * speed))


def ascii_text(t):
    return (t.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
             .replace("…", "...").replace("—", " - ").replace("–", "-"))


class FaceRL:
    def __init__(self, state, on_interrupt, on_quit, fullscreen=True, size=(800, 480), on_brain=None,
                 on_stop_debate=None, on_reset=None):
        self.state = state
        self.on_reset = on_reset          # hidden RESET button, top left: clear the conversation
        self.reset_rect = None
        self.on_stop_debate = on_stop_debate   # STOP DEBATE button / D key: back to normal chat
        self.stop_rect = None
        self.on_interrupt = on_interrupt
        self.on_brain = on_brain          # BRAIN button / B key: switch the language model
        self.brain_rect = None            # where the BRAIN button was drawn (for taps)
        self.on_quit = on_quit
        self.fullscreen = fullscreen
        flags = rl.ConfigFlags.FLAG_MSAA_4X_HINT | rl.ConfigFlags.FLAG_VSYNC_HINT
        if not fullscreen:
            flags |= rl.ConfigFlags.FLAG_WINDOW_RESIZABLE
        rl.set_config_flags(flags)
        rl.set_trace_log_level(rl.TraceLogLevel.LOG_WARNING)
        rl.init_window(0 if fullscreen else size[0], 0 if fullscreen else size[1], config.ROBOT_NAME)
        if fullscreen:
            rl.toggle_borderless_windowed()
        rl.show_cursor()                  # the mouse pointer stays visible, also in fullscreen
        rl.set_exit_key(rl.KeyboardKey.KEY_NULL)
        rl.set_target_fps(30)   # smooth enough; leaves CPU for the LLM
        self.font_b = rl.load_font_ex(FONT_BOLD, 72, None, 0)
        self.font_r = rl.load_font_ex(FONT_REG, 64, None, 0)
        for f in (self.font_b, self.font_r):
            rl.set_texture_filter(f.texture, rl.TextureFilter.TEXTURE_FILTER_BILINEAR)
        # animated parameters
        self.p = dict(EXPR["sleepy"])
        self.color = NORMAL
        self.mouth_w, self.mouth_h = MOUTH["rest"]
        self.blink = 0.0
        self.next_blink = time.monotonic() + 2.0
        self.blink_start = -1.0
        self.gaze = [0.0, 0.0]
        self.gaze_target = [0.0, 0.0]
        self.next_glance = time.monotonic() + 2.5
        self.mic = 0.0
        self.t = 0.0
        self.last_status = None
        self.surprise_until = 0.0
        self.happy_until = 0.0
        # "speak now" ring around the screen edge: lit only while the robot can really hear you
        self.ring = 0.0                   # eased brightness 0..1
        self.ring_ready = False           # was it ready last frame (to start the sweep)
        self.sweep_t = -10.0              # when it last became ready: two light trails race round
        self._perim = (None, [])          # cached outline points for the current screen size

    # ------------------------------------------------------------ loop ----------
    def run(self):
        while self.state.alive:
            if rl.window_should_close():
                self.on_quit()
                break
            if rl.is_key_pressed(rl.KeyboardKey.KEY_ESCAPE) or rl.is_key_pressed(rl.KeyboardKey.KEY_Q):
                self.on_quit()
            if rl.is_key_pressed(rl.KeyboardKey.KEY_SPACE):
                self.on_interrupt()
            if rl.is_key_pressed(rl.KeyboardKey.KEY_F):
                rl.toggle_borderless_windowed()
                self.fullscreen = not self.fullscreen
            if rl.is_key_pressed(rl.KeyboardKey.KEY_B) and self.on_brain:
                self.on_brain()
            if rl.is_key_pressed(rl.KeyboardKey.KEY_D) and self.on_stop_debate and self.state.mode == "debate":
                self.on_stop_debate()
            if rl.is_mouse_button_pressed(rl.MouseButton.MOUSE_BUTTON_LEFT):
                r, sr = self.brain_rect, self.stop_rect
                if self.on_reset and self._over_reset():
                    self.on_reset()      # hidden top-left button: start a fresh conversation
                elif sr and self.on_stop_debate and rl.check_collision_point_rec(rl.get_mouse_position(), sr):
                    self.on_stop_debate()  # tap STOP DEBATE (works in a window too)
                elif r and self.on_brain and rl.check_collision_point_rec(rl.get_mouse_position(), r):
                    self.on_brain()      # tap the BRAIN button (works in a window too)
                elif self.fullscreen:
                    self.on_interrupt()  # tap anywhere else on the screen
            dt = min(rl.get_frame_time(), 0.1)
            rl.begin_drawing()
            self.draw(rl.get_screen_width(), rl.get_screen_height(), dt)
            rl.end_drawing()
        rl.unload_font(self.font_b)
        rl.unload_font(self.font_r)
        rl.close_window()

    # ------------------------------------------------------------ logic ---------
    def _expression(self, now):
        st = self.state
        if st.status != self.last_status:
            if st.status == "listening" and self.last_status == "speaking":
                self.surprise_until = now + 0.6      # interrupted: brief surprise
            if self.last_status == "starting" and st.status == "idle":
                self.happy_until = now + 2.5         # just woke up
            self.last_status = st.status
        if now < self.surprise_until:
            return "surprised"
        if st.status == "starting":
            return "sleepy"
        if getattr(st, "emotion", ""):
            return st.emotion
        debate = st.mode == "debate"
        if st.status == "thinking":
            return "determined" if debate else "thinking"
        if st.status == "speaking":
            return "debating" if debate else "speaking"
        ear = getattr(st, "ear", "")
        if st.status == "listening" or ear == "hearing":
            return "determined" if debate else "hearing"
        if debate:
            return "determined"
        if now < self.happy_until:
            return "happy"
        if ear == "listening":
            return "attentive"
        if ear == "wake":
            return "dozy"
        return "neutral"

    def _update(self, dt, now):
        st = self.state
        self.t += dt
        expr = self._expression(now)
        target = EXPR[expr]
        for k, v in target.items():
            self.p[k] = ease(self.p[k], v, dt, 9.0)

        base = DEBATE if st.mode == "debate" else NORMAL
        if st.status == "thinking":
            base = mixc(base, THINK, 0.2 if st.mode == "debate" else 0.55)
        elif st.mode != "debate" and (st.status == "listening" or getattr(st, "ear", "") == "hearing"):
            base = mixc(base, LISTEN, 0.7)        # hearing you: green-teal
        elif st.mode != "debate" and getattr(st, "ear", "") == "listening":
            base = mixc(base, LISTEN, 0.3)        # ready for you to talk
        elif st.mode != "debate" and getattr(st, "ear", "") == "wake":
            base = mixc(base, BG, 0.3)            # waiting for its name: dimmer
        elif expr == "sad":
            base = SAD
        self.color = tuple(ease(self.color[i], base[i], dt, 6.0) for i in range(3))

        # blinking (double blink sometimes)
        if now >= self.next_blink:
            self.blink_start = now
            self.next_blink = now + (0.25 if random.random() < 0.15 else random.uniform(2.5, 6.0))
        b = (now - self.blink_start) / 0.15
        self.blink = math.sin(math.pi * b) if 0 <= b <= 1 else 0.0

        # gaze: expression gaze + small saccades while idle
        if st.status in ("idle",) and getattr(st, "ear", "") != "listening" and now >= self.next_glance:
            self.gaze_target = [random.uniform(-0.45, 0.45), random.uniform(-0.25, 0.25)]
            if random.random() < 0.35:
                self.gaze_target = [0.0, 0.0]
            self.next_glance = now + random.uniform(1.2, 3.5)
        elif st.status != "idle" or getattr(st, "ear", "") == "listening":
            self.gaze_target = [0.0, 0.0]         # looking right at you
        self.gaze = [ease(self.gaze[i], self.gaze_target[i], dt, 14.0) for i in range(2)]

        # mouth: viseme shape while speaking
        if st.status == "speaking":
            vw, vh = MOUTH.get(getattr(st, "viseme", "rest"), MOUTH["rest"])
            vh = max(vh, 0.04 + 0.5 * st.mouth * vh)  # loudness adds a little openness
        else:
            vw, vh = MOUTH["rest"]
        self.mouth_w = ease(self.mouth_w, vw, dt, 22.0)
        self.mouth_h = ease(self.mouth_h, vh, dt, 22.0)
        self.mic = ease(self.mic, min(1.0, st.mic_level * 14), dt, 18.0)
        return expr

    # ------------------------------------------------------------ drawing -------
    @staticmethod
    def _draw_profile(prof, cx, cy, w, h, grow, color):
        sx = (w / 2 + grow) / (w / 2)
        sy = (h / 2 + grow) / (h / 2) if h > 1 else 1.0
        pts = []
        for x, t, b in prof:
            pts.append(rl.Vector2(cx + x * sx, cy + t * sy))
            pts.append(rl.Vector2(cx + x * sx, cy + b * sy))
        rl.draw_triangle_strip(pts, len(pts), color)

    def _eye_profile(self, w, h, top, tilt, happy, side):
        """[(x, top_y, bottom_y)] columns of one eye relative to its centre. side: -1 left, +1 right."""
        w2, h2 = w / 2, h / 2
        r = min(w2, h2) * 0.55
        n = 22
        pts = []
        for i in range(n + 1):
            x = -w2 + 2 * w2 * i / n
            ax = abs(x)
            # rounded-rectangle profile
            if ax > w2 - r:
                dy = math.sqrt(max(0.0, r * r - (ax - (w2 - r)) ** 2))
                t, b = -(h2 - r) - dy, (h2 - r) + dy
            else:
                t, b = -h2, h2
            # top lid: closure + slope (inner corner = toward the face centre)
            inner = -x * side / w2                 # +1 at inner corner, -1 at outer
            lid = -h2 + top * 2 * h2 + tilt * h2 * 0.9 * (inner + 1) / 2
            t = max(t, lid)
            # lower lid crescent (happy): rises most in the middle
            if happy > 0:
                bl = h2 - happy * 2 * h2 * max(0.0, 1 - (x / w2) ** 2) ** 0.8
                b = min(b, bl)
            if b < t:
                t = b = (t + b) / 2
            pts.append((x, t, b))   # drawn top-then-bottom: raylib culls back faces
        return pts

    def draw(self, W, H, dt):
        now = time.monotonic()
        expr = self._update(dt, now)
        st = self.state
        p = self.p
        rl.clear_background(col(BG))
        u = min(W / 100, H * 0.62 / 50)     # layout unit; face uses top ~62%
        cx, cy = W / 2, H * 0.31

        # soft halo behind the face
        rl.draw_circle_gradient(rl.Vector2(cx, cy), 42 * u, col(self.color, 26), col(BG, 0))

        hearing = st.mode != "debate" and (st.status == "listening" or getattr(st, "ear", "") == "hearing")
        eye_w, eye_h = 17 * u * p["w"], 23 * u * p["h"] * (1 + (0.12 * self.mic if hearing else 0))
        gap = 14.5 * u
        gx = (self.gaze[0] + p["lx"]) * 4.5 * u
        gy = (self.gaze[1] + p["ly"]) * 4.0 * u
        blink = self.blink
        for side in (-1, 1):
            scale = 1 + p["asym"] * (0.5 if side == 1 else -0.5)
            w, h = eye_w * scale, eye_h * scale * (1 - 0.92 * blink)
            ex = cx + side * (gap + eye_w / 2) + gx
            ey = cy + gy
            top = p["top"] * (1 - blink)
            # one eye shape, drawn scaled up a few times for the glow, then solid on top
            prof = self._eye_profile(w, h, top, p["tilt"], p["happy"], side)
            for grow, a in ((4.6 * u, 10), (3.0 * u, 18), (1.7 * u, 28), (0.7 * u, 45)):
                self._draw_profile(prof, ex, ey, w, h, grow, col(self.color, a))
            self._draw_profile(prof, ex, ey, w, h, 0.0, col(self.color))
            if h > 7 * u and p["happy"] < 0.15 and p["top"] < 0.12:
                hx, hy = ex - w * 0.22, ey - h * 0.26 + p["top"] * h * 0.6
                rl.draw_circle(int(hx), int(hy), 1.9 * u, col(mixc(self.color, WHITE, 0.75), 200))

        self._draw_mouth(cx, cy + 21 * u, u, now)
        self._draw_header(W, H, u)
        self._draw_subtitles(W, H, u, now)
        self._draw_ready_ring(W, H, u, now, dt)

    # ------------------------------------------------- "speak now" ring ------
    # Bright glowing border = talk now. Dim border = say the wake word first. No border = wait
    # (it is talking, thinking, or the mic is switching back on: words said then are lost).
    def _ring_rect(self, W, H, u, inset=None):
        inset = 1.2 * u if inset is None else inset
        return rl.Rectangle(inset, inset, W - 2 * inset, H - 2 * inset), max(1.0, 5.0 * u - (inset - 1.2 * u))

    def _rounded_band(self, W, H, u, inset, thick, color):
        """A rounded-rectangle line of width `thick` going inward from `inset` px off the edge
        (raylib draws thick rounded lines inward from the rectangle)."""
        r, rad = self._ring_rect(W, H, u, inset)
        rl.draw_rectangle_rounded_lines_ex(r, 2 * rad / min(r.width, r.height), 24, thick, color)

    def _outline(self, W, H, u, n=720):
        """n evenly spaced points round the rounded border, clockwise from the bottom centre."""
        if self._perim[0] == (W, H):
            return self._perim[1]
        r, rad = self._ring_rect(W, H, u, 1.2 * u + 0.25 * u)    # along the bright core line
        x0, y0, x1, y1 = r.x, r.y, r.x + r.width, r.y + r.height
        dense = []
        def line(ax, ay, bx, by, k=60):
            dense.extend((ax + (bx - ax) * i / k, ay + (by - ay) * i / k) for i in range(k))
        def arc(cx, cy, a0, k=16):
            dense.extend((cx + rad * math.cos(a0 + math.pi / 2 * i / k),
                          cy + rad * math.sin(a0 + math.pi / 2 * i / k)) for i in range(k))
        line((x0 + x1) / 2, y1, x0 + rad, y1)
        arc(x0 + rad, y1 - rad, math.pi / 2)                  # bottom left
        line(x0, y1 - rad, x0, y0 + rad)
        arc(x0 + rad, y0 + rad, math.pi)                      # top left
        line(x0 + rad, y0, x1 - rad, y0)
        arc(x1 - rad, y0 + rad, -math.pi / 2)                 # top right
        line(x1, y0 + rad, x1, y1 - rad)
        arc(x1 - rad, y1 - rad, 0.0)                          # bottom right
        line(x1 - rad, y1, (x0 + x1) / 2, y1)
        dense.append(dense[0])
        cum = [0.0]
        for a, b in zip(dense, dense[1:]):
            cum.append(cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
        pts, j = [], 0
        for i in range(n):
            d = cum[-1] * i / n
            while cum[j + 1] < d:
                j += 1
            f = (d - cum[j]) / max(1e-6, cum[j + 1] - cum[j])
            pts.append((dense[j][0] + (dense[j + 1][0] - dense[j][0]) * f,
                        dense[j][1] + (dense[j + 1][1] - dense[j][1]) * f))
        self._perim = ((W, H), pts)
        return pts

    def _comet(self, pts, pos, length, color, alpha, u, direction=1):
        """A light trail on the border: head at pos (0..1 round the outline), fading tail."""
        n = len(pts)
        k = max(2, int(length * n))
        head = int(pos * n)
        for i in range(k - 1):
            f = 1 - i / k
            a = alpha * f * f
            if a < 0.02:
                break
            x, y = pts[(head - direction * i) % n]
            x2, y2 = pts[(head - direction * (i + 1)) % n]
            if i % 8 == 0:
                rl.draw_circle_gradient(rl.Vector2(x, y), 3.0 * u * (0.4 + 0.6 * f),
                                        col(color, int(55 * a)), col(color, 0))
            rl.draw_line_ex(rl.Vector2(x, y), rl.Vector2(x2, y2), 0.75 * u * (0.3 + 0.7 * f),
                            col(mixc(color, WHITE, 0.7 * f), int(255 * a)))

    def _draw_ready_ring(self, W, H, u, now, dt):
        st = self.state
        ear = getattr(st, "ear", "")
        ready = ear in ("listening", "hearing")
        target = 1.0 if ready else (0.32 if ear == "wake" else 0.0)
        # fast to switch off (so it never says "talk" while it can't hear), softer to come on
        self.ring = ease(self.ring, target, dt, 14.0 if target < self.ring else 7.0)
        if ready and not self.ring_ready:
            self.sweep_t = now
        self.ring_ready = ready
        if self.ring < 0.01:
            return
        voice = self.mic if ear == "hearing" else 0.0
        breathe = 0.82 + 0.18 * math.sin(now * 2.2)
        level = self.ring * (breathe if ear != "hearing" else 1.0) * (1 + 0.45 * voice)
        c = LISTEN
        # a thin bright line with a soft glow fading inward (thin steps = smooth) and a little outward
        b, core, step = round(1.2 * u), max(2.0, round(0.5 * u * (1 + 0.6 * voice))), 1.0
        reach = 4.5 * u * (1 + 0.5 * voice)                  # how far the glow fades in, px
        for i in range(int(reach)):
            a = 0.30 * math.exp(-3.2 * i / reach) * level
            self._rounded_band(W, H, u, b + core + i, step, col(c, int(255 * min(1.0, a))))
        for i in range(1, int(b)):
            a = 0.30 * math.exp(-3.0 * i / b) * level
            self._rounded_band(W, H, u, b - i, step, col(c, int(255 * min(1.0, a))))
        self._rounded_band(W, H, u, b, core, col(mixc(c, WHITE, 0.25), int(255 * min(1.0, 0.95 * level))))
        pts = self._outline(W, H, u)
        # becoming ready: two trails race from the bottom centre round both sides to the top
        s = (now - self.sweep_t) / 0.75
        if 0 <= s <= 1.0:
            e = 1 - (1 - s) ** 3
            for direction in (1, -1):
                pos = (0.5 * e * direction) % 1.0
                self._comet(pts, pos, 0.16, c, self.ring * (1 - 0.6 * s), u, direction)
        elif ready:
            # one slow light circling while it listens; faster while it hears you
            self.orbit = (getattr(self, "orbit", 0.0) + dt * (0.09 + 0.25 * voice)) % 1.0
            self._comet(pts, self.orbit, 0.10, c, 0.55 * self.ring, u)
        # a small label, top centre (the debate banner lives there in debate mode)
        if st.mode != "debate":
            name = config.ROBOT_NAME
            label = {"listening": "SPEAK NOW", "hearing": "LISTENING..."}.get(ear, f'SAY "{name.upper()}" TO TALK')
            size = 2.6 * u
            m = rl.measure_text_ex(self.font_b, label, size, 0)
            dot = 1.0 * u
            pw = m.x + 3 * u + 2.2 * dot
            pr = rl.Rectangle(W / 2 - pw / 2, 2.2 * u, pw, m.y + 1.2 * u)
            a = min(1.0, self.ring / (1.0 if ready else 0.32))
            rl.draw_rectangle_rounded(pr, 1.0, 12, col(BG, int(200 * a)))
            rl.draw_rectangle_rounded(pr, 1.0, 12, col(c, int((40 if ready else 14) * a)))
            rl.draw_rectangle_rounded_lines_ex(pr, 1.0, 12, max(1.0, 0.22 * u), col(c, int((200 if ready else 90) * a)))
            dx, dy = pr.x + 1.5 * u + dot, pr.y + pr.height / 2
            if ready:
                rl.draw_circle_gradient(rl.Vector2(dx, dy), dot * (2.2 + 1.5 * voice), col(c, int(90 * a)), col(c, 0))
            rl.draw_circle_v(rl.Vector2(dx, dy), dot * (1 + 0.5 * voice), col(c, int((255 if ready else 120) * a)))
            rl.draw_text_ex(self.font_b, label, rl.Vector2(dx + 1.2 * dot + 0.8 * u, pr.y + 0.6 * u), size, 0,
                            col(WHITE if ready else DIM, int(235 * a)))

    def _draw_mouth(self, mx, my, u, now):
        st = self.state
        c = self.color
        if st.status == "thinking":
            for i in range(3):
                a = 0.5 + 0.5 * math.sin(now * 5 - i * 0.9)
                rl.draw_circle(int(mx + (i - 1) * 6 * u), int(my - 1.5 * a * u), 1.4 * u + a * 0.8 * u,
                               col(c, 90 + 165 * a))
            return
        if st.status == "listening":
            bars = 9
            for i in range(bars):
                k = 1 - abs(i - bars // 2) / (bars / 2 + 1)
                h = (1.2 + 9 * self.mic * k * (0.6 + 0.4 * math.sin(now * 13 + i * 1.7))) * u
                x = mx + (i - bars // 2) * 3.0 * u
                rl.draw_rectangle_rounded(rl.Rectangle(x - 0.8 * u, my - h / 2, 1.6 * u, h), 1.0, 6, col(c))
            return
        w = self.mouth_w * 30 * u
        h = max(1.6 * u, self.mouth_h * 13 * u)
        if st.status == "speaking" or self.mouth_h > 0.08:
            r = rl.Rectangle(mx - w / 2, my - h / 2, w, h)
            rl.draw_rectangle_rounded(r, 1.0, 16, col(c))
            if h > 4 * u:  # dark inner mouth
                ir = rl.Rectangle(mx - w * 0.36, my - h * 0.28, w * 0.72, h * 0.56)
                rl.draw_rectangle_rounded(ir, 1.0, 16, col(mixc(BG, c, 0.25)))
            return
        # idle: smile curve
        smile = self.p["smile"]
        pts = []
        for i in range(21):
            t = i / 20
            x = mx + (t - 0.5) * 20 * u
            y = my - 1.5 * u + smile * 4.5 * u * math.sin(math.pi * t)  # +smile bulges down = smile
            pts.append((x, y))
        th = 1.7 * u
        for a, b in zip(pts, pts[1:]):
            rl.draw_line_ex(rl.Vector2(*a), rl.Vector2(*b), th, col(c))
        for e in (pts[0], pts[-1]):
            rl.draw_circle(int(e[0]), int(e[1]), th / 2, col(c))

    def _text(self, font, text, size, color, center_x, y, max_w, max_lines, from_end=True):
        text = ascii_text(text)
        words, lines, cur = text.split(), [], ""
        for w in words:
            t = (cur + " " + w).strip()
            if rl.measure_text_ex(font, t, size, 0).x <= max_w:
                cur = t
            else:
                if cur:
                    lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        lines = lines[-max_lines:] if from_end else lines[:max_lines]
        for line in lines:
            m = rl.measure_text_ex(font, line, size, 0)
            rl.draw_text_ex(font, line, rl.Vector2(center_x - m.x / 2, y), size, 0, color)
            y += size * 1.12
        return y

    def _wrap(self, font, text, size, max_w):
        words, lines, cur = ascii_text(text).split(), [], ""
        for w in words:
            t = (cur + " " + w).strip()
            if rl.measure_text_ex(font, t, size, 0).x <= max_w:
                cur = t
            else:
                if cur:
                    lines.append(cur)
                while rl.measure_text_ex(font, w, size, 0).x > max_w and len(w) > 4:
                    w = w[:-4] + "..."       # one very long word: shorten it
                cur = w
        if cur:
            lines.append(cur)
        return lines

    def _draw_stop_button(self, W, u):
        """Top right while debating: tap to stop the debate and go back to normal chat."""
        label = "STOP DEBATE"
        size = 3.2 * u
        m = rl.measure_text_ex(self.font_b, label, size, 0)
        pad = 2.2 * u
        r = rl.Rectangle(W - m.x - 2 * pad - 1.6 * u, 1.6 * u, m.x + 2 * pad, m.y + 2.0 * u)
        self.stop_rect = rl.Rectangle(r.x - 2 * u, 0, W - r.x + 2 * u, r.y + r.height + 2 * u)
        rl.draw_rectangle_rounded(r, 0.5, 12, col(RED, 215))
        rl.draw_text_ex(self.font_b, label, rl.Vector2(r.x + pad, r.y + 1.0 * u), size, 0, col(WHITE))
        return r.x

    def _reset_zone(self, u):
        """Top-left corner where the RESET button appears when the mouse is over it."""
        return rl.Rectangle(0, 0, 22 * u, 11 * u)

    def _over_reset(self):
        return bool(self.reset_rect) and rl.check_collision_point_rec(rl.get_mouse_position(), self.reset_rect)

    def _draw_reset_button(self, u):
        """Small RESET button, top left, drawn only while the mouse hovers there."""
        self.reset_rect = self._reset_zone(u) if self.on_reset else None
        if not self._over_reset():
            return
        label = "RESET CHAT"
        size = 2.6 * u
        m = rl.measure_text_ex(self.font_b, label, size, 0)
        pad = 1.6 * u
        r = rl.Rectangle(1.6 * u, 1.6 * u, m.x + 2 * pad, m.y + 1.4 * u)
        pressed = rl.is_mouse_button_down(rl.MouseButton.MOUSE_BUTTON_LEFT)
        rl.draw_rectangle_rounded(r, 1.0, 12, col(self.color, 110 if pressed else 60))
        rl.draw_rectangle_rounded_lines_ex(r, 1.0, 12, max(1.0, 0.25 * u), col(self.color, 200))
        rl.draw_text_ex(self.font_b, label, rl.Vector2(r.x + pad, r.y + 0.7 * u), size, 0, col(WHITE, 230))

    def _draw_header(self, W, H, u):
        st = self.state
        self._draw_reset_button(u)
        left = 0
        right = W
        if st.mode == "debate" and self.on_stop_debate:
            right = self._draw_stop_button(W, u)
        else:
            self.stop_rect = None
        if st.mode == "debate":
            label = "DEBATE" + (f"  ·  {st.debate_topic}" if st.debate_topic else "")
            label = ascii_text(label).replace("·", "-")
            size = 3.8 * u
            room = 2 * min(W / 2 - left, right - W / 2) - 8 * u   # centred between the pill and the button
            while rl.measure_text_ex(self.font_b, label, size, 0).x > room and len(label) > 10:
                label = label[:-4] + "..."
            m = rl.measure_text_ex(self.font_b, label, size, 0)
            r = rl.Rectangle(W / 2 - m.x / 2 - 2.4 * u, 1.6 * u, m.x + 4.8 * u, m.y + 1.2 * u)
            rl.draw_rectangle_rounded(r, 1.0, 12, col(DEBATE, 230))
            rl.draw_text_ex(self.font_b, label, rl.Vector2(r.x + 2.4 * u, r.y + 0.6 * u), size, 0, col(BG))
        # BRAIN button, top right: shows the running model, tap to switch
        brain = getattr(st, "brain", "")
        if brain and self.on_brain and st.mode != "debate":
            switching = st.info.startswith(("switching brain", "warming up the new"))
            label = "BRAIN: " + ascii_text(brain) + ("  ..." if switching else "  >")
            size = 2.8 * u
            m = rl.measure_text_ex(self.font_b, label, size, 0)
            pad = 1.8 * u
            r = rl.Rectangle(W - m.x - 2 * pad - 1.6 * u, 1.6 * u, m.x + 2 * pad, m.y + 1.6 * u)
            # a generous touch target (fingers are bigger than the button)
            self.brain_rect = rl.Rectangle(r.x - 2 * u, 0, W - r.x + 2 * u, r.y + r.height + 2 * u)
            rl.draw_rectangle_rounded(r, 1.0, 12, col(self.color, 70 if switching else 40))
            rl.draw_rectangle_rounded_lines_ex(r, 1.0, 12, max(1.0, 0.25 * u), col(self.color, 180))
            rl.draw_text_ex(self.font_b, label, rl.Vector2(r.x + pad, r.y + 0.8 * u), size, 0, col(WHITE, 220))
        else:
            self.brain_rect = None
        tags = []
        if st.moving:
            tags.append("MOVING")
        if st.info:
            tags.append(st.info)
        elif getattr(st, "hint", "") and st.status in ("idle", "listening"):
            tags.append(st.hint)
        if tags:
            rl.draw_text_ex(self.font_r, ascii_text("  -  ".join(tags)), rl.Vector2(2 * u, H - 4.6 * u),
                            3.2 * u, 0, col(DIM))
        # bottom right: can it hear you right now, and which mic
        ear = getattr(st, "ear", "")
        mic = EAR_TEXT.get(ear, "")
        if mic:
            mic = mic.format(name=config.ROBOT_NAME)
            if getattr(st, "mic_name", ""):
                mic += f"  ({st.mic_name})"
            mic = ascii_text(mic)
            size = 2.8 * u
            m = rl.measure_text_ex(self.font_r, mic, size, 0)
            x = W - m.x - 2 * u
            rl.draw_text_ex(self.font_r, mic, rl.Vector2(x, H - 4.3 * u), size, 0,
                            col(LISTEN if ear in ("hearing", "listening") else DIM))
            if ear in ("hearing", "listening", "wake"):       # live mic level dot
                r = 0.6 * u + 0.9 * u * min(1.0, st.mic_level * 14)
                rl.draw_circle(int(x - 2 * u), int(H - 4.3 * u + m.y / 2), r, col(LISTEN, 220))

    def _heard_tag(self, now):
        """(tag, colour) for the words under the eyes: hearing now / sent where / ignored why."""
        st = self.state
        live = getattr(st, "heard_live", "")
        if live and now - getattr(st, "heard_live_t", 0) < 4.0:
            return "hearing...", NORMAL
        rows = list(getattr(st, "heard", ()))
        if not rows:
            return "", DIM
        last = rows[-1]
        if not last["text"]:                  # a sound with no words: show briefly
            if now - last["t"] < 3.0:
                return last["tag"] + (f" x{last['n']}" if last["n"] > 1 else ""), DIM
            rows = [r for r in rows if r["text"]]
            if not rows:
                return "", DIM
            last = rows[-1]
        if st.user_text.rstrip(" .\u2026") != last["text"].rstrip(" .\u2026"):
            return "", DIM                    # the words shown are not a heard phrase (robot debate)
        return last["tag"], HEARD_COLOR.get(last["kind"], DIM)

    def _draw_subtitles(self, W, H, u, now):
        """Under the eyes: what it heard (+ what it did with it), then its reply."""
        st = self.state
        y = H * 0.625
        cx, w = W / 2, W * 0.92
        tag, c = self._heard_tag(now)
        if tag:
            tag = ascii_text(tag)
            size = 2.6 * u
            m = rl.measure_text_ex(self.font_b, tag, size, 0)
            r = rl.Rectangle(cx - m.x / 2 - 1.4 * u, y, m.x + 2.8 * u, m.y + 0.6 * u)
            rl.draw_rectangle_rounded(r, 1.0, 10, col(c, 45))
            rl.draw_text_ex(self.font_b, tag, rl.Vector2(r.x + 1.4 * u, y + 0.3 * u), size, 0, col(c))
        y += 3.6 * u
        if st.user_text:
            y = self._text(self.font_r, f'"{st.user_text}"', 3.6 * u, col(mixc(DIM, WHITE, 0.3)),
                           cx, y, w, 2) + 0.5 * u
        if st.reply_text:
            self._text(self.font_b, st.reply_text, 4.4 * u, col(WHITE), cx, y, w, 3)


def render_preview(state, path, size=(800, 480), seconds=1.0):
    """Debug helper: render the face for `seconds` into a PNG (needs a display)."""
    face = FaceRL(state, lambda: None, lambda: None, fullscreen=False, size=size)
    rt = rl.load_render_texture(size[0], size[1])
    t_end = time.monotonic() + seconds
    while time.monotonic() < t_end:
        rl.begin_texture_mode(rt)
        face.draw(size[0], size[1], 1 / 60)
        rl.end_texture_mode()
        rl.begin_drawing(); rl.end_drawing()
    img = rl.load_image_from_texture(rt.texture)
    rl.image_flip_vertical(img)
    rl.export_image(img, path)
    rl.unload_image(img)
    rl.unload_render_texture(rt)
    rl.close_window()
