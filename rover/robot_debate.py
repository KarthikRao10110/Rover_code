"""Robot vs robot debate, coordinated over the network (rover/link.py).

The host (the robot you asked) picks the sides, tells the other robot, announces the topic and
opens. Turns alternate: host opening, guest opening, rebuttals..., host closing, guest closing,
then the host wraps up. Each robot has ROBOT_DEBATE_ROUNDS turns.

Only one robot talks at a time, and nobody waits longer than needed:
  1. my reply streams out of the LLM;
  2. as soon as it's fully written I send the text ("turn") so the other robot can start
     thinking about its answer while I'm still speaking;
  3. when I finish speaking I send "spoken" - only then does the other robot start talking.
The exact text goes over the network, so speech recognition errors can't derail the debate.

A message can get lost when the Bluetooth link hiccups. Then both robots used to wait for each
other (four minutes) or one gave up alone while the other kept waiting. Now a robot that hears
nothing for a while asks the other one where it is ("status"): a turn or "spoken" it missed is
picked up from the answer, and if the other robot has left the debate it stops too. Every end of
a debate is sent to the other robot.
"""

import random
import re
import threading
import time

from . import config
from .tts import clean_for_speech

TURN_TIMEOUT_S = 240      # longest wait for the other robot to finish its turn (it keeps answering "status")
PROBE_AFTER_S = 12        # no message for this long while I wait -> ask the other robot where it is
GIVE_UP_S = 75            # no sign of life (no message, no answer to "status") for this long -> give up
VERDICT_WINDOW_S = 60     # after the debate: this long to hear who won (both robots hear everything)

RE_WIN = re.compile(r"\b(won|win|wins|winner|winning|victory|victorious|champion|beat|better|best)\b", re.I)
RE_TIE = re.compile(r"\b(tie|tied|draw|both|neither|nobody|no one|even|equal|same)\b", re.I)
RE_YOU_WON = re.compile(r"\byou\b\W*(?:\w+\W+){0,2}?(won|win|are the winner|were better|beat)\b", re.I)


def _names_re(names):
    return re.compile(r"\b(" + "|".join(map(re.escape, names)) + r")\b", re.I)


def judge(text, me_re, peer_re):
    """Who did the user say won? 'me', 'peer', 'tie', '?' (a verdict, but unclear) or None (not a verdict).
    'Nova won' / 'Lyra, Nova won' -> that name. 'Lyra, you won' -> the robot addressed.
    'you both won' / 'it's a tie' -> tie."""
    win, tie = RE_WIN.search(text), RE_TIE.search(text)
    if tie and (win or re.search(r"\b(tie|tied|draw)\b", text, re.I)):
        return "tie"
    if not win:
        return None
    # the name closest before the win word: "Nova won", "Lyra, Nova won", "I think Lyra was better"
    you = RE_YOU_WON.search(text)
    if not (you and you.start() < win.start() + 1):
        before = [("me", m.end()) for m in me_re.finditer(text[:win.start()])]
        before += [("peer", m.end()) for m in peer_re.finditer(text[:win.start()])]
        if before:
            who, end = max(before, key=lambda x: x[1])
            if len(text[end:win.start()].split()) <= 3:
                return who
    me, peer = me_re.search(text), peer_re.search(text)
    if RE_YOU_WON.search(text):          # "you won": the robot named first (the one addressed)
        if me and (not peer or me.start() < peer.start()):
            return "me"
        if peer:
            return "peer"
        return "me"                      # "you won", said right after I asked
    if me and not peer:
        return "me"
    if peer and not me:
        return "peer"
    return "?"


WIN_LINES = ["Yes! Thank you! {peer} made me work really hard for that one.",
             "Thank you so much! That was a tough one, good debate {peer}."]
LOSE_LINES = ["Fair enough, well done {peer}! I'll get you next time.",
              "Okay, I'll admit it, {peer} was good today. Congratulations!"]
TIE_LINES = ["A tie! I'll take that. Good debate, {peer}.",
             "A draw, that sounds fair to me. Nice one, {peer}."]


def split_clauses(sentence, min_words=4):
    """'Honestly, Nova, that sounds nice, but kids need play.' -> pieces at commas/semicolons,
    each at least min_words long. Small pieces render fast, so speech can start sooner and the
    rest is rendered while the first part is playing (Kokoro is only a bit faster than real time)."""
    parts = [p for p in re.split(r"(?<=[,;:])\s+", sentence.strip()) if p]
    out = []
    for p in parts:
        if out and (len(out[-1].split()) < min_words or len(p.split()) < min_words):
            out[-1] += " " + p
        else:
            out.append(p)
    return out or [sentence]


def other(side):
    return "against" if side == "for" else "for"


class RobotDebate:
    def __init__(self, agent):
        self.agent = agent
        self.active = False
        self.thinking = False          # generating a turn (the face shows "thinking")
        self.topic = ""
        self.side = ""
        self.rounds = config.ROBOT_DEBATE_ROUNDS
        self.host = False
        self.history = []
        self._gen = 0                  # bumps on stop(); stale threads quit
        self._cond = threading.Condition()
        self._spoken = -1              # highest turn number the other robot finished speaking
        self._last_heard = 0.0
        self._lock = threading.Lock()
        self._verdict_until = 0.0      # after a debate: waiting for the audience to say who won
        self._verdict_host = False
        self.peer_said = []            # the other robot's turns (its mic-heard words are ignored)
        self._got_turns = set()        # turn numbers received from the other robot (a resend is ignored)
        self._my_turn = (-1, "")       # my latest turn (number, text), for the other robot's "status"
        self._my_spoken = -1           # my latest turn that finished playing
        self._wrapping = False         # the host's wrap-up has started (only once)
        self._ended = ""               # why my last debate ended ("finished", "timeout", ...)
        self.after_stop = None         # called after a debate ends (main.py: give the mic back)

    # ---- after the debate: who won? ------------------------------------------------------
    def open_verdict(self, host):
        self._verdict_until = time.monotonic() + VERDICT_WINDOW_S
        self._verdict_host = host
        self.log(f"waiting for the verdict ({'I ask' if host else config.PEER_NAME + ' asks'})")

    def verdict_open(self):
        return time.monotonic() < self._verdict_until

    def close_verdict(self):
        self._verdict_until = 0.0

    def hear_verdict(self, text):
        """Something was heard right after a debate. Returns True if it was handled here (a
        verdict, or the other robot's voice), False to treat it as a normal message.
        Both robots hear the user, so only the host answers the verdict, then tells the guest."""
        from .agent import RE_WAKE, RE_PEER
        result = judge(text, RE_WAKE, RE_PEER)
        st = self.agent.state
        if not self._verdict_host:
            if result is not None or re.search(r"\b(debate|decide|who)\b", text, re.I):
                st.log_heard(text, f"ignored: {self.peer} handles the verdict", "ignored")
                return True
            if RE_WAKE.search(text):       # clearly talking to me about something else
                self.close_verdict()
                return False
            st.log_heard(text, "ignored: waiting for the verdict", "ignored")
            return True
        if result is None:                 # the user moved on to something else
            self.close_verdict()
            return False
        sp = self.agent.speaker
        st.user_text = text
        if result == "?":
            st.log_heard(text, "verdict: unclear, asking again", "sent")
            sp.new_turn()
            sp.say(f"Sorry, who won, me or {self.peer}?")
            self._verdict_until = time.monotonic() + VERDICT_WINDOW_S
            return True
        self.close_verdict()
        st.log_heard(text, f"verdict: {result}", "sent")
        self.log(f"verdict: {result} ({text!r})")
        lines = {"me": WIN_LINES, "peer": LOSE_LINES, "tie": TIE_LINES}[result]
        sp.new_turn()
        sp.say(random.choice(lines).format(peer=self.peer))
        winner = {"me": "host", "peer": "guest", "tie": "tie"}[result]

        def tell_peer():                    # the other robot answers once I've finished
            time.sleep(0.3)
            sp.wait(20)
            time.sleep(0.3)
            self.agent.link.send({"type": "verdict", "winner": winner}, tries=2)
        threading.Thread(target=tell_peer, name="debate-verdict", daemon=True).start()
        self.agent._awake_until = time.monotonic() + config.WAKE_WINDOW_S
        return True

    @property
    def peer(self):
        return config.PEER_NAME or "the other robot"

    @property
    def total(self):
        return 2 * self.rounds

    def log(self, msg):
        self.agent.log(f"[robot debate] {msg}")

    # ---- starting / stopping ---------------------------------------------------------
    def start_as_host(self, topic, side="for", rounds=None):
        link = self.agent.link
        if not (link and link.configured()):
            return "error: I don't know where the other robot is. Set PEER_NAME and PEER_BT_MAC in local_config.py."
        topic = (topic or "").strip(" .?!")
        if not topic:                      # (voice requests are confirmed in agent.py first)
            return "error: I need a topic first. What should we debate about?"
        if self.active:
            return "error: We're already debating."
        side = side if side in ("for", "against") else "for"
        rounds = int(rounds or config.ROBOT_DEBATE_ROUNDS)
        reply = link.send({"type": "start", "topic": topic, "side": other(side), "rounds": rounds,
                           "from": config.ROBOT_NAME})
        if not reply:
            return f"error: I can't reach {self.peer}. Is it switched on, paired, and close enough for Bluetooth?"
        if not reply.get("ok"):
            return f"error: {self.peer} can't debate right now ({reply.get('error', 'busy')})."
        self._begin(topic, side, rounds, host=True)
        sp = self.agent.speaker
        sp.new_turn()
        sp.say(f"Debate time on {topic}, I argue {side} and {self.peer} argues {other(side)}.")
        self._spawn(0, None)
        return f"ok: debate started, I argue {side}"

    def _begin(self, topic, side, rounds, host):
        a = self.agent
        if a.rover:
            a.rover.stop()
        if not host and a.busy():          # the other robot started it: drop what I was doing
            a.interrupt("robot debate starting")
        with self._lock:
            self._gen += 1
            self.active, self.topic, self.side, self.rounds, self.host = True, topic, side, rounds, host
            self.history = []
            self.peer_said, self._got_turns = [], set()
            self._my_turn, self._my_spoken, self._wrapping = (-1, ""), -1, False
        with self._cond:
            self._spoken = -1
        self._last_heard = time.monotonic()
        st = a.state
        st.mode = "debate"
        st.debate_topic = f"{topic}  ({config.ROBOT_NAME}: {side.upper()})"
        st.robot_side = side
        st.user_text = ""
        a._update_hint()
        self.log(f"started as {'host' if host else 'guest'}: '{topic}', my side {side}, {rounds} rounds")
        threading.Thread(target=self._watchdog, args=(self._gen,), name="debate-watchdog", daemon=True).start()

    def stop(self, notify_peer=False, reason="stopped"):
        if not self.active:
            return
        with self._lock:
            self._gen += 1
            self.active = False
            self.thinking = False
            self._ended = reason
        with self._cond:
            self._cond.notify_all()
        a = self.agent
        a.llm.cancel()
        if notify_peer and a.link:
            threading.Thread(target=a.link.send, args=({"type": "end", "reason": reason},),
                             kwargs={"tries": 2}, daemon=True).start()
        st = a.state
        st.mode = "normal"
        st.debate_topic = st.robot_side = ""
        a._update_hint()
        self.log(f"ended ({reason})")
        if self.after_stop:
            try:
                self.after_stop()
            except Exception as e:
                self.log(f"after-stop hook failed: {e}")

    def _watchdog(self, gen):
        started = last_probe = time.monotonic()
        reached = True                      # did the other robot answer the last "status"?
        while self.active and gen == self._gen:
            time.sleep(2)
            now = time.monotonic()
            if self.agent.speaker.speaking() or self.thinking:
                self._last_heard = now
                started = now
                continue
            quiet = now - self._last_heard
            if quiet > PROBE_AFTER_S and now - last_probe > PROBE_AFTER_S:
                last_probe = now
                reached = self._probe(gen)
                if not self.active or gen != self._gen:
                    return
            if now - self._last_heard > GIVE_UP_S or now - started > TURN_TIMEOUT_S:
                why = "isn't answering" if reached else "can't be reached"
                self.log(f"no sign of the other robot for {now - self._last_heard:.0f}s ({why}), giving up")
                self.agent.speaker.say(f"{self.peer} isn't answering, so let's stop here." if reached else
                                       f"I lost contact with {self.peer}, so let's stop here.")
                self.stop(notify_peer=True, reason="timeout")

    def _probe(self, gen):
        """Ask the other robot where it is in the debate. Picks up a turn or "spoken" message
        that got lost, and stops if it has left the debate. Returns True if it answered."""
        r = self.agent.link.send({"type": "status"}, tries=1, timeout=6.0)
        if not r or gen != self._gen or not self.active:
            return bool(r)
        if not r.get("debating") and r.get("topic") == self.topic and r.get("ended") == "finished":
            self.log(f"{self.peer} finished the debate (its message was lost)")
            self.stop(reason="finished")     # it is asking the audience who won
            self.open_verdict(host=False)
            return True
        if not r.get("debating") or r.get("topic") != self.topic:
            self.log(f"{self.peer} is not in this debate any more ({r}), stopping")
            self.agent.speaker.say(f"{self.peer} has left the debate, so let's stop here.")
            self.stop(reason=f"{self.peer} left the debate")
            return True
        t, text = r.get("turn", -1), r.get("text") or ""
        if isinstance(t, int) and t >= 0 and text and t not in self._got_turns:
            self.log(f"picked up {self.peer}'s turn {t} (its message was lost)")
            self._got_turn(t, text)
        sp = r.get("spoken", -1)
        if isinstance(sp, int) and sp > self._spoken:
            self.log(f"picked up that {self.peer} finished turn {sp} (its message was lost)")
            self._got_spoken(sp)
        if r.get("busy"):                   # thinking or talking: alive, keep waiting
            self._last_heard = time.monotonic()
        return True

    # ---- messages from the other robot (link thread) ------------------------------------
    def on_message(self, msg):
        kind = msg.get("type")
        if kind == "host":            # tools/debate.py on this machine: start a debate
            r = self.agent.start_robot_debate(msg.get("topic", ""), msg.get("side", "for"))
            return {"ok": r.startswith("ok"), "message": r}
        if kind == "stop":            # tools/debate.py --stop
            self.agent.interrupt("debate stopped from the command line")
            return {"ok": True}
        if kind == "verdict":         # the host heard who won: react to it
            self.close_verdict()
            w = msg.get("winner")
            lines = {"guest": WIN_LINES, "host": LOSE_LINES, "tie": TIE_LINES}.get(w)
            if lines and not self.active:
                sp = self.agent.speaker
                sp.new_turn()
                sp.say(random.choice(lines).format(peer=self.peer))
                self.log(f"verdict from {self.peer}: {w}")
            return {"ok": True}
        if kind == "start":
            self.close_verdict()
            if self.active:
                return {"ok": False, "error": "already debating"}
            if self.agent.switching:
                return {"ok": False, "error": "switching brains, try again in a minute"}
            self._begin(msg.get("topic", ""), msg.get("side", "against"),
                        int(msg.get("rounds") or config.ROBOT_DEBATE_ROUNDS), host=False)
            return {"ok": True}
        if kind == "status":          # the other robot heard nothing for a while: where am I?
            return {"ok": True, "debating": self.active, "topic": self.topic, "ended": self._ended,
                    "turn": self._my_turn[0],
                    "text": self._my_turn[1], "spoken": self._my_spoken,
                    "busy": bool(self.active and (self.thinking or self.agent.speaker.speaking()))}
        if not self.active:
            return {"ok": False, "error": "not debating"}
        self._last_heard = time.monotonic()
        if kind == "turn":
            self._got_turn(int(msg.get("turn", 0)), msg.get("text", ""))
        elif kind == "spoken":
            self._got_spoken(int(msg.get("turn", 0)))
        elif kind == "end":
            finished = msg.get("reason") == "finished"
            if not finished:
                self.agent.speaker.cancel()
                self.agent.speaker.say(f"{self.peer} stopped the debate.")
            self.stop(reason=msg.get("reason", "ended by the other robot"))
            if finished:
                self.open_verdict(host=False)
        return {"ok": True}

    def _got_turn(self, t, text):
        """The other robot's turn t (a message, or picked up by _probe). A resend is ignored: a
        reply lost on the way back made the sender retry, and the turn was answered twice."""
        with self._lock:
            if t in self._got_turns:
                return
            self._got_turns.add(t)
            self.peer_said = (self.peer_said + [text])[-4:]
        self.agent.state.user_text = f"{self.peer}: {text}"
        if t + 1 < self.total:
            self._spawn(t + 1, text)

    def _got_spoken(self, t):
        with self._cond:
            self._spoken = max(self._spoken, t)
            self._cond.notify_all()
        if t == self.total - 1 and self.host:
            with self._lock:
                if self._wrapping:
                    return
                self._wrapping = True
            threading.Thread(target=self._wrap_up, daemon=True).start()

    # ---- taking a turn -----------------------------------------------------------------
    def _spawn(self, t, opponent_text):
        threading.Thread(target=self._take_turn, args=(t, opponent_text, self._gen),
                         name=f"debate-turn-{t}", daemon=True).start()

    def _pieces(self, sentence):
        """Kokoro is slow, so it speaks in clauses; Piper renders a whole sentence fast enough,
        and a whole sentence sounds more natural (one intonation, no cut at each comma)."""
        if getattr(self.agent.speaker, "kokoro", None) is not None:
            return split_clauses(sentence)
        return [sentence]

    def _part(self, t):
        k = t // 2                         # my own turn number (0-based)
        if k == 0:
            return "opening statement" + (f"; also answer what {self.peer} just said" if t == 1 else
                                          "; you speak first")
        if k >= self.rounds - 1:
            return "closing statement"
        return f"rebuttal {k} of {self.rounds - 2}"

    def _message(self, t, opponent_text):
        # each side spelled out as a sentence: with just "FOR"/"AGAINST" the model sometimes argued the wrong side
        mine = (f"YES, {self.topic}" if self.side == "for" else f"NO, it's wrong that {self.topic}")
        theirs = (f"NO, it's wrong that {self.topic}" if self.side == "for" else f"YES, {self.topic}")
        note = (f"[debate: topic \"{self.topic}\"; YOU ARGUE: \"{mine}\"; {self.peer} argues: \"{theirs}\"; "
                f"this turn: {self._part(t)}]")
        if opponent_text:
            return f"{self.peer} said: \"{opponent_text}\"\n{note}"
        return f"The moderator asks you to begin.\n{note}"

    def _may_speak(self, t, gen, timeout=None):
        """Wait until the other robot has finished speaking its previous turn."""
        with self._cond:
            return self._cond.wait_for(lambda: gen != self._gen or self._spoken >= t - 1, timeout)

    def _take_turn(self, t, opponent_text, gen):
        try:
            self._speak_turn(t, opponent_text, gen)
        finally:
            self.agent.speaker.release()     # (no-op unless this turn held the speaker open)

    def _speak_turn(self, t, opponent_text, gen):
        from .agent import (split_sentences, RE_TOOL_LEAK, turn_complete, finish_cut_sentence, strip_label,
                            cap_turn, DEBATE_MIN_WORDS)
        a, sp = self.agent, self.agent.speaker
        self.history.append({"role": "user", "content": self._message(t, opponent_text)})
        convo = self.history[-8:]
        while convo and convo[0]["role"] != "user":
            convo = convo[1:]
        messages = [{"role": "system", "content": a.system_prompt("robot_debate")}] + convo
        self.thinking = True
        pending, said, buf, first = [], [], "", True
        t0 = time.monotonic()
        finish = None

        def flush():
            if pending and gen == self._gen and self._spoken >= t - 1:
                if not said:
                    sp.new_turn()
                # one open speaker stream for the whole turn: if the next sentence came a moment
                # late, the stream used to close and reopen between sentences (a gap, a clipped
                # first word, and a call/music mode switch when the speaker's mic is in use)
                sp.hold()
                for s in pending:
                    for c in self._pieces(s):
                        sp.say(c)
                said.extend(pending)
                pending.clear()

        cloud = a.cloud
        limit = config.DEBATE_TURN_MAX_WORDS

        def room():                  # words this turn may still use
            return max(DEBATE_MIN_WORDS, limit - len(" ".join(said + pending).split()))
        try:
            # one short sentence per turn on either brain (long turns dragged and the speaker
            # stuttered more); max_tokens leaves headroom, the turn is cut at its sentence end
            for kind, val in a.llm.stream(messages, slot=config.SLOT_ROBOT_DEBATE, temperature=0.8,
                                          max_tokens=int(limit * 2.5) + 20 if cloud
                                          else int(config.ROBOT_DEBATE_WORDS * 4)):
                if gen != self._gen:
                    a.llm.cancel()
                    return
                if kind == "text":
                    buf += val
                    sentences, buf = split_sentences(buf, first, clauses=False)
                    done = False
                    for s in sentences:
                        if not said and not pending:
                            s = strip_label(s)    # no "Nova: ..." label / own name in front
                        if s and not RE_TOOL_LEAK.search(s):
                            if len(s.split()) > room():
                                s, done = cap_turn(s, room()), True   # one long sentence: cut it short
                            pending.append(s)
                            first = False
                            if done or turn_complete(said + pending):
                                done = True       # one sentence per turn (a short lead-in doesn't count)
                                break
                    if not done and len(" ".join(said + pending + [buf]).split()) > limit:
                        tail = buf.strip() if (said or pending) else strip_label(buf.strip())
                        cut = cap_turn(tail, room()) if tail else ""
                        if cut and not RE_TOOL_LEAK.search(cut):
                            pending.append(cut)   # the sentence being written ran too long: end it here
                        buf, done = "", True
                    if cloud:            # my turn to talk already: speak each sentence as it's written
                        flush()
                    if done:             # speak the whole turn at once (no gap mid-turn)
                        flush()
                        a.llm.cancel()
                        buf = ""
                        break
                elif kind == "done":
                    finish = (val.get("timings") or {}).get("finish_reason")
                    tm = val.get("timings") or {}
                    if cloud:
                        self.log(f"turn {t}: first word {tm.get('ttft_s', 0):.2f}s, "
                                 f"{tm.get('predicted_n', '?')} tok in {time.monotonic() - t0:.1f}s")
                    else:
                        self.log(f"turn {t}: gen {tm.get('predicted_n', '?')} tok @ "
                                 f"{tm.get('predicted_per_second', 0):.1f}/s in {time.monotonic() - t0:.0f}s")
        except Exception as e:
            self.log(f"LLM error: {e}")
        finally:
            self.thinking = False
        if gen != self._gen:
            return
        tail = buf.strip()
        if not said and not pending:
            tail = strip_label(tail)
        if clean_for_speech(tail):
            if re.search(r"[.!?]$", tail) or finish != "length":
                pending.append(tail if re.search(r"[.!?]$", tail) else tail + ".")
            else:   # cut off by the token limit mid-sentence: end it neatly instead of dropping it
                cut = finish_cut_sentence(tail)
                if cut:
                    pending.append(cut)
            if pending and len(" ".join(said + pending).split()) > limit:
                pending[-1] = cap_turn(pending[-1], max(DEBATE_MIN_WORDS, limit - len(" ".join(said).split())))
        text = " ".join(said + pending).strip() or "I'll let my previous points stand."
        if not said and not pending:
            pending.append(text)
        self.history.append({"role": "assistant", "content": text})
        self.log(f"turn {t} ({self._part(t)}): {text}")

        # let the other robot start thinking now, while I'm still talking. If the message is lost
        # (a Bluetooth hiccup), carry on: the other robot asks for it ("status") when it hears
        # nothing, and the watchdog ends the debate on both robots if it's really gone. Giving up
        # here used to end the debate on this robot only, leaving the other one waiting.
        self._my_turn = (t, text)
        if t + 1 < self.total and not a.link.send({"type": "turn", "turn": t, "text": text}):
            self.log(f"turn {t} didn't reach {self.peer}; it will pick it up when it asks")
        # render my audio now, clause by clause, while the other robot is still talking; when it
        # stops I start at once with what's ready and the rest is rendered while I'm speaking
        pieces = [c for s in pending for c in self._pieces(s)]
        clips = []
        while pieces and len(clips) < len(pieces) and self._spoken < t - 1 and gen == self._gen:
            clips.append(sp.synth(pieces[len(clips)]))
        if not self._may_speak(t, gen, timeout=TURN_TIMEOUT_S) or gen != self._gen:
            return
        if pieces:
            if not said:
                sp.new_turn()
            sp.hold()
            for c in clips:
                sp.play(c)
            for c in pieces[len(clips):]:
                sp.say(c)
            said.extend(pending)
            pending.clear()
        flush()
        sp.release()                        # the whole turn is queued: let it finish and close
        time.sleep(0.3)
        while sp.speaking() and gen == self._gen:
            time.sleep(0.1)
        if gen != self._gen:
            return
        time.sleep(0.4)                     # a natural pause before the other robot answers
        self._my_spoken = t
        if not a.link.send({"type": "spoken", "turn": t}):   # after the last turn the host wraps up
            self.log(f"'spoken {t}' didn't reach {self.peer}; it will pick it up when it asks")

    def _wrap_up(self):
        if not self.active:
            return
        sp = self.agent.speaker
        while sp.speaking():
            time.sleep(0.1)
        # tell the other robot first, so it doesn't take my question as something said to it
        self.agent.link.send({"type": "end", "reason": "finished"}, tries=2)
        self.stop(reason="finished")
        self.open_verdict(host=True)
        sp.new_turn()
        sp.say(f"And that's the end of our debate! So, who won, me or {self.peer}?")
