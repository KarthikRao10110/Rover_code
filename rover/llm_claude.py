"""Cloud brain: the Claude API, behind the same interface as llm.ChatClient.

agent.py and robot_debate.py talk to the model in the OpenAI-style format llama-server uses
(system/user/assistant/tool messages, "function" tools). This client converts that to the Claude
Messages API on the way out and turns the streamed reply back into the same events:
    ("text", delta) ... ("tool_calls", [...]) ("done", {"text": ..., "timings": {...}})
so the rest of the code doesn't care which brain is running.

Speed choices (first word as early as possible):
  - streaming, one shared client (the HTTPS connection stays open between turns),
  - thinking off where the model allows it, effort low,
  - the system prompt, tools and conversation so far are cached by the API between turns.

Where it goes (CLOUD_PROVIDER in config.py):
  "vercel"     the Vercel AI Gateway's Anthropic-compatible Messages API (AI_GATEWAY_API_KEY),
               with the official Anthropic SDK pointed at it,
  "anthropic"  the Claude API directly (ANTHROPIC_API_KEY or an `ant auth login` profile).
Keys go in rover/local_config.py (not in git) or the environment.
"""

import json
import os
import re
import threading
import time
import uuid

from . import config

try:
    import anthropic
except ImportError:          # the local brains still work without the SDK installed
    anthropic = None


class CloudUnavailable(Exception):
    """The Claude API can't be reached (no internet, bad key, outage). The agent falls back
    to the local brain when this happens."""


_client = None
_client_lock = threading.Lock()


def available():
    """The SDK is installed (credentials are checked when it's first used)."""
    return anthropic is not None


def gateway():
    return getattr(config, "CLOUD_PROVIDER", "anthropic") == "vercel"


def gateway_key():
    """The AI Gateway key, or None. The "..." placeholder copied from local_config.example.py
    counts as missing (sending it got a refusal and a silent fall back to the local brain)."""
    key = getattr(config, "AI_GATEWAY_API_KEY", None) or os.environ.get("AI_GATEWAY_API_KEY") or ""
    key = key.strip()
    return key if key.strip(".") else None


def client():
    """One client for everything: requests reuse the same open HTTPS connection."""
    global _client
    with _client_lock:
        if _client is None:
            if anthropic is None:
                raise CloudUnavailable("the anthropic package isn't installed (pip install -r requirements.txt)")
            common = dict(
                timeout=anthropic.Timeout(config.CLAUDE_TIMEOUT_S, connect=config.CLAUDE_CONNECT_TIMEOUT_S),
                max_retries=1,       # a voice reply that needs several retries is too late anyway
            )
            if gateway():
                key = gateway_key()
                if not key:
                    raise CloudUnavailable("no AI_GATEWAY_API_KEY (put it in rover/local_config.py)")
                _client = anthropic.Anthropic(
                    api_key=key, base_url=config.AI_GATEWAY_URL,
                    # the same conversation keeps going to the same provider: its prompt cache hits
                    default_headers={"x-session-affinity": f"rover-{config.ROBOT_NAME.lower()}-{uuid.uuid4().hex[:12]}"},
                    **common)
            else:
                _client = anthropic.Anthropic(
                    api_key=getattr(config, "ANTHROPIC_API_KEY", None) or None,   # None = env / ant profile
                    **common)
        return _client


def wire_model(model):
    """The model ID as the provider wants it: the gateway names them "anthropic/claude-haiku-5.5"."""
    if not gateway() or "/" in model:
        return model
    return "anthropic/" + re.sub(r"-(\d+)-(\d+)$", r"-\1.\2", model)


def check():
    """Can the cloud brain answer? Raises CloudUnavailable if not (no internet, bad key...)."""
    try:
        if gateway():   # a 1-token reply (~$0.00001): checks the key, the model and the connection
            client().messages.create(model=wire_model(config.CLAUDE_MODEL_CHAT), max_tokens=1,
                                     messages=[{"role": "user", "content": "hi"}])
        else:           # free
            client().models.retrieve(config.CLAUDE_MODEL_CHAT)
    except CloudUnavailable:
        raise
    except Exception as e:
        raise CloudUnavailable(f"{type(e).__name__}: {e}") from e


# Settings a provider turned out not to accept (learned from a 400, so it's asked only once)
_unsupported = set()


def model_for_slot(slot):
    """Chat (and driving tools) on the fast model; debates on the stronger one."""
    if slot in (config.SLOT_DEBATE, config.SLOT_ROBOT_DEBATE):
        return config.CLAUDE_MODEL_DEBATE
    return config.CLAUDE_MODEL_CHAT


def _thinking(model):
    """Thinking off where the model allows it: no hidden reasoning before the first word."""
    if not config.CLAUDE_THINKING_OFF:
        return None
    if model.startswith("claude-haiku-5"):
        return {"type": "disabled"}          # allowed at effort high or below
    if model.startswith("claude-sonnet-5-5"):
        return {"type": "between_tools"}     # Sonnet 5.5's "off" (effort high or below)
    if model.startswith(("claude-sonnet-5", "claude-opus-4")):
        return {"type": "disabled"}
    return None                              # Opus 5.5 / Fable: can't be turned off; effort low keeps it short


def _forced_tool_ok(model):
    """Newer models reject a forced tool call (tool_choice "any"); they get a firm instruction instead."""
    return not model.startswith(("claude-opus-5-5", "claude-sonnet-5-5", "claude-fable", "claude-mythos"))


_ID_BAD = re.compile(r"[^a-zA-Z0-9_-]")


def _tool_id(i):
    return _ID_BAD.sub("_", str(i or "")) or "call"


_KEEP = {"text": ("type", "text"), "tool_use": ("type", "id", "name", "input"),
         "thinking": ("type", "thinking", "signature"), "redacted_thinking": ("type", "data")}


def _param(block):
    """A response content block -> the same block as a request parameter (only the fields the
    API accepts back)."""
    keys = _KEEP.get(block.type)
    if not keys:
        return None
    d = block.model_dump()
    return {k: d[k] for k in keys if d.get(k) is not None}


def convert_tools(tools):
    """OpenAI-style function tools -> Claude tools. (Tools come before the system prompt in the
    request, so the cache marker on the system prompt caches them too.)"""
    out = []
    for t in tools or []:
        f = t.get("function", t)
        out.append({"name": f["name"], "description": f.get("description", ""),
                    "input_schema": f.get("parameters") or {"type": "object", "properties": {}}})
    return out


class ClaudeChatClient:
    def __init__(self, cfg=None, log=print):
        self.cfg = cfg or {}
        self.log = log
        self._stream = None
        self._cancelled = False
        # assistant turns as Claude returned them, by tool-call id: sent back unchanged in the
        # tool loop (keeps any thinking blocks the API needs to see again)
        self._raw = {}

    # ---- same interface as llm.ChatClient ------------------------------------------------
    def cancel(self):
        self._cancelled = True
        s = self._stream
        if s is not None:
            try:
                s.close()
            except Exception:
                pass

    def stream(self, messages, tools=None, temperature=None, max_tokens=400, slot=None, tool_choice=None):
        """Yield ("text", delta) as tokens arrive, then ("tool_calls", [...]) if any,
        then ("done", {"text": full_text, "timings": {...}}). temperature is ignored: current
        Claude models don't accept sampling settings."""
        model = model_for_slot(slot)
        self._cancelled = False
        text, timings = [], {"finish_reason": None}
        t0 = time.monotonic()
        final = None
        for _attempt in range(4):
            kw = self._request(model, messages, tools, max_tokens, tool_choice)
            try:
                mgr = client().messages.stream(**kw)
                s = mgr.__enter__()          # sends the request
            except CloudUnavailable:
                raise
            except Exception as e:
                if self._cancelled:
                    return
                if self._relax(e):           # a setting this provider doesn't take: drop it, ask again
                    continue
                raise self._wrap(e) from e
            break
        else:
            raise CloudUnavailable("the cloud brain rejected every request shape")
        try:
            self._stream = s
            for ev in s:
                if self._cancelled:
                    break
                if ev.type == "text" and ev.text:
                    if not text:
                        timings["ttft_s"] = time.monotonic() - t0
                    text.append(ev.text)
                    yield "text", ev.text
            if not self._cancelled:
                final = s.get_final_message()
        except Exception as e:
            if self._cancelled:              # closing the stream from cancel() makes it throw
                return
            raise self._wrap(e) from e
        finally:
            self._stream = None
            try:
                mgr.__exit__(None, None, None)   # closes the connection's response
            except Exception:
                pass
        if self._cancelled or final is None:
            return

        u = final.usage
        cached = getattr(u, "cache_read_input_tokens", 0) or 0
        timings.update({
            "finish_reason": {"max_tokens": "length", "end_turn": "stop", "tool_use": "tool_calls",
                              "refusal": "refusal"}.get(final.stop_reason, final.stop_reason),
            "prompt_n": (u.input_tokens or 0) + cached + (getattr(u, "cache_creation_input_tokens", 0) or 0),
            "cached_n": cached,
            "predicted_n": u.output_tokens,
            "prompt_per_second": 0, "predicted_per_second": 0,
            "total_s": time.monotonic() - t0, "model": model,
        })
        if final.stop_reason == "refusal":
            self.log(f"[claude] refused: {getattr(final, 'stop_details', None)}")
        calls = [b for b in final.content if b.type == "tool_use"]
        if calls and final.stop_reason != "max_tokens":
            raw = [_param(b) for b in final.content]
            raw = [b for b in raw if b]
            out = []
            for b in calls:
                self._raw[b.id] = raw
                args = b.input if isinstance(b.input, dict) else {}
                out.append({"id": b.id, "name": b.name, "args": args, "raw": json.dumps(args)})
            if len(self._raw) > 64:
                for k in list(self._raw)[:-32]:
                    del self._raw[k]
            yield "tool_calls", out
        yield "done", {"text": "".join(text), "timings": timings}

    def warm_up_cached(self, system_prompt, tools, slot, model=None, log=print):
        """Nothing to load on the Pi. Just open the HTTPS connection now (a free request), so the
        first real question doesn't also pay for connecting."""
        self.warm_connection(force=True)
        return "connected"

    def warm_up(self, system_prompt=None, tools=None, slot=None):
        self.warm_connection(force=True)

    _last_warm = 0.0

    def warm_connection(self, force=False):
        """Keep the HTTPS connection to the API open: called when the user starts talking, so
        the reply request doesn't have to reconnect first after a quiet spell. Free (no tokens)."""
        now = time.monotonic()
        if not force and now - ClaudeChatClient._last_warm < config.CLAUDE_KEEPALIVE_S:
            return
        ClaudeChatClient._last_warm = now

        def run():
            try:
                if gateway():   # a small free page on the same host: opens the connection
                    import httpx2
                    client().get(f"/v1/models/{wire_model(config.CLAUDE_MODEL_CHAT)}/endpoints",
                                 cast_to=httpx2.Response)
                else:
                    client().models.retrieve(config.CLAUDE_MODEL_CHAT)
            except Exception as e:
                self.log(f"[claude] connection check failed: {e}")
        if force:
            run()
        else:
            threading.Thread(target=run, name="claude-keepalive", daemon=True).start()

    # ---- helpers -------------------------------------------------------------------------
    def _request(self, model, messages, tools, max_tokens, tool_choice):
        """The Messages API request (minus anything the provider said it doesn't support)."""
        system, msgs = self._convert(messages)
        kw = dict(model=wire_model(model), max_tokens=max(1, int(max_tokens)), messages=msgs)
        if "effort" not in _unsupported:
            kw["output_config"] = {"effort": config.CLAUDE_EFFORT}
        if system:
            sb = {"type": "text", "text": system}
            if "cache" not in _unsupported:
                sb["cache_control"] = {"type": "ephemeral"}   # system prompt + tools stay cached
            kw["system"] = [sb]
        if "cache" not in _unsupported:
            if gateway():   # the gateway places the conversation's cache breakpoint itself
                kw["extra_body"] = {"providerOptions": {"gateway": {
                    "caching": "auto", "order": list(config.AI_GATEWAY_ORDER or [])}}}
            else:
                kw["cache_control"] = {"type": "ephemeral"}   # cache the conversation so far
        th = _thinking(model)
        if th and "thinking" not in _unsupported:
            kw["thinking"] = th
        ctools = convert_tools(tools)
        if ctools:
            kw["tools"] = ctools
            if tool_choice == "required":
                if _forced_tool_ok(model):
                    kw["tool_choice"] = {"type": "any"}
                elif "system_turn" not in _unsupported:
                    msgs.append({"role": "system", "content":
                                 "You must call one of your tools now to do what the user asked."})
        return kw

    def _relax(self, e):
        """A 400 that names a setting: remember not to send it again and say so in the log."""
        if anthropic is None or not isinstance(e, anthropic.BadRequestError):
            return False
        msg = str(e).lower()
        for key, words in (("thinking", ("thinking", "between_tools", "disabled")),
                           ("effort", ("effort", "output_config")),
                           ("cache", ("cache_control", "provideroptions", "caching")),
                           ("system_turn", ("role 'system'", "role: system", "system role"))):
            if key not in _unsupported and any(w in msg for w in words):
                _unsupported.add(key)
                self.log(f"[claude] the provider doesn't accept '{key}' settings, sending without them ({e})")
                return True
        return False

    @staticmethod
    def _wrap(e):
        if anthropic is not None and isinstance(e, (anthropic.APIConnectionError, anthropic.APITimeoutError,
                                                    anthropic.AuthenticationError,
                                                    anthropic.PermissionDeniedError,
                                                    anthropic.InternalServerError, anthropic.RateLimitError)):
            return CloudUnavailable(f"{type(e).__name__}: {e}")
        if anthropic is not None and isinstance(e, anthropic.APIStatusError) and e.status_code >= 500:
            return CloudUnavailable(f"{type(e).__name__}: {e}")
        return e

    def _convert(self, messages):
        """OpenAI-style messages -> (system text, Claude messages). Tool calls become tool_use
        blocks, tool results become tool_result blocks in the next user turn, and consecutive
        messages of the same role are merged (the API wants user/assistant alternating)."""
        system = []
        out = []

        def add(role, blocks):
            if not blocks:
                return
            if out and out[-1]["role"] == role:
                prev = out[-1]["content"]
                # tool results must open the user turn that answers the tool calls
                if role == "user" and any(b.get("type") == "tool_result" for b in blocks):
                    out[-1]["content"] = [b for b in prev if b.get("type") == "tool_result"] + \
                        [b for b in blocks if b.get("type") == "tool_result"] + \
                        [b for b in prev if b.get("type") != "tool_result"] + \
                        [b for b in blocks if b.get("type") != "tool_result"]
                else:
                    prev.extend(blocks)
            else:
                out.append({"role": role, "content": list(blocks)})

        for m in messages:
            role, content = m.get("role"), m.get("content")
            if role == "system":
                if not out:
                    system.append(content or "")
                else:      # a note added mid-conversation (Claude supports system turns there)
                    out.append({"role": "system", "content": content or ""})
                continue
            if role == "user":
                if isinstance(content, str) and content.strip():
                    add("user", [{"type": "text", "text": content}])
            elif role == "tool":
                add("user", [{"type": "tool_result", "tool_use_id": _tool_id(m.get("tool_call_id")),
                              "content": str(content or "done")}])
            elif role == "assistant":
                tcs = m.get("tool_calls") or []
                raw = self._raw.get(tcs[0].get("id")) if tcs else None
                if raw is not None:          # exactly what Claude sent (incl. any thinking blocks)
                    add("assistant", [dict(b) for b in raw])
                    continue
                blocks = []
                if isinstance(content, str) and content.strip():
                    blocks.append({"type": "text", "text": content.strip()})
                for tc in tcs:
                    f = tc.get("function", {})
                    try:
                        args = json.loads(f.get("arguments") or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    blocks.append({"type": "tool_use", "id": _tool_id(tc.get("id")),
                                   "name": f.get("name", ""), "input": args if isinstance(args, dict) else {}})
                add("assistant", blocks)

        while out and out[0]["role"] != "user":      # must start with the user
            out.pop(0)
        while out and out[-1]["role"] == "assistant":   # and must not end on the assistant (no prefill)
            out.pop()
        return "\n\n".join(s for s in system if s), out
