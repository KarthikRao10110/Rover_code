"""Check the cloud brain and measure how fast it starts answering.

    .venv/bin/python -m tools.cloud_check          # 3 questions on each model
    .venv/bin/python -m tools.cloud_check -n 5

Uses the same client, settings and key as the robot (rover/config.py + rover/local_config.py).
Costs a fraction of a cent.
"""

import argparse
import statistics
import time

from rover import config, llm_claude

QUESTIONS = ["Hi! How are you today?", "Why is the sky blue?", "Tell me a fun fact about octopuses."]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=3, help="questions per model")
    args = ap.parse_args()

    via = f"Vercel AI Gateway ({config.AI_GATEWAY_URL})" if llm_claude.gateway() else "Anthropic API"
    print(f"cloud brain via {via}")
    t = time.monotonic()
    try:
        llm_claude.check()
    except llm_claude.CloudUnavailable as e:
        print(f"NOT WORKING: {e}")
        return 1
    print(f"key + connection ok ({(time.monotonic() - t) * 1000:.0f} ms)\n")

    c = llm_claude.ClaudeChatClient(log=print)
    system = f"You are {config.ROBOT_NAME}, a friendly robot. Everything you write is spoken aloud."
    for name, slot in (("chat", config.SLOT_CHAT), ("debate", config.SLOT_DEBATE)):
        firsts = []
        for i in range(args.n):
            q = QUESTIONS[i % len(QUESTIONS)]
            text, tm = "", {}
            for kind, val in c.stream([{"role": "system", "content": system}, {"role": "user", "content": q}],
                                      slot=slot, max_tokens=config.CLAUDE_MAX_TOKENS):
                if kind == "text":
                    text += val
                elif kind == "done":
                    tm = val["timings"]
            firsts.append(tm.get("ttft_s", 0))
            print(f"[{name} {tm.get('model')}] first word {tm.get('ttft_s', 0):.2f}s, "
                  f"whole reply {tm.get('total_s', 0):.1f}s, {tm.get('predicted_n')} tokens: {text[:70]!r}")
        print(f"  -> {name}: median first word {statistics.median(firsts):.2f}s\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
