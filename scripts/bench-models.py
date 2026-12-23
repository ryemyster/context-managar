#!/usr/bin/env python3
"""Compare local Ollama models by context size: speed, memory, and correct answers.

Rubric (one row per model and prompt size)
  correct   right answers out of N. Each question asks what one function returns
            for given arguments. The function sits inside filler code that brings
            the prompt to the target size, and the expected value comes from
            running the function, so grading does not depend on a judge model.
  wait      median seconds from sending the prompt to the finished answer
  read      prompt tokens read per second
  write     output tokens generated per second
  memory    what Ollama reports for the loaded model, once per model

How to decide: drop any model that is clearly less accurate at the sizes you use
(the agent usually sends 1,000-5,000 tokens), then take the fastest one left.

Usage
  python3 scripts/bench-models.py qwen3.5:4b ornith-1.5-text:9b
  python3 scripts/bench-models.py MODEL... --sizes 1000 4000 --questions 6 --json out.json

Every model gets the same prompts. Close other users of Ollama first: a second
model on the GPU changes the timings, though not the answers.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import time
import urllib.request

CHARS_PER_TOKEN = 3.6
WORDS = "ledger cargo beacon harbor quartz meadow signal turbine lantern orchard copper glacier".split()
SCHEMA = {
    "type": "object",
    "properties": {"reason": {"type": "string", "maxLength": 400}, "answer": {"type": "string", "maxLength": 40}},
    "required": ["reason", "answer"],
    "additionalProperties": False,
}


def branch_order(rng: random.Random, name: str) -> tuple[str, str]:
    a, b, c, d = rng.sample(WORDS, 4)
    code = (
        f"def {name}(kind, urgent, count):\n"
        f"    if not urgent and kind != \"{a}\":\n        return \"{b}\"\n"
        f"    if kind == \"{a}\" or count > 10:\n        return \"{c}\" if urgent else \"{d}\"\n"
        f"    return \"{a}\"\n"
    )
    args = (rng.choice([a, b]), rng.choice([True, False]), rng.choice([3, 25]))
    return code, f"{name}{args!r}"


def conditional_choice(rng: random.Random, name: str) -> tuple[str, str]:
    a, b, c, d = rng.sample(WORDS, 4)
    code = (
        f"def {name}(source, archived=False):\n"
        f"    target = (\n        \"{a}\"\n        if source == \"{b}\"\n        else \"{c}\"\n    )\n"
        f"    if archived and target != \"{a}\":\n        target = \"{d}\"\n"
        f"    return target\n"
    )
    args = (rng.choice([b, c]), rng.choice([True, False]))
    return code, f"{name}{args!r}"


def loop_state(rng: random.Random, name: str) -> tuple[str, str]:
    a, b, c = rng.sample(WORDS, 3)
    code = (
        f"def {name}(items, limit):\n"
        f"    picked = \"{a}\"\n    for position, item in enumerate(items):\n"
        f"        if item == \"{b}\":\n            continue\n"
        f"        if position >= limit:\n            break\n"
        f"        picked = item\n    return picked\n"
    )
    items = [b, *rng.sample([w for w in WORDS if w != b], 3)]
    rng.shuffle(items)
    return code, f"{name}({items!r}, {rng.choice([1, 2, 3])})"


KINDS = [branch_order, conditional_choice, loop_state]


def filler(rng: random.Random, index: int) -> str:
    x, y, z = rng.sample(WORDS, 3)
    return (
        f"def {x}_{y}_{index}(value, scale={rng.randint(2, 9)}):\n"
        f"    \"\"\"Return the {z} total for a {x} value.\"\"\"\n"
        f"    if value is None:\n        return \"{z}\"\n"
        f"    return f\"{y}:{{value * scale + {rng.randint(1, 99)}}}\"\n"
    )


def question(size: int, number: int) -> tuple[str, str]:
    """(prompt of about size tokens, expected answer); the same for every model."""
    rng = random.Random(f"{size}-{number}")
    name = f"resolve_{rng.choice(WORDS)}_{number}"
    code, call = KINDS[number % len(KINDS)](rng, name)
    scope: dict = {}
    exec(code, scope)  # our own generated function
    expected = str(eval(call, scope))
    parts: list[str] = []
    while sum(map(len, parts)) < size * CHARS_PER_TOKEN - len(code) - 500:
        parts.append(filler(rng, len(parts)))
    parts.insert(int(len(parts) * rng.uniform(0.2, 0.8)), code)
    source = "\n\n".join(parts)
    return (
        f"Module {size}-{number}:\n\n{source}\n\nWhat exactly does this call return?\n{call}\n"
        "Work through the function step by step in \"reason\", then give only the returned text in \"answer\".",
        expected,
    )


def post(host: str, path: str, body: dict | None, timeout: float) -> dict:
    request = urllib.request.Request(
        host + path, json.dumps(body).encode() if body else None, {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def ask(args, model: str, prompt: str) -> tuple[dict, float]:
    started = time.monotonic()
    reply = post(args.host, "/api/chat", {
        "model": model, "stream": False, "think": False, "format": SCHEMA,
        "messages": [{"role": "user", "content": prompt}],
        "options": {"num_ctx": args.num_ctx, "temperature": 0, "num_predict": 600},
    }, args.timeout)
    return reply, time.monotonic() - started


def graded_answer(content: str) -> str:
    """The one word the model answered. Some models append stray text inside the
    string (turbine"}**Reason...); the answer itself is still clear, so it counts."""
    try:
        answer = json.loads(content)["answer"]
    except (ValueError, KeyError):
        return "(cut off)"
    word = re.match(r"[\s'\"]*([a-z]+)", answer)
    return word.group(1) if word else answer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--sizes", type=int, nargs="+", default=[1000, 2500, 5000, 7000], help="prompt tokens")
    parser.add_argument("--questions", type=int, default=6, help="questions per size")
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--host", default="http://127.0.0.1:11434")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--json", default="", help="also write every answer here")
    args = parser.parse_args()

    rows: list[dict] = []
    print(f"{'model':<24}{'tokens':>8}{'correct':>9}{'wait s':>8}{'read/s':>8}{'write/s':>9}")
    for model in args.models:
        ask(args, model, "Reply with ready.")  # load it, so no size pays for that
        for size in args.sizes:
            group = []
            for number in range(args.questions):
                prompt, expected = question(size, number)
                reply, seconds = ask(args, model, prompt)
                answer = graded_answer(reply["message"]["content"])
                group.append({
                    "model": model, "size": size, "question": number, "correct": answer == expected,
                    "answer": answer, "expected": expected, "seconds": seconds,
                    "prompt_tokens": reply.get("prompt_eval_count", 0),
                    "read_s": reply.get("prompt_eval_duration", 0) / 1e9,
                    "out_tokens": reply.get("eval_count", 0), "write_s": reply.get("eval_duration", 0) / 1e9,
                })
            rows += group
            total = lambda key: sum(row[key] for row in group)
            print(f"{model:<24}{total('prompt_tokens') // len(group):>8}"
                  f"{sum(row['correct'] for row in group):>6}/{len(group)}"
                  f"{statistics.median(row['seconds'] for row in group):>8.1f}"
                  f"{total('prompt_tokens') / max(total('read_s'), 1e-9):>8.0f}"
                  f"{total('out_tokens') / max(total('write_s'), 1e-9):>9.1f}", flush=True)
        for loaded in post(args.host, "/api/ps", None, 10).get("models", []):
            if loaded["name"] == model:
                print(f"{model:<24}memory {loaded['size'] / 1e9:.1f} GB")
        post(args.host, "/api/generate", {"model": model, "keep_alive": 0}, 60)  # free it for the next model
    if args.json:
        with open(args.json, "w") as handle:
            json.dump(rows, handle, indent=2)


if __name__ == "__main__":
    main()
