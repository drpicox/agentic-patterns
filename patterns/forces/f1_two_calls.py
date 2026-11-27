# /// script
# requires-python = ">=3.11"
# dependencies = ["ollama>=0.6.3"]
# ///
"""F1 · The model only knows what you send it: the second call can't see the first.

Run:  uv run patterns/forces/f1_two_calls.py
      MODEL=qwen3.5:4b uv run patterns/forces/f1_two_calls.py   # another model
"""
import os
import re

import ollama

MODEL = os.environ.get("MODEL", "qwen3.5:9b")
SYSTEM = "You are the support assistant of Brio, an online shop of coffee machines."
MESSAGES = ["Hi, I'm Laia. My order number is A-1002.", "What is my order number?"]


def ask(text: str) -> tuple[str, int]:
    """One call: the system prompt and one message. Nothing else reaches the model."""
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": text}],
        think=False,
        options={"num_ctx": 8192},  # always say how much context the model may read
    )
    return response.message.content, response.prompt_eval_count


def plain(text: str, sentences: int = 2) -> str:
    """A reply without markdown or emoji, cut to its first sentences: easy to hear."""
    text = "".join(c for c in text if ord(c) < 0x2190 or c in "€–—‘’“”…")
    text = " ".join(text.replace("*", "").replace("#", "").split())
    return " ".join(re.split(r"(?<=[.!?])\s+", text)[:sentences])


def report(replies: list[tuple[str, int]]) -> str:
    """The two calls, told in sentences, and what the second one shows."""
    lines = []
    for n, (said, (reply, tokens)) in enumerate(zip(MESSAGES, replies), start=1):
        lines += [f"Call {n}. The customer says: {said}",
                  f"The model answers: {plain(reply)}",
                  f"The model read {tokens} tokens, only this call's messages.", ""]
    knows = "mentions" if "1002" in replies[1][0] else "does not mention"
    lines.append(f"In call 2, the answer {knows} the order number A-1002.")
    return "\n".join(lines)


if __name__ == "__main__":
    replies = [ask(text) for text in MESSAGES]
    print(report(replies))
