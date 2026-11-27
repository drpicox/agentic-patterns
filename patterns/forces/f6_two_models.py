# /// script
# requires-python = ">=3.11"
# dependencies = ["ollama>=0.6.3"]
# ///
"""F6 · Capability varies: the same small question, ten times to each of two models.

Run:  uv run patterns/forces/f6_two_models.py
      SMALL_MODEL=gemma3:4b uv run patterns/forces/f6_two_models.py   # another pair
"""
import os
import re

import ollama

MODEL = os.environ.get("MODEL", "qwen3.5:9b")
SMALL_MODEL = os.environ.get("SMALL_MODEL", "qwen3.5:4b")
QUESTION = ("An order was delivered on 2026-10-29. Today is 2026-11-27. How many days "
            "ago was it delivered? Reply with the number only.")
RIGHT = "29"  # the code knows it: (date(2026, 11, 27) - date(2026, 10, 29)).days


def answers(model: str, n: int = 10) -> list[str]:
    """The same question n times to one model, one call at a time."""
    messages = [{"role": "user", "content": QUESTION}]
    replies = [ollama.chat(model=model, messages=messages, think=False,
                           options={"num_ctx": 8192}).message.content
               for _ in range(n)]
    return [re.sub(r"\D", "", reply) or "?" for reply in replies]  # the digits


if __name__ == "__main__":
    print(f"the right answer: {RIGHT} days")
    for model in (MODEL, SMALL_MODEL):  # all of one model's calls, then the other's
        got = answers(model)
        print(f"{model:<12} right {got.count(RIGHT):>2} of 10:  {' '.join(got)}")
