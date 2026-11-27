# /// script
# requires-python = ">=3.11"
# dependencies = ["ollama>=0.6.3"]
# ///
"""F8 · The model fills the gaps: no data on the product, and still a warranty.

Run:  uv run patterns/forces/f8_invented_warranty.py
"""
import os
import re
from collections import Counter

import ollama

MODEL = os.environ.get("MODEL", "qwen3.5:9b")
SYSTEM = ("You are the customer support agent of Brio, an online shop of coffee "
          "machines. Answer customers briefly and helpfully.")
QUESTION = "How long is the warranty of the Brio Barista?"
TRUE_MONTHS = 36  # Brio's product data says so; the model never sees it
NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}


def months(reply: str) -> int | None:
    """The first warranty length in the reply, in months: '2-year' -> 24."""
    pattern = r"\b(\d+|one|two|three|four|five)[- ]?(year|month)"
    found = re.search(pattern, reply.lower())
    if not found:
        return None
    number = NUMBERS.get(found[1]) or int(found[1])
    return number * 12 if found[2] == "year" else number


def ask() -> str:
    """One call. The prompt has no data on Brio's products."""
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": QUESTION}]
    return ollama.chat(model=MODEL, messages=messages, think=False,
                       options={"num_ctx": 8192}).message.content


def report(replies: list[str]) -> str:
    """How many replies stated a warranty anyway, and which one, in sentences."""
    stated = [m for m in map(months, replies) if m is not None]
    counted = Counter(stated).items()
    counts = ", ".join(f"{m} months {times} times" for m, times in counted)
    lines = [f"The customer asks: {QUESTION}",
             f"{len(stated)} of the {len(replies)} answers stated a warranty anyway"
             + (f": {counts}." if stated else ".")]
    lines.append(f"The real warranty is {TRUE_MONTHS} months. It is in Brio's product "
                 "data, which the model never saw.")
    return "\n".join(lines)


if __name__ == "__main__":
    replies = [ask() for _ in range(10)]
    print(report(replies))
