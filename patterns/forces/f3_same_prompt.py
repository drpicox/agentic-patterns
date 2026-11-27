# /// script
# requires-python = ">=3.11"
# dependencies = ["ollama>=0.6.3"]
# ///
"""F3 · The output is probabilistic: the same prompt, ten calls, for two tickets.

Run:  uv run patterns/forces/f3_same_prompt.py
"""
import os
from collections import Counter

import ollama

MODEL = os.environ.get("MODEL", "qwen3.5:9b")
TICKETS = {  # from Brio's support inbox, with the category a person gave them
    "T-034": ("The box was crushed and the machine has a crack on the side.", "returns"),
    "T-040": ("My order A-1006 arrived but the water filter is missing.", "shipping"),
}
PROMPT = ("Classify this support ticket as billing, shipping, technical, returns, "
          "account or other. Reply with the category only.\n\nTicket: {text}")


def label(reply: str) -> str:
    """The first word, lower case, without punctuation: 'Returns.' -> 'returns'."""
    words = reply.split()
    return words[0].strip(".,;:!*\"'`").lower() if words else "(empty)"


def ask(text: str, n: int = 10) -> Counter:
    """The same messages n times, one call at a time, with the model's own sampling."""
    messages = [{"role": "user", "content": PROMPT.format(text=text)}]
    replies = [ollama.chat(model=MODEL, messages=messages, think=False,
                           options={"num_ctx": 8192}).message.content
               for _ in range(n)]
    return Counter(label(reply) for reply in replies)


if __name__ == "__main__":
    for ticket, (text, category) in TICKETS.items():
        answers = " · ".join(f"{name} ×{k}" for name, k in ask(text).most_common())
        print(f"{ticket}  {text}")
        print(f"       {answers}   (a person said: {category})")
