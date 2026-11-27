# /// script
# requires-python = ">=3.11"
# dependencies = ["ollama>=0.6.3"]
# ///
"""F3 · The output is probabilistic: the same prompt, ten times, for two tickets.

Run:  uv run patterns/forces/f3_same_prompt.py
"""
import os
from collections import Counter

import ollama

MODEL = os.environ.get("MODEL", "qwen3.5:9b")
TICKETS = [
    "The box was crushed and the machine has a crack on the side.",  # a person: returns
    "My order A-1006 arrived but the water filter is missing.",  # a person: shipping
]
PROMPT = ("Classify this support ticket as billing, shipping, technical, returns, "
          "account or other. Reply with one word.\n\nTicket: {ticket}")


def ask(ticket: str) -> str:
    """One call, with exactly the same prompt every time. Returns the word it chose."""
    prompt = PROMPT.format(ticket=ticket)
    response = ollama.chat(model=MODEL, messages=[{"role": "user", "content": prompt}],
                           think=False, options={"num_ctx": 8192})
    return response.message.content.strip(" .*").lower()


def and_list(items: list[str]) -> str:
    """'a', 'a and b', 'a, b and c': a list that reads well aloud."""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def report(ticket: str, answers: list[str]) -> str:
    """How many times each answer came out, told in a sentence."""
    counted = Counter(answers).most_common()
    counts = [f"{answer} {times} {'time' if times == 1 else 'times'}"
              for answer, times in counted]
    return f"Ticket: {ticket}\nTen identical calls answered {and_list(counts)}."


if __name__ == "__main__":
    for ticket in TICKETS:
        answers = [ask(ticket) for _ in range(10)]
        print(report(ticket, answers) + "\n")
