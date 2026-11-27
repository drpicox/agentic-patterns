# /// script
# requires-python = ">=3.11"
# dependencies = ["ollama>=0.6.3"]
# ///
"""F2 · The context is finite and degrades: one question, a short list and a long one.

Both lists have the same three Brio Barista orders; the long one just has many more
orders of other products around them. Same question, same answer: only the length
changes.

Run:  uv run patterns/forces/f2_long_context.py
"""
import os
import random
import re
from collections import Counter

import ollama

MODEL = os.environ.get("MODEL", "qwen3.5:9b")
CUSTOMERS = ["Laia", "Marc", "Núria", "Jordi", "Anna", "Pere", "Arnau", "Mireia"]
OTHERS = ["Brio Classic", "Brio Mini", "Brio Drip", "Brio Milk"]


def order_log(n: int) -> list[str]:
    """n orders, one per line; three of them, spread out, are for the Brio Barista."""
    random.seed(21)  # the same list every time
    baristas = {n // 4, n // 2, 3 * n // 4}
    lines = []
    for i in range(n):
        product = "Brio Barista" if i in baristas else random.choice(OTHERS)
        customer = random.choice(CUSTOMERS)
        lines.append(f"Order A-{3000 + i}: {customer} bought a {product}.")
    return lines


def ask(log: list[str]) -> list[str]:
    """One call: the whole list and the question. Returns the order numbers it gave."""
    question = ("\n".join(log) + "\n\nWhich orders are for the Brio Barista? "
                "Reply with the order numbers only.")
    messages = [{"role": "user", "content": question}]
    response = ollama.chat(model=MODEL, messages=messages, think=False,
                           options={"num_ctx": 32768})  # room for it all
    return re.findall(r"A-\d+", response.message.content)


def verdict(got: list[str], expected: list[str]) -> str:
    """What happened in one call: it found all three, missed some, or added others."""
    missed = [order for order in expected if order not in got]
    extra = [order for order in got if order not in expected]
    if extra:
        if len(extra) == 1:
            return "it added 1 order that is not for the Barista"
        return f"it added {len(extra)} orders that are not for the Barista"
    return f"it missed {and_list(missed)}" if missed else "it found all three"


def and_list(items: list[str]) -> str:
    """'a', 'a and b', 'a, b and c': a list that reads well aloud."""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def report(n: int, expected: list[str], verdicts: list[str]) -> str:
    """One list's result, told in sentences."""
    lines = [f"With {n} orders, the Brio Barista orders are {and_list(expected)}."]
    for what, times in Counter(verdicts).most_common():
        word = "time" if times == 1 else "times"
        lines.append(f"{times} {word} out of {len(verdicts)}, {what}.")
    return "\n".join(lines)


if __name__ == "__main__":
    for n in (12, 1500):
        log = order_log(n)
        expected = re.findall(r"A-\d+", " ".join(o for o in log if "Barista" in o))
        verdicts = [verdict(ask(log), expected) for _ in range(10)]
        print(report(n, expected, verdicts) + "\n")
