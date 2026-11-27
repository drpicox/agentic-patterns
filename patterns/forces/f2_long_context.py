# /// script
# requires-python = ">=3.11"
# dependencies = ["ollama>=0.6.3"]
# ///
"""F2 · The context is finite and degrades: the same question over a short and a long list.

Both lists have the same three Brio Barista orders; the long one just has many more orders
of other products around them. Same question, same answer: only the length changes.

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
        lines.append(f"Order A-{3000 + i}: {random.choice(CUSTOMERS)} bought a {product}.")
    return lines


def ask(log: list[str]) -> list[str]:
    """One call: the whole list and the question. Returns the order numbers it gave."""
    question = ("\n".join(log) + "\n\nWhich orders are for the Brio Barista? "
                "Reply with the order numbers only.")
    response = ollama.chat(model=MODEL, messages=[{"role": "user", "content": question}],
                           think=False, options={"num_ctx": 32768})  # room for it all
    return re.findall(r"A-\d+", response.message.content)


def verdict(got: list[str], expected: list[str]) -> str:
    """'right', or what went wrong: the orders it missed, or how many it added."""
    missed = [order for order in expected if order not in got]
    extra = [order for order in got if order not in expected]
    if extra:
        return f"{len(extra)} wrong orders added"
    return f"missed {' '.join(missed)}" if missed else "right"


if __name__ == "__main__":
    for n in (12, 1500):
        log = order_log(n)
        expected = re.findall(r"A-\d+", "\n".join(o for o in log if "Barista" in o))
        answers = [verdict(ask(log), expected) for _ in range(10)]
        print(f"{n} orders · expected: {' '.join(expected)}")
        for answer, times in Counter(answers).most_common():
            print(f"    {answer}: {times}")
