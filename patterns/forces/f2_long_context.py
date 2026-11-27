# /// script
# requires-python = ">=3.11"
# dependencies = ["ollama>=0.6.3"]
# ///
"""F2 · The context is finite and degrades: the same question over a short and a long log.

The model counts the Brio Barista orders in Brio's order log: first 12 orders, then 300.
Nothing is cut (the window is big enough for both): the long log is simply read worse.

Run:  uv run patterns/forces/f2_long_context.py
"""
import os
import random
import re

import ollama

MODEL = os.environ.get("MODEL", "qwen3.5:9b")
PRODUCTS = [("Brio Classic", 249.00), ("Brio Barista", 549.00), ("Brio Mini", 89.00),
            ("Brio Drip", 69.00), ("Brio Milk", 59.00)]
CUSTOMERS = ["Laia Puig", "Marc Soler", "Núria Vidal", "Jordi Camps", "Anna Roca",
             "Pere Vila", "Arnau Mas", "Mireia Font", "Quim Bosch", "Sílvia Ros"]


def order_log(n: int) -> list[str]:
    """n orders, one per line, always the same ones (a fixed seed)."""
    rng = random.Random(21)
    lines = []
    for i in range(n):
        product, price = rng.choice(PRODUCTS)
        customer, day = rng.choice(CUSTOMERS), rng.randint(1, 26)
        lines.append(f"A-{3000 + 7 * i} · {customer} · {product} · {price:.2f} EUR"
                     f" · 2026-11-{day:02d}")
    return lines


def ask(log: list[str]) -> tuple[str, int]:
    """One call: the whole log and the question. Returns the reply and the tokens read."""
    question = ("Brio's order log:\n\n" + "\n".join(log) + "\n\nHow many orders in "
                "this log are for the Brio Barista? Reply with the number only.")
    response = ollama.chat(model=MODEL, messages=[{"role": "user", "content": question}],
                           think=False, options={"num_ctx": 16384})  # room for all of it
    return response.message.content, response.prompt_eval_count


if __name__ == "__main__":
    for n in (12, 300):
        log = order_log(n)
        right = str(sum("Brio Barista" in line for line in log))  # the code counts
        replies = [ask(log) for _ in range(10)]
        got = [(re.findall(r"\d+", reply) or ["?"])[0] for reply, _ in replies]
        print(f"{n:>3} orders · the model read {replies[0][1]} tokens · right "
              f"{got.count(right)} of 10:  {' '.join(got)}   (the code counts {right})")
