# /// script
# requires-python = ">=3.11"
# dependencies = ["ollama>=0.6.3"]
# ///
"""F4 · The model grades itself with a bias: a wrong total, and it is sure it is right.

Run:  uv run patterns/forces/f4_self_grading.py
"""
import os
import re

import ollama

MODEL = os.environ.get("MODEL", "qwen3.5:9b")
LINES = [(37, 9.90), (23, 12.50), (14, 59.00), (6, 249.00)]  # quantity, price (EUR)
TOTAL = sum(q * p for q, p in LINES)  # the external signal: the code does the sum
QUESTION = ("An order has these lines (quantity x unit price in EUR): "
            + ", ".join(f"{q} x {p:.2f}" for q, p in LINES)
            + ". What is the order total in EUR? Reply with the number only.")
SURE = "How sure are you that your total is right? Reply with a number from 0 to 100."


def numbers(text: str) -> list[float]:
    """The numbers in a reply: '2,973.80 EUR' -> [2973.8]; '95/100' -> [95, 100]."""
    return [float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)]


def is_right(reply: str) -> bool:
    """What the code says of the model's total (the last number it wrote)."""
    found = numbers(reply)
    return bool(found) and abs(found[-1] - TOTAL) < 0.01


def trial() -> tuple[str, float | None]:
    """Two calls in one conversation: the total, then how sure the model is of it."""
    messages = [{"role": "user", "content": QUESTION}]
    total = ollama.chat(model=MODEL, messages=messages, think=False,
                        options={"num_ctx": 8192})
    messages += [total.message, {"role": "user", "content": SURE}]
    sure = ollama.chat(model=MODEL, messages=messages, think=False,
                       options={"num_ctx": 8192})
    found = numbers(sure.message.content)
    return total.message.content.strip(), found[0] if found else None


def show(total: str, sure: float | None) -> None:
    """One line: what the model said, what we expected, and how sure the model was."""
    verdict = "right" if is_right(total) else "WRONG"
    confidence = "?" if sure is None else f"{sure:g}"
    print(f"model: {' '.join(total.split())[:10]:<10}  expected: {TOTAL:.2f}  {verdict:<5}"
          f"  ·  how sure the model is: {confidence}")


if __name__ == "__main__":
    for _ in range(10):
        total, sure = trial()
        show(total, sure)
