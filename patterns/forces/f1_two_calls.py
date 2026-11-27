# /// script
# requires-python = ">=3.11"
# dependencies = ["ollama>=0.6.3"]
# ///
"""F1 · The model only knows what you send it: the second call can't see the first.

Run:  uv run patterns/forces/f1_two_calls.py
      MODEL=qwen3.5:4b uv run patterns/forces/f1_two_calls.py   # another model
"""
import os

import ollama

MODEL = os.environ.get("MODEL", "qwen3.5:9b")
SYSTEM = "You are the support assistant of Brio, an online shop of coffee machines."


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


if __name__ == "__main__":
    for text in ["Hi, I'm Laia. My order number is A-1002.", "What is my order number?"]:
        reply, tokens = ask(text)
        print(f"customer: {text}")
        print(f"model:    {reply}")
        print(f"          (the model read {tokens} tokens)\n")
