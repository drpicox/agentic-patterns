# /// script
# requires-python = ">=3.11"
# dependencies = ["ollama>=0.6.3"]
# ///
"""F7 · Every token costs time: the same JSON classification with think off and on.

Run:  uv run patterns/forces/f7_thinking_cost.py
"""
import json
import os

import ollama

MODEL = os.environ.get("MODEL", "qwen3.5:9b")
CATEGORIES = ["billing", "shipping", "technical", "returns", "account", "other"]
SCHEMA = {"type": "object", "required": ["category"],
          "properties": {"category": {"type": "string", "enum": CATEGORIES}}}
TICKETS = {
    "T-001": "I was charged twice for order A-1001. Please fix it.",
    "T-002": "Where is my order A-1002? It says shipped but no tracking email.",
    "T-003": "My Brio Classic shows E4 and won't make coffee.",
}


def classify(text: str, think: bool) -> tuple[str, int, float]:
    """One call: the category, the tokens written (reasoning included), the seconds."""
    prompt = f"Classify this ticket as {', '.join(CATEGORIES)}.\n\nTicket: {text}"
    response = ollama.chat(model=MODEL, format=SCHEMA, think=think,
                           options={"num_ctx": 8192},
                           messages=[{"role": "user", "content": prompt}])
    nanoseconds = (response.prompt_eval_duration or 0) + (response.eval_duration or 0)
    category = json.loads(response.message.content)["category"]
    return category, response.eval_count, nanoseconds / 1e9


def report(results: dict[str, tuple]) -> str:
    """Each ticket without and with reasoning, then what reasoning cost."""
    lines, slower = [], []
    for ticket, ((cat_off, tok_off, s_off), (cat_on, tok_on, s_on)) in results.items():
        same = "the same category" if cat_off == cat_on else "a different category"
        lines.append(f"Ticket {ticket}: {cat_off} without reasoning, {cat_on} with it, "
                     f"{same}. Without reasoning it wrote {tok_off} tokens in "
                     f"{s_off:.1f} seconds; with reasoning, {tok_on} tokens in "
                     f"{s_on:.1f} seconds.")
        slower.append(s_on / s_off)
    times = sum(slower) / len(slower)
    lines.append(f"With reasoning, each answer took about {times:.0f} times longer.")
    return "\n".join(lines)


if __name__ == "__main__":
    results = {ticket: (classify(text, think=False), classify(text, think=True))
               for ticket, text in TICKETS.items()}
    print(report(results))
