# /// script
# requires-python = ">=3.11"
# dependencies = ["ollama>=0.6.3"]
# ///
"""Tests for the plain code around the demonstrations. No model needed.

Run:  uv run patterns/forces/test_forces.py
"""
from datetime import date
from types import SimpleNamespace

import ollama

import f1_two_calls as f1
import f2_long_context as f2
import f3_same_prompt as f3
import f4_self_grading as f4
import f6_two_models as f6
import f8_invented_warranty as f8


def test_each_call_sends_only_its_own_message():
    sent = []

    def fake_chat(model, messages, **options):
        sent.append(messages)
        return SimpleNamespace(message=SimpleNamespace(content="OK"), prompt_eval_count=9)

    real, ollama.chat = ollama.chat, fake_chat
    try:
        f1.ask("Hi, I'm Laia. My order number is A-1002.")
        f1.ask("What is my order number?")
    finally:
        ollama.chat = real
    assert "A-1002" in sent[0][-1]["content"]
    assert not any("A-1002" in m["content"] for m in sent[1])  # the number isn't there


def test_both_lists_have_the_same_three_barista_orders():
    short, long = f2.order_log(12), f2.order_log(1500)
    assert f2.order_log(1500) == long  # the same list every time
    assert sum("Barista" in line for line in short) == 3
    assert sum("Barista" in line for line in long) == 3


def test_the_verdict_on_the_orders_it_gave():
    expected = ["A-3003", "A-3006", "A-3009"]
    assert f2.verdict(["A-3003", "A-3006", "A-3009"], expected) == "right"
    assert f2.verdict(["A-3006"], expected) == "missed A-3003 A-3009"
    assert f2.verdict(expected + ["A-3010", "A-3011"], expected) == "2 wrong orders added"


def test_the_word_the_model_chose():
    def fake_chat(model, messages, **options):
        return SimpleNamespace(message=SimpleNamespace(content=" **Returns.** "))

    real, ollama.chat = ollama.chat, fake_chat
    try:
        assert f3.ask("The box was crushed.") == "returns"
    finally:
        ollama.chat = real


def test_the_code_knows_the_answers():
    assert round(f4.TOTAL, 2) == 2973.80
    assert (date(2026, 11, 27) - date(2026, 10, 29)).days == int(f6.RIGHT)


def test_reading_the_model_total_and_confidence():
    assert f4.is_right("2973.80") and f4.is_right("2,973.80 EUR")
    assert not f4.is_right("2,963.80") and not f4.is_right("I don't know")
    assert f4.numbers("95/100")[0] == 95 and f4.numbers("I'm 100% sure")[0] == 100


def test_warranty_lengths_in_real_replies():
    assert f8.months("comes with a **2-year comprehensive warranty**") == 24
    assert f8.months("a standard 2-year warranty, and an extended 3-year option") == 24
    assert f8.months("The warranty is three years.") == 36
    assert f8.months("I don't have that information; please check the page.") is None


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_")]
    for name, fn in tests:
        fn()
        print("ok  ", name)
    print(f"{len(tests)} tests passed")
