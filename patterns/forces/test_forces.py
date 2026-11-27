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


def fake_reply(content: str, tokens: int = 9):
    """What ollama.chat returns, enough for these scripts."""
    message = SimpleNamespace(content=content)
    return SimpleNamespace(message=message, prompt_eval_count=tokens)


def test_each_call_sends_only_its_own_message():
    sent = []
    real, ollama.chat = ollama.chat, lambda model, messages, **_: (sent.append(messages)
                                                                   or fake_reply("OK"))
    try:
        f1.ask(f1.MESSAGES[0])
        f1.ask(f1.MESSAGES[1])
    finally:
        ollama.chat = real
    assert "A-1002" in sent[0][-1]["content"]
    assert not any("A-1002" in m["content"] for m in sent[1])  # the number isn't there


def test_replies_are_made_easy_to_hear():
    reply = "**Hello!** I can't see your orders ☕. Please check your email. Thanks!"
    assert f1.plain(reply) == "Hello! I can't see your orders ."


def test_both_lists_have_the_same_three_barista_orders():
    short, long = f2.order_log(12), f2.order_log(1500)
    assert f2.order_log(1500) == long  # the same list every time
    assert sum("Barista" in line for line in short) == 3
    assert sum("Barista" in line for line in long) == 3


def test_what_happened_in_one_call():
    expected = ["A-3003", "A-3006", "A-3009"]
    assert f2.verdict(expected, expected) == "it found all three"
    assert f2.verdict(["A-3006"], expected) == "it missed A-3003 and A-3009"
    assert f2.verdict(expected + ["A-3010"], expected) == \
        "it added 1 order that is not for the Barista"


def test_the_word_the_model_chose_and_the_sentence():
    real = ollama.chat
    ollama.chat = lambda model, messages, **_: fake_reply(" **Returns.** ")
    try:
        assert f3.ask("The box was crushed.") == "returns"
    finally:
        ollama.chat = real
    answers = ["returns"] * 8 + ["shipping"] * 2
    sentence = f3.report("T", answers)
    assert sentence.endswith("answered returns 8 times and shipping 2 times.")


def test_the_code_knows_the_answers():
    assert round(f4.TOTAL, 2) == 2973.80
    assert (date(2026, 11, 27) - date(2026, 10, 29)).days == int(f6.RIGHT)


def test_reading_the_model_total_and_confidence():
    assert f4.is_right("2973.80") and f4.is_right("2,973.80 EUR")
    assert not f4.is_right("2,963.80") and not f4.is_right("I don't know")
    assert f4.numbers("95/100")[0] == 95 and f4.numbers("I'm 100% sure")[0] == 100
    assert f4.span([95, 100, 99]) == "between 95 and 100" and f4.span([100]) == "100"
    assert f4.span([1931, 4871.6], money=True) == "between 1931.00 and 4871.60"


def test_the_first_number_not_all_the_digits():
    assert f6.first_number("It was 29 days ago.") == "29"
    assert f6.first_number("29 days (October has 31)") == "29"
    assert f6.first_number("I can't tell.") == "no number"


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
