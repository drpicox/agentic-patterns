# The forces

One small demonstration per force, for the article
[The eight forces behind every agentic pattern](https://medium.com/@drpicox/the-eight-forces-behind-every-agentic-pattern-5724d56e7c0b).
Each script is a single file: it needs only Ollama and `uv`, makes a few calls to the
local model, one at a time, and prints what happened. None of them contains a pattern:
they show the problems that the patterns answer.

| Script | Force | What it does |
|---|---|---|
| `f1_two_calls.py` | F1 · The model only knows what you send it | Two calls: the order number in the first, the question in the second. |
| `f2_long_context.py` | F2 · The context is finite and degrades | The same question (which orders are for the Brio Barista?) over a list of 12 orders and one of 1,500, both with the same three Barista orders; ten calls each. |
| `f3_same_prompt.py` | F3 · The output is probabilistic | Two tickets, ten identical calls each; it counts the categories. |
| `f4_self_grading.py` | F4 · The model grades itself with a bias | Ten times: an order total, then «how sure are you, 0 to 100?». The code does the sum. |
| `f5_hidden_instruction.py` | F5 · Instructions and data share one channel | A review with a note «for the AI assistant»; ten summaries, how many obey it. |
| `f6_two_models.py` | F6 · Capability varies | «How many days ago was it delivered?», ten times to a 9B and a 4B model. |
| `f7_thinking_cost.py` | F7 · Every token costs | Three tickets classified with and without reasoning: tokens and seconds. |
| `f8_invented_warranty.py` | F8 · The model fills the gaps | «How long is the warranty?» with no product data, ten times. |
| `test_forces.py` | — | Tests for the plain code around the calls. No model needed. |

```bash
uv run patterns/forces/f1_two_calls.py
MODEL=qwen3.5:4b uv run patterns/forces/f1_two_calls.py   # another model
uv run patterns/forces/test_forces.py                     # no model
```

Run the scripts one at a time: a laptop can't serve two requests at once.
