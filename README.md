# agentic-patterns

Runnable, tested code for **«Patrons agèntics»**, a series of articles about agentic
design patterns with local models ([Ollama](https://ollama.com)). The repository
grows as the articles are published: each piece arrives with its article.

## What you need

- [Ollama](https://ollama.com), with the series' model: `ollama pull qwen3.5:9b`. With 8 GB
  of memory, use `qwen3.5:4b` instead (`MODEL=qwen3.5:4b`).
- [uv](https://docs.astral.sh/uv/). It takes care of Python and of each script's
  dependencies.

## Getting started

```bash
git clone https://github.com/drpicox/agentic-patterns
cd agentic-patterns
uv run patterns/forces/f1_two_calls.py
```

Each script lists what it needs (`ollama`) in its header, and `uv run` installs it the
first time. To try another model: `MODEL=qwen3.5:4b uv run …`.

## Published so far

- **The forces** ([`patterns/forces`](patterns/forces)): eight short demonstrations of the
  properties of language models that make the patterns necessary. Article:
  [The eight forces behind every agentic pattern](https://medium.com/@drpicox/the-eight-forces-behind-every-agentic-pattern-5724d56e7c0b).

## One call at a time

Each script makes its calls one at a time. Run them one at a time too: a laptop can't
serve two models, or two requests, at once.
