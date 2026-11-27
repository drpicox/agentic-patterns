# agentic-patterns

Runnable, tested code for **«Patrons agèntics»**, a series of articles in Catalan about
agentic design patterns with local models ([Ollama](https://ollama.com)).

El codi de la sèrie d'articles **«Patrons agèntics»**. El repositori creix a mesura que es
publiquen els articles: cada peça hi arriba amb el seu.

## Què necessites

- [Ollama](https://ollama.com), amb el model de la sèrie: `ollama pull qwen3.5:9b`. Amb 8 GB
  de memòria, fes servir `qwen3.5:4b` (`MODEL=qwen3.5:4b`).
- [uv](https://docs.astral.sh/uv/). S'encarrega de Python i de les dependències de cada script.

## Com començar

```bash
git clone https://github.com/drpicox/agentic-patterns
cd agentic-patterns
uv run patterns/forces/f1_two_calls.py
```

Cada script porta a la capçalera el que necessita (`ollama`), i `uv run` l'instal·la la
primera vegada. Per provar un altre model: `MODEL=qwen3.5:4b uv run …`.

## Publicat fins ara

Res, encara.

## Una crida alhora

Cada script fa les crides d'una en una. Executa'ls també d'un en un: un portàtil no pot
servir dos models, ni dues peticions, a la vegada.
