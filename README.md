# Vela

**Reads text, pulls out who-causes-what claims, and shows the chain of reasoning behind every prediction.**

```text
"Oil supply decrease causes price increase."
"Demand decreases due to higher prices."

query: oil supply decrease
  → price increase     score 1.00   oil supply ↓ → price ↑
```

Vela extracts *claims*. It records that a text says A causes B. It can't tell you whether that is true, and it does no statistical causal inference.

## How well does it work?

Measured on 36 hand-labelled sentences (`evaluation/dataset.jsonl`):

| Version | Precision | Recall | F1 |
|---|---|---|---|
| First version | 0.50 | 0.30 | 0.38 |
| Current | 0.84 | 0.70 | **0.76** |

The set is small, written for this project and not sampled from real documents, so real-world results will be lower. Reproduce it, and see every mistake, with:

```bash
python -m evaluation.run --errors
```

**What it handles:** negation ("does not cause"), reversed wording ("is caused by", "because of"), hedging ("may cause"), and directions before the noun ("higher prices").

**What it still gets wrong:**
- "There is no evidence that A causes B" is read as a claim.
- "If A caused B, we would have seen it" is read as a claim.
- "Smoking causes cancer" is skipped, because neither side has a direction.
- "Heavy rain increases flood risk" is skipped, because the verb itself is the cause.
- Similar phrases aren't merged: `price` and `prices` are different things.

## Install and run

```bash
git clone https://github.com/IlIGODIlI/D_algo.git
cd D_algo
pip install -e ".[dev]"

python repl.py --no-llm                  # interactive
uvicorn api:app --port 8000              # API, docs at /docs
pytest                                   # tests
```

```python
from vela_causal import train, get_graph, query

train("demo", ["Rainfall increase causes flood risk increase."], use_llm=False)
query("demo", "rainfall increase", get_graph("demo"), use_llm=False)
```

## How it works

1. **Rewrite (optional).** A local [Ollama](https://ollama.com) model can turn loose text into plain causal sentences. It may also introduce mistakes, so compare with `use_llm=False`.
2. **Extract.** Rules find a causal phrase, work out its direction, and check for negation and hedging.
3. **Store.** Claims become edges in a graph. Texts that deny a link weaken it, and once denials match assertions the link is dropped.
4. **Trace.** Beam search follows edges outward and keeps the best path to each effect.

**Scores aren't probabilities.** A score is the product of claim shares along a path, times 0.8 for each hop after the first. If a query reaches both "price increase" and "price decrease", both are flagged as `contradicted`.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `VELA_MODELS_DIR` | `models` | Where graphs are saved |
| `VELA_DATA_DIR` | `data` | The only folder `/train/file` may read |
| `VELA_CORS_ORIGINS` | `http://localhost:3000` | Allowed browser origins, comma-separated |
| `VELA_MIN_STRENGTH` | `0.05` | Edges below this are ignored |
| `OLLAMA_MODEL` | `llama3` | Model for optional rewriting |

The API has no login. Run it locally only.

More detail: [architecture](docs/ARCHITECTURE.md) · [API](docs/API.md) · MIT licence
