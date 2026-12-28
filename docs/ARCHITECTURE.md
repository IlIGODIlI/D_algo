# Architecture

```mermaid
graph LR
    A[Text] --> B[llm_normalizer<br/>optional]
    B --> C[extractor<br/>claims]
    C --> D[engine<br/>graph as JSON]
    D --> E[inference<br/>beam search]
    E --> F[Predictions with paths]
    T[tokenizer] --- C
```

| Module | Job |
|---|---|
| `tokenizer.py` | Turns "higher interest rates" into `interest_rates_increase` with polarity +1 |
| `extractor.py` | Finds causal wording and returns `Claim` objects, with `negated` and `hedged` flags |
| `engine.py` | Counts assertions and denials per edge, computes strength, saves atomically |
| `inference.py` | Level-by-level beam search, and shortest-path explanations |
| `llm_normalizer.py` | Optional rewriting through Ollama |

## Decisions worth knowing

**Denied claims are stored.** Dropping "A does not cause B" would lose evidence against an edge. `strength = share of the cause's claims × asserted / (asserted + denied)`.

**There is no polarity filter in the search.** An earlier version had one, but an edge's polarity was computed from its two tokens, so the check could never fail. Contradictions are now flagged in the results.

**Scores are path products, not softmax.** With softmax, adding an unrelated fact changed the score of every other prediction. A test now checks that this doesn't happen.
