"""Trace effects through a graph of causal claims.

Scores rank results against each other. They are not probabilities: a score is
the product of the claim strengths along the best path, reduced for each extra hop.
"""

from typing import Dict, List

from .llm_normalizer import normalize_query
from .tokenizer import get_polarity, tokenize

HOP_DECAY = 0.8  # each hop after the first multiplies the score by this


def infer(
    graph: Dict,
    inputs: List[str],
    beam_width: int = 5,
    max_depth: int = 4,
    min_confidence: float = 0.05,
    top_n: int = 10,
) -> List[dict]:
    """Beam search: at each depth, only the ``beam_width`` best nodes are expanded.

    Returns dicts with token, confidence, polarity, path, depth and contradicted.
    """
    inputs = list(dict.fromkeys(inputs))
    best = {token: (1.0, [token]) for token in inputs}
    frontier = [(1.0, [token]) for token in inputs]

    for depth in range(1, max_depth + 1):
        reached: Dict[str, tuple] = {}
        for score, path in frontier:
            for effect, strength, _polarity in graph.get(path[-1], []):
                if effect in path or strength <= 0:
                    continue
                new_score = score * strength * (HOP_DECAY if depth > 1 else 1.0)
                known = max(best.get(effect, (0.0,))[0], reached.get(effect, (0.0,))[0])
                if new_score > known:
                    reached[effect] = (new_score, path + [effect])
        if not reached:
            break
        best.update(reached)
        frontier = sorted(reached.values(), key=lambda item: (-item[0], item[1]))[:beam_width]

    results = [
        {
            "token": token,
            "confidence": round(score, 4),
            "polarity": get_polarity(token),
            "path": path,
            "depth": len(path) - 1,
            "is_input": token in inputs,
            "contradicted": _opposite(token) in best,
        }
        for token, (score, path) in best.items()
        if token not in inputs and score >= min_confidence
    ]
    results.sort(key=lambda r: (-r["confidence"], r["token"]))
    return results[:top_n]


def _opposite(token: str) -> str:
    if token.endswith("_increase"):
        return token[: -len("_increase")] + "_decrease"
    return token[: -len("_decrease")] + "_increase" if token.endswith("_decrease") else token + "?"


# ------------------------------------------------------------------
# QUERY PIPELINE
# ------------------------------------------------------------------

def query(
    model_id: str,
    query_text: str,
    graph: Dict,
    use_llm: bool = True,
    llm_model: str = "llama3",
    **kwargs,
) -> dict:
    """
    Full query pipeline:
      1. Normalize query through Ollama (removes domain bias in query language)
      2. Tokenize into structured tokens
      3. Run beam-search inference
      4. Return ranked predictions

    Returns dict with predictions list and metadata.
    """
    # Step 1: LLM normalization of query
    if use_llm:
        normalized_query = normalize_query(query_text, model=llm_model)
        print(f"[inference] Query normalized: '{query_text}' → '{normalized_query}'")
    else:
        normalized_query = query_text

    # Step 2: Tokenize
    tokens = tokenize(normalized_query)

    # Fallback: also try tokenizing original query if normalization gave nothing
    if not tokens:
        tokens = tokenize(query_text)

    if not tokens:
        return {
            "model_id":   model_id,
            "query":      query_text,
            "tokens":     [],
            "predictions": [],
            "warning": "Nothing to look up. Name a thing and a direction, e.g. 'price increase'.",
        }

    # Step 3: Inference
    results = infer(graph, tokens, **kwargs)

    return {
        "model_id":    model_id,
        "query":       query_text,
        "normalized":  normalized_query,
        "tokens":      tokens,
        "predictions": results,
    }


# ------------------------------------------------------------------
# EXPLAINABILITY
# ------------------------------------------------------------------

def explain_path(
    graph: Dict,
    input_token: str,
    output_token: str,
    max_depth: int = 6,
) -> dict:
    """
    Find the shortest causal path from input_token to output_token.
    Uses BFS for shortest-path guarantee.

    Returns:
        {
            "found": bool,
            "path": ["tok1", "tok2", ...],
            "steps": [{"from": ..., "to": ..., "strength": ..., "polarity": ...}],
            "explanation": "plain English sentence"
        }
    """
    if input_token not in graph:
        return {
            "found": False,
            "path":  [],
            "steps": [],
            "explanation": f"'{input_token}' has no outgoing causal edges in this model.",
        }

    # BFS
    from collections import deque
    queue   = deque([(input_token, [input_token])])
    visited = {input_token}

    while queue:
        current, path = queue.popleft()

        if len(path) > max_depth + 1:
            continue

        for (neighbor, strength, polarity) in graph.get(current, []):
            if neighbor in visited:
                continue
            new_path = path + [neighbor]

            if neighbor == output_token:
                steps = []
                for i in range(len(new_path) - 1):
                    fr = new_path[i]
                    to = new_path[i + 1]
                    edge_data = None
                    for (n, s, p) in graph.get(fr, []):
                        if n == to:
                            edge_data = (s, p)
                            break
                    steps.append({
                        "from":     fr,
                        "to":       to,
                        "strength": round(edge_data[0], 4) if edge_data else 0,
                        "polarity": edge_data[1] if edge_data else 0,
                    })

                explanation = _build_explanation(new_path)
                return {
                    "found":       True,
                    "path":        new_path,
                    "steps":       steps,
                    "explanation": explanation,
                }

            visited.add(neighbor)
            queue.append((neighbor, new_path))

    return {
        "found":       False,
        "path":        [],
        "steps":       [],
        "explanation": f"No causal path found from '{input_token}' to '{output_token}' within {max_depth} hops.",
    }


def _build_explanation(path: List[str]) -> str:
    """Convert a token path to a readable English sentence."""
    def humanize(token: str) -> str:
        parts = token.rsplit("_", 1)
        if len(parts) == 2:
            entity, direction = parts
            entity = entity.replace("_", " ")
            if direction == "increase":
                return f"{entity} increases"
            elif direction == "decrease":
                return f"{entity} decreases"
        return token.replace("_", " ")

    if len(path) == 1:
        return humanize(path[0])

    parts = [humanize(path[0])]
    for tok in path[1:]:
        parts.append(f"which causes {humanize(tok)}")

    return ", ".join(parts) + "."
