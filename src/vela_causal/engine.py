"""
engine.py
=========
Directed causal graph engine.
  - Stores ONLY cause → effect edges (no bidirectional pairs)
  - Per-model isolation (each model_id has its own graph)
  - Persistent storage via JSON (human-readable, debuggable)
  - No pre-trained / bootstrap data — models start completely empty
  - Passes ALL input through llm_normalizer before processing
    (this is the core of the de-biasing system)
"""

import json
import os
from typing import Dict, List

from .extractor import extract_claims
from .llm_normalizer import normalize_texts

# ------------------------------------------------------------------
# CONFIG (with Environment Variable Overrides)
# ------------------------------------------------------------------

MODELS_DIR = os.getenv("VELA_MODELS_DIR", "models")

# Minimum strength threshold — edges below this are pruned on query
MIN_STRENGTH = float(os.getenv("VELA_MIN_STRENGTH", "0.05"))

# ------------------------------------------------------------------
# PERSISTENCE
# ------------------------------------------------------------------

def _model_path(model_id: str) -> str:
    safe_id = "".join(c for c in model_id if c.isalnum() or c in "_-")
    if not safe_id or safe_id != model_id:
        raise ValueError("model_id may only contain letters, numbers, '_' and '-'")
    return os.path.join(MODELS_DIR, f"{safe_id}.json")


def _empty_model() -> dict:
    return {
        "edges":      {},   # cause → {effect: {"strength": float, "polarity": int, "count": int}}
        "word_freq":  {},   # token → occurrence count
        "doc_count":  0,
        "model_id":   "",
        "description": "",
    }


def save_model(state: dict):
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = _model_path(state["model_id"])
    temporary = f"{path}.tmp"
    with open(temporary, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    os.replace(temporary, path)  # a crash mid-write can't corrupt the model


def load_model(model_id: str) -> dict:
    path = _model_path(model_id)
    if not os.path.exists(path):
        state = _empty_model()
        state["model_id"] = model_id
        return state
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def list_models() -> List[dict]:
    models = []
    if not os.path.exists(MODELS_DIR):
        return models
    for fname in os.listdir(MODELS_DIR):
        if fname.endswith(".json"):
            try:
                with open(os.path.join(MODELS_DIR, fname), "r", encoding="utf-8") as f:
                    data = json.load(f)
                    models.append({
                        "model_id":    data.get("model_id", fname[:-5]),
                        "description": data.get("description", ""),
                        "doc_count":   data.get("doc_count", 0),
                        "edge_count":  sum(len(v) for v in data.get("edges", {}).values()),
                        "vocab_size":  len(data.get("word_freq", {})),
                    })
            except Exception:
                pass
    return models


def delete_model(model_id: str) -> bool:
    path = _model_path(model_id)
    if os.path.exists(path):
        os.remove(path)
        return True
    return False


# ------------------------------------------------------------------
# TRAINING
# ------------------------------------------------------------------

def train(
    model_id: str,
    texts: List[str],
    use_llm: bool = True,
    llm_model: str = "llama3",
    description: str = "",
) -> dict:
    """
    Train a model on a list of text strings.

    Pipeline:
      1. [Optional] Normalize through Ollama LLM — removes domain bias,
         rewrites into clean causal sentences, discards non-causal content.
      2. Extract explicit cause→effect pairs.
      3. Update directed edge graph with strength and polarity.
      4. Persist to disk.

    Returns summary statistics.

    Args:
        model_id:    Identifier for this model (e.g. "flood_model")
        texts:       Raw input sentences
        use_llm:     Whether to pass through Ollama normalizer (default: True)
                     Set to False if Ollama is unavailable or for testing.
        llm_model:   Ollama model name (default: "llama3")
        description: Optional model description
    """
    state = load_model(model_id)
    if description:
        state["description"] = description

    # --- Step 1: LLM normalization (bias removal) ---
    if use_llm:
        print(f"[engine] 🤖 Sending {len(texts)} texts through Ollama ({llm_model}) for normalization …")
        normalized = normalize_texts(texts, model=llm_model)
    else:
        print("[engine] ⏭️  Skipping LLM normalization (use_llm=False)")
        normalized = texts

    if not normalized:
        return {"error": "No processable text after normalization", "pairs_added": 0}

    claims = [claim for text in normalized for claim in extract_claims(text)]
    edges = state["edges"]
    word_freq = state["word_freq"]

    for claim in claims:
        entry = edges.setdefault(claim.cause, {}).setdefault(
            claim.effect, {"count": 0, "denied": 0, "hedged": 0}
        )
        if claim.negated:
            entry["denied"] = entry.get("denied", 0) + 1
            continue
        entry["count"] += 1
        entry["hedged"] = entry.get("hedged", 0) + int(claim.hedged)
        entry["polarity"] = claim.cause_polarity * claim.effect_polarity
        for token in (claim.cause, claim.effect):
            word_freq[token] = word_freq.get(token, 0) + 1

    state["doc_count"] += len(normalized)
    _update_strengths(edges)
    save_model(state)

    denied = sum(claim.negated for claim in claims)
    summary = {
        "model_id": model_id,
        "pairs_added": len(claims) - denied,
        "claims_denied": denied,
        "total_edges": sum(len(v) for v in edges.values()),
        "doc_count": state["doc_count"],
        "vocab_size": len(word_freq),
    }
    if not claims:
        summary["warning"] = "No causal claims found. Use explicit wording such as 'X increase causes Y decrease'."
    return summary


def _update_strengths(edges: dict):
    """strength = the share of a cause's asserted claims that point to this effect,
    scaled down when other texts deny the same link.

    This measures how often something is *said*. It is not a probability that
    the effect will happen.
    """
    for effects in edges.values():
        total = sum(entry["count"] for entry in effects.values())
        for entry in effects.values():
            asserted, denied = entry["count"], entry.get("denied", 0)
            agreement = asserted / (asserted + denied) if asserted + denied else 0.0
            entry["strength"] = (asserted / total if total else 0.0) * agreement


def train_from_file(
    model_id: str,
    path: str,
    use_llm: bool = True,
    llm_model: str = "llama3",
) -> dict:
    """Load lines from a text file and train."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
        return train(model_id, lines, use_llm=use_llm, llm_model=llm_model)
    except Exception as e:
        return {"error": str(e)}


# ------------------------------------------------------------------
# GRAPH ACCESS
# ------------------------------------------------------------------

def get_graph(model_id: str, min_strength: float = MIN_STRENGTH) -> Dict:
    """
    Return pruned adjacency dict: cause → [(effect, strength, polarity), ...]
    Sorted by strength descending. Weak edges, and links that are denied at least
    as often as they are asserted, are left out.
    """
    state = load_model(model_id)
    graph = {}
    for cause, effects in state["edges"].items():
        neighbors = [
            (effect, data["strength"], data["polarity"])
            for effect, data in effects.items()
            if data["strength"] >= min_strength and data.get("count", 0) > data.get("denied", 0)
        ]
        if neighbors:
            graph[cause] = sorted(neighbors, key=lambda x: -x[1])
    return graph


def get_stats(model_id: str) -> dict:
    state = load_model(model_id)
    return {
        "model_id":   model_id,
        "doc_count":  state["doc_count"],
        "vocab_size": len(state["word_freq"]),
        "edge_count": sum(len(v) for v in state["edges"].values()),
        "top_causes": sorted(
            state["word_freq"].items(), key=lambda x: -x[1]
        )[:10],
    }


def reset_model(model_id: str):
    """Wipe all data for a model."""
    path = _model_path(model_id)
    if os.path.exists(path):
        os.remove(path)
    state = _empty_model()
    state["model_id"] = model_id
    save_model(state)
    return {"reset": True, "model_id": model_id}
