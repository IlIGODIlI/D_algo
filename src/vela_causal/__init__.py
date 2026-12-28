"""
Vela Causal Reasoning Engine v2.0
==================================
Ollama-normalized · Bias-free · Directed Graph · Multi-model
"""

from .engine import delete_model, get_graph, get_stats, list_models, reset_model, train, train_from_file
from .extractor import Claim, extract_causal_pairs, extract_claims, extract_from_texts
from .inference import explain_path, infer, query
from .llm_normalizer import check_ollama_health, normalize_query, normalize_texts
from .tokenizer import get_polarity, tokenize, tokenize_with_polarity

__version__ = "2.0.0"
__all__ = [
    "Claim",
    "extract_claims",
    "normalize_texts",
    "normalize_query",
    "check_ollama_health",
    "tokenize",
    "tokenize_with_polarity",
    "get_polarity",
    "extract_causal_pairs",
    "extract_from_texts",
    "train",
    "train_from_file",
    "get_graph",
    "get_stats",
    "reset_model",
    "delete_model",
    "list_models",
    "infer",
    "query",
    "explain_path",
]
