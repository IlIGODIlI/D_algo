"""Score the extractor against hand-labelled sentences.

    python -m evaluation.run              # table
    python -m evaluation.run --errors     # also list every mistake

The set is small and was written by the project, not sampled from real documents.
Use it to catch regressions, not to claim real-world accuracy.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, Tuple

from vela_causal.extractor import extract_causal_pairs

DATASET = Path(__file__).with_name("dataset.jsonl")


def scores(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    return precision, recall, 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def evaluate(extract: Callable = extract_causal_pairs) -> Tuple[Dict[str, list], list]:
    counts: Dict[str, list] = defaultdict(lambda: [0, 0, 0])
    errors = []
    for line in DATASET.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        expected = {tuple(pair) for pair in row["claims"]}
        found = {(cause, effect) for cause, _, effect, _ in extract(row["text"])}
        for group in (row["group"], "ALL"):
            counts[group][0] += len(expected & found)
            counts[group][1] += len(found - expected)
            counts[group][2] += len(expected - found)
        if expected != found:
            errors.append((row["text"], sorted(expected - found), sorted(found - expected)))
    return counts, errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--errors", action="store_true")
    parser.add_argument("--min-f1", type=float, default=0.0)
    args = parser.parse_args()

    counts, errors = evaluate()
    print(f"{'group':<12}{'precision':>10}{'recall':>8}{'F1':>7}   correct/wrong/missed")
    for group in [g for g in counts if g != "ALL"] + ["ALL"]:
        precision, recall, f1 = scores(*counts[group])
        print(f"{group:<12}{precision:>10.2f}{recall:>8.2f}{f1:>7.2f}   {'/'.join(map(str, counts[group]))}")
    if args.errors:
        for text, missed, wrong in errors:
            print(f"\n{text}\n  missed: {missed}\n  wrong:  {wrong}")
    return 0 if scores(*counts["ALL"])[2] >= args.min_f1 else 1


if __name__ == "__main__":
    sys.exit(main())
