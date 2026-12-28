"""Extract explicitly stated causal claims from text.

The extractor is rule-based and only reacts to causal wording ("causes",
"because of", "is caused by"). It reports what a sentence *claims*. It does not
establish that the claim is true.
"""

import re
from dataclasses import dataclass
from typing import List, Optional, Pattern, Tuple

from .tokenizer import tokenize_with_polarity

Pair = Tuple[str, int, str, int]


@dataclass(frozen=True)
class Claim:
    cause: str
    cause_polarity: int
    effect: str
    effect_polarity: int
    negated: bool   # "A does not cause B"
    hedged: bool    # "A may cause B"
    marker: str
    sentence: str

    def as_pair(self) -> Pair:
        return (self.cause, self.cause_polarity, self.effect, self.effect_polarity)


# (pattern, True when the effect is written before the cause).
# Order matters: "is caused by" must be tried before "causes".
_MARKERS: List[Tuple[Pattern, bool]] = [
    (re.compile(pattern, re.IGNORECASE), effect_first)
    for pattern, effect_first in [
        (r"\b(?:caused|triggered|driven|produced|created|brought about)\s+by\b", True),
        (r"\b(?:results?|resulted|resulting|stems?|stemmed|arises?|arose)\s+from\b", True),
        (r"\b(?:because\s+of|due\s+to|owing\s+to|as\s+a\s+result\s+of|because)\b", True),
        (r"\b(?:results?|resulted|resulting)\s+in\b", False),
        (r"\b(?:leads?|led|leading)\s+to\b", False),
        (r"\b(?:gives?|gave|giving)\s+rise\s+to\b", False),
        (r"\b(?:brings?|brought|bringing)\s+about\b", False),
        (r"\b(?:causes?|caused|causing)\b", False),
        (r"\b(?:triggers?|triggered|triggering)\b", False),
        (r"\b(?:produces?|produced|producing)\b", False),
        (r"\b(?:creates?|created|creating)\b", False),
        (r"\b(?:drives?|drove|driving)\b", False),
        (r"->|→", False),
    ]
]

# These look for wording directly before the marker, so "no demand increase
# causes X" is not mistaken for a denied claim.
_NEGATION = re.compile(
    r"\b(?:not|never|no\s+longer|cannot|\w+n['’]t|fails?\s+to|failed\s+to|without|rarely)"
    r"(?:\s+(?:\w+ly|be|been|always|necessarily))*\s*$",
    re.IGNORECASE,
)
_HEDGE = re.compile(
    r"\b(?:may|might|could|can|possibly|probably|likely\s+to|suspected\s+to|thought\s+to|believed\s+to)"
    r"(?:\s+(?:not|be|have|been|also))*\s*$",
    re.IGNORECASE,
)
_SENTENCE_END = re.compile(r"(?<!\d)\.(?!\d)|[!?;\n]+")
_NEW_CLAUSE = re.compile(r"\s*,?\s*\b(?:but|although|though|whereas|while|however)\b\s*", re.IGNORECASE)
_QUESTION = re.compile(r"^\s*(?:does|do|did|is|are|was|were|can|could|will|would)\b", re.IGNORECASE)


def _find_marker(clause: str) -> Optional[Tuple["re.Match", bool]]:
    for pattern, effect_first in _MARKERS:
        match = pattern.search(clause)
        if match:
            return match, effect_first
    return None


def _claims_in_clause(clause: str) -> List[Claim]:
    found = _find_marker(clause)
    if not found or _QUESTION.match(clause):
        return []
    match, effect_first = found
    before, after = clause[:match.start()], clause[match.end():]

    # "Because of X, Y": nothing precedes the marker, so the comma splits the two
    if effect_first and not before.strip():
        cause_text, separator, effect_text = after.partition(",")
        if not separator:
            return []
    elif effect_first:
        cause_text, effect_text = after, before
    else:
        cause_text, effect_text = before, after

    negated = bool(_NEGATION.search(before))
    hedged = bool(_HEDGE.search(before))
    return [
        Claim(cause, c_pol, effect, e_pol, negated, hedged, match.group(0).lower(), clause.strip())
        for cause, c_pol in tokenize_with_polarity(cause_text)
        for effect, e_pol in tokenize_with_polarity(effect_text)
        if cause != effect
    ]


def extract_claims(text: str) -> List[Claim]:
    """Return every causal claim in the text, including denied ones."""
    claims: List[Claim] = []
    for sentence in _SENTENCE_END.split(text):
        for clause in _NEW_CLAUSE.split(sentence):
            if clause.strip():
                claims.extend(_claims_in_clause(clause))
    return claims


def extract_causal_pairs(text: str) -> List[Pair]:
    """Return (cause, polarity, effect, polarity) for asserted claims only."""
    return [claim.as_pair() for claim in extract_claims(text) if not claim.negated]


def extract_from_texts(texts: List[str]) -> List[Pair]:
    return [pair for text in texts for pair in extract_causal_pairs(text)]
