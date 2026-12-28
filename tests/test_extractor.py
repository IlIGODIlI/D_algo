import pytest

from evaluation.run import evaluate, scores
from vela_causal.extractor import extract_causal_pairs, extract_claims
from vela_causal.tokenizer import tokenize


@pytest.mark.parametrize("text, expected", [
    ("oil supply decrease", ["oil_supply_decrease"]),
    ("interest rate rise", ["interest_rate_increase"]),
    ("higher interest rates", ["interest_rates_increase"]),
    ("falling demand", ["demand_decrease"]),
    ("unemployment", []),
])
def test_tokens(text, expected):
    assert tokenize(text) == expected


@pytest.mark.parametrize("text", [
    "price increase does not cause demand decrease",
    "price increase doesn't cause demand decrease",
    "price increase never leads to demand decrease",
    "price increase no longer causes demand decrease",
    "price increase does not necessarily cause demand decrease",
    "demand decrease is not caused by price increase",
])
def test_negated_claims_are_recorded_but_not_asserted(text):
    claims = extract_claims(text)
    assert [(c.cause, c.effect, c.negated) for c in claims] == [("price_increase", "demand_decrease", True)]
    assert extract_causal_pairs(text) == []


@pytest.mark.parametrize("text", [
    "price increase causes demand decrease",
    "demand decrease is caused by price increase",
    "demand decrease results from price increase",
    "demand decrease because of price increase",
    "because of price increase, demand decreased",
])
def test_direction_does_not_depend_on_word_order(text):
    assert extract_causal_pairs(text) == [("price_increase", 1, "demand_decrease", -1)]


def test_hedged_claims_are_marked():
    assert extract_claims("price increase may cause demand decrease")[0].hedged
    assert not extract_claims("price increase causes demand decrease")[0].hedged


def test_questions_are_not_claims():
    assert extract_claims("Does price increase cause demand decrease?") == []


def test_quality_does_not_regress():
    counts, _ = evaluate()
    assert scores(*counts["ALL"])[2] >= 0.75
