import pytest

from vela_causal import engine, inference


@pytest.fixture(autouse=True)
def models_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "MODELS_DIR", str(tmp_path / "models"))


def train(*sentences, model="m"):
    return engine.train(model, list(sentences), use_llm=False)


def predict(query, model="m", **options):
    result = inference.query(model, query, engine.get_graph(model), use_llm=False, **options)
    return {p["token"]: p for p in result["predictions"]}


def test_training_builds_directed_edges_only():
    train("price increase causes demand decrease")
    assert engine.get_graph("m") == {"price_increase": [("demand_decrease", 1.0, -1)]}


def test_denied_claim_never_creates_an_edge():
    summary = train("price increase does not cause demand decrease")
    assert summary["claims_denied"] == 1
    assert engine.get_graph("m") == {}


def test_denials_weaken_then_remove_a_link():
    train(*["price increase causes demand decrease"] * 3, "price increase does not cause demand decrease")
    assert engine.get_graph("m")["price_increase"][0][1] == pytest.approx(0.75)
    train(*["price increase does not cause demand decrease"] * 2)
    assert engine.get_graph("m") == {}


def test_strength_is_share_of_claims():
    train(*["price increase causes demand decrease"] * 3, "price increase causes profit increase")
    assert {e: s for e, s, _ in engine.get_graph("m")["price_increase"]} == {
        "demand_decrease": 0.75, "profit_increase": 0.25,
    }


def test_longer_chains_score_lower_and_keep_their_path():
    train("rainfall increase causes flood increase", "flood increase causes crop decrease")
    found = predict("rainfall increase")
    assert found["crop_decrease"]["path"] == ["rainfall_increase", "flood_increase", "crop_decrease"]
    assert found["flood_increase"]["confidence"] == 1.0
    assert found["crop_decrease"]["confidence"] == 0.8


def test_scores_do_not_depend_on_unrelated_results():
    train("price increase causes demand decrease")
    before = predict("price increase")["demand_decrease"]["confidence"]
    train("demand decrease causes profit decrease")
    assert predict("price increase")["demand_decrease"]["confidence"] == before


def test_cycles_terminate():
    train("price increase causes wage increase", "wage increase causes price increase")
    assert set(predict("price increase")) == {"wage_increase"}


def test_contradictory_predictions_are_flagged():
    train("tax increase causes spending increase", "tax increase causes spending decrease")
    assert all(p["contradicted"] for p in predict("tax increase").values())


def test_beam_width_limits_what_gets_expanded():
    train(*["heat increase causes drought increase"] * 3, "heat increase causes demand increase",
          "drought increase causes fire increase", "demand increase causes cost increase", model="beam")
    assert "cost_increase" not in predict("heat increase", "beam", beam_width=1)
    assert "cost_increase" in predict("heat increase", "beam", beam_width=5)


def test_explain_path_finds_the_shortest_chain():
    train("rainfall increase causes flood increase", "flood increase causes crop decrease")
    result = inference.explain_path(engine.get_graph("m"), "rainfall_increase", "crop_decrease")
    assert result["explanation"] == "rainfall increases, which causes flood increases, which causes crop decreases."
    assert not inference.explain_path(engine.get_graph("m"), "nothing", "crop_decrease")["found"]


def test_models_are_isolated():
    train("price increase causes demand decrease", model="one")
    train("rainfall increase causes flood increase", model="two")
    assert set(engine.get_graph("one")) == {"price_increase"}


@pytest.mark.parametrize("name", ["", "../escape", "a/b", "x y"])
def test_unsafe_model_names_are_rejected(name):
    with pytest.raises(ValueError):
        engine.load_model(name)
