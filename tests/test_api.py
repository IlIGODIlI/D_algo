import pytest
from fastapi.testclient import TestClient

from vela_causal import engine
from vela_causal.api import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def folders(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "MODELS_DIR", str(tmp_path / "models"))
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "ok.txt").write_text("price increase causes demand decrease\n")
    (tmp_path / "private.txt").write_text("secret increase causes leak increase\n")
    monkeypatch.setenv("VELA_DATA_DIR", str(tmp_path / "data"))


def test_train_then_query():
    body = {"model_id": "m", "data": ["price increase causes demand decrease"], "use_llm": False}
    assert client.post("/train", json=body).status_code == 200
    answer = client.post("/query", json={"model_id": "m", "query": "price increase", "use_llm": False}).json()
    assert answer["predictions"][0]["token"] == "demand_decrease"


def test_file_training_stays_inside_the_data_directory():
    assert client.post("/train/file", params={"path": "ok.txt", "use_llm": False}).status_code == 200
    assert client.post("/train/file", params={"path": "../private.txt", "use_llm": False}).status_code == 400


def test_bad_model_name_is_a_client_error():
    assert client.get("/models/a.b/stats").status_code == 400
