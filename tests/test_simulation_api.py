import pytest
from fastapi.testclient import TestClient

from communicator.backend.server import app

client = TestClient(app)


@pytest.mark.parametrize(
    "payload",
    [
        {"intended_char": "0"},
        {"intended_char": "AB"},
        {"temperature": 0},
        {"history": "X" * 2049},
        {"policy": "other"},
        {"max_sequences": 500},
    ],
)
def test_invalid_trial(payload):
    assert client.post("/api/simulate-trial", json=payload).status_code == 422


def test_socket():
    payload = dict(seed=37, intended_char=" ", max_sequences=1)
    http = client.post("/api/simulate-trial", json=payload).json()
    with client.websocket_connect("/ws/speller") as ws:
        for msg in ("{", "null", '{"intended_char":"0"}'):
            ws.send_text(msg)
            assert ws.receive_json()["decision"] == "error"
        ws.send_json(payload)
        frame = ws.receive_json()
        assert frame["selected_symbol"] == http["emitted"]
        assert max(frame["all_posteriors"]) == http["max_posterior"]
        assert frame["threshold_met"] == http["threshold_met"]


def test_public_health():
    health = client.get("/api/health").json()
    assert health["simulation_only"] and "data_dir" not in health and "trained_checkpoints" not in health


def test_classic():
    from communicator.backend.app import app as classic

    old = TestClient(classic)
    assert "Classic" in old.get("/").text
    assert old.post("/api/simulate", json={"target": "Q", "noise": 0}).json()["predicted"] == "Q"
    assert old.post("/api/simulate", json={"noise": -1}).status_code == 422


def test_board():
    response = client.get("/board")
    assert response.headers["cache-control"] == "no-store"
    page = response.text
    assert "default-src 'none'" in page and 'value="ur"' in page
    for term in ("localStorage", "sessionStorage", "fetch(", "WebSocket(", "<script src=", "<link "):
        assert term not in page
