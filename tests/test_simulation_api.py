import pytest
from fastapi.testclient import TestClient

from communicator.backend.server import app

client = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50001))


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
    client.get("/")
    with client.websocket_connect("ws://127.0.0.1/ws/speller", headers={"Origin": "http://127.0.0.1"}) as ws:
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


def test_loopback_access():
    from typer.testing import CliRunner

    from communicator.cli import app as cli

    assert CliRunner().invoke(cli, ["serve", "--host", "0.0.0.0"]).exit_code == 2
    remote = TestClient(app, base_url="http://127.0.0.1", client=("192.0.2.1", 50001))
    assert remote.get("/").status_code == 403
    assert client.get("/", headers={"Host": "other.invalid"}).status_code == 403
    assert client.get("/", headers={"Origin": "http://localhost:9999"}).status_code == 403


@pytest.mark.parametrize(
    ("open_ui", "origin"),
    [
        (True, "https://other.invalid"),
        (True, None),
        (True, "http://127.0.0.1:1234"),
        (False, "http://127.0.0.1"),
    ],
)
def test_socket_requires_local_ui_and_same_origin(open_ui, origin):
    from starlette.websockets import WebSocketDisconnect

    browser = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50002))
    if open_ui:
        browser.get("/")
    with pytest.raises(WebSocketDisconnect) as failure:
        with browser.websocket_connect(
            "ws://127.0.0.1/ws/speller", headers={"Origin": origin} if origin else {}
        ):
            pytest.fail("unexpected socket")
    assert failure.value.code == 1008


def test_classic():
    from communicator.backend.app import app as classic

    old = TestClient(classic, base_url="http://127.0.0.1", client=("127.0.0.1", 50001))
    assert "Classic" in old.get("/").text
    assert old.post("/api/simulate", json={"target": "Q", "noise": 0}).json()["predicted"] == "Q"
    assert old.post("/api/simulate", json={"noise": -1}).status_code == 422
    assert old.get("/static/style.css").status_code == 200
    assert old.get("/static/app.js").status_code == 404
    for tied in ([0] * 12, [1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0]):
        body = old.post("/api/decode", json={"scores": tied}).json()
        assert body["char"] == "A"
        assert body["decision"] == "abstain" and body["selected_symbol"] is None
    clear = old.post("/api/decode", json={"scores": [1, 0, 0, 0, 0, 0] * 2}).json()
    assert clear["decision"] == "propose" and clear["selected_symbol"] == "A"


def test_board():
    response = client.get("/board")
    assert response.headers["cache-control"] == "no-store"
    page = response.text
    assert "default-src 'none'" in page and 'value="ur"' in page
    for term in ("localStorage", "sessionStorage", "fetch(", "WebSocket(", "<script src=", "<link "):
        assert term not in page
