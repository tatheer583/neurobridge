from fastapi.testclient import TestClient

from communicator.backend import server


def test_replay_artifact(monkeypatch, tmp_path):
    client = TestClient(server.app, base_url="http://127.0.0.1", client=("127.0.0.1", 50001))
    rows = client.get("/api/replay").json()
    assert len(rows) == 18
    for row in rows:
        assert "subject" not in row
        assert row["attempts"] == row["correct"] + row["wrong"] + row["declined"] == 280
    monkeypatch.setattr(server, "RESULTS_DIR", tmp_path)
    assert client.get("/api/replay").json() == []


def test_personalization_summary():
    data = TestClient(server.app, base_url="http://127.0.0.1", client=("127.0.0.1", 50001)).get("/api/personalization").json()
    assert len(data) == 14
    for row in data:
        assert row["improved"] + row["tied"] + row["worse"] == 8
        assert row["attempts"] == 160
        assert row["stimulus_seconds"] == 30 * row["setup_selections"]
