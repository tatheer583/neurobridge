from fastapi.testclient import TestClient

from communicator.backend import server


def test_replay_artifact(monkeypatch, tmp_path):
    client = TestClient(server.app)
    rows = client.get("/api/replay").json()
    assert len(rows) == 18
    for row in rows:
        assert "subject" not in row
        assert row["attempts"] == row["correct"] + row["wrong"] + row["declined"] == 280
    monkeypatch.setattr(server, "RESULTS_DIR", tmp_path)
    assert client.get("/api/replay").json() == []
