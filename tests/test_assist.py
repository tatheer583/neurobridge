"""The assisted surface has no link to research data or outbound actions."""

import json
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

from communicator.assist.app import ASSETS, BOARD, WORKSPACE, app

client = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50001))


def test_assist_starts_without_importing_signal_or_learning_dependencies():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, communicator.cli, communicator.assist.app; "
            "assert not {'eeg.preprocessing', 'scipy', 'numpy', 'torch', 'mne', 'moabb', 'pandas'} & sys.modules.keys()",
        ],
        check=True,
    )


def test_manual_shell_is_self_contained():
    page = client.get("/")
    assert page.url.path == "/communicate"
    assert "NeuroBridge" in page.text and "مجھے وقفہ چاہیے" in page.text
    assert "{{en}}" not in page.text and "{{ur-PK}}" not in page.text
    assert page.headers["cache-control"] == "no-store"
    assert "camera=()" in page.headers["permissions-policy"]
    policy = page.headers["content-security-policy"]
    for rule in ("connect-src 'none'", "frame-ancestors 'none'", "form-action 'none'"):
        assert rule in policy
    assert "set-cookie" not in page.headers
    assert client.get("/board").content == BOARD.read_bytes()
    for name in ASSETS:
        asset = client.get(f"/assets/{name}")
        assert asset.status_code == 200
        assert asset.headers["cache-control"] == "no-store"


def test_vision_is_an_isolated_read_only_practice_page(monkeypatch):
    page = client.get("/vision")
    assert page.status_code == 200
    assert "{{en}}" not in page.text and "مجھے وقفہ چاہیے" in page.text
    for name in ("camera.js", "writer.js", "blink.js", "calibration.js", "gaze.js", "practice.css"):
        assert client.get(f"/vision/{name}").status_code == 200
    assert "camera=(self)" in page.headers["permissions-policy"]
    assert "microphone=()" in page.headers["permissions-policy"]
    assert "connect-src 'none'" in page.headers["content-security-policy"]
    assert "camera=()" in client.get("/board").headers["permissions-policy"]
    assert client.get("/vision/app.py").status_code == 404
    assert client.post("/vision").status_code == 405
    assert client.post("/vision/camera.js").status_code == 405
    assert client.get("/vision/landmarks.worker.js").status_code == 200
    monkeypatch.setattr("communicator.assist.vision.verified", lambda name: False)
    assert client.get("/vision/face_landmarker.task").status_code == 503


def test_capabilities_are_explicit_and_assets_are_read_only():
    data = client.get("/api/v2/capabilities").json()
    assert data["input"] == ["typing", "pointer", "switch_scan"]
    assert data["speech"] == "device_local_if_available"
    assert not any(data[key] for key in ("camera", "eeg", "cloud", "external_delivery"))
    for path in ("/communicate", "/board", "/api/v2/capabilities", "/assets/main.js"):
        assert client.post(path).status_code == 405
    for path in (
        "/api/datasets",
        "/api/replay",
        "/api/simulate-trial",
        "/api/v2/send",
        "/ws/speller",
        "/assets/app.py",
        "/assets/board.html",
        "/docs",
        "/openapi.json",
    ):
        assert client.get(path).status_code == 404


@pytest.mark.parametrize("headers", [{"Host": "other.invalid"}, {"Origin": "http://localhost:9999"}])
def test_assist_rejects_untrusted_origins(headers):
    assert client.get("/communicate", headers=headers).status_code == 403
    remote = TestClient(app, base_url="http://127.0.0.1", client=("192.0.2.9", 50001))
    assert remote.get("/communicate").status_code == 403


def test_language_keys_and_phrase_order_are_aligned():
    def read(locale):
        path = WORKSPACE / "locales" / f"{locale}.json"
        return json.loads(path.read_text(encoding="utf-8"))

    en, ur = read("en"), read("ur-PK")
    assert en.keys() == ur.keys()
    assert en["groups"].keys() == ur["groups"].keys()
    for name, phrases in en["groups"].items():
        assert list(phrases) == list(ur["groups"][name])
        assert all(ur["groups"][name].values())
    assert list(en["groups"]["essential"])[:3] == ["yes", "no", "wait"]
