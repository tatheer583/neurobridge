"""Run with python -I tests/check_wheel.py DIST after building one wheel."""

import sys
from pathlib import Path

from fastapi.testclient import TestClient


def main():
    import os
    import tempfile
    import zipfile

    (wheel,) = Path(sys.argv[1]).resolve().glob("neurobridge-*.whl")
    cwd = Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        with zipfile.ZipFile(wheel) as archive:
            assets = archive.namelist()
            assert not any("checkpoints/" in name or name.endswith((".mat", ".env")) for name in assets)
            archive.extractall(root)
        sys.path.insert(0, str(root))
        os.chdir(root.parent)
        os.environ.pop("NEUROBRIDGE_DATA_DIR", None)
        os.environ.pop("NEUROBRIDGE_RUN_ID", None)
        try:
            from communicator.assist import app as assist
            from communicator.backend import server
            from eeg.data import registry

            assert Path(assist.__file__).is_relative_to(root)
            workspace = TestClient(assist.app, base_url="http://127.0.0.1", client=("127.0.0.1", 50001))
            page = workspace.get("/communicate")
            assert page.status_code == 200 and "مجھے وقفہ چاہیے" in page.text
            assert workspace.get("/board").status_code == 200
            assert workspace.get("/vision").status_code == 200
            assert workspace.get("/vision/blink.js").status_code == 200
            assert "eeg/data/recordings.json" in assets
            assert not any(name.endswith((".wasm", ".task", ".fif", ".edf")) for name in assets)
            for name in assist.ASSETS:
                assert workspace.get(f"/assets/{name}").status_code == 200
            assert Path(server.__file__).is_relative_to(root)
            assert Path(registry.__file__).is_relative_to(root)
            client = TestClient(server.app, base_url="http://127.0.0.1", client=("127.0.0.1", 50001))
            for path in ("/", "/board", "/api/health"):
                assert client.get(path).status_code == 200
            data = client.get("/api/datasets").json()
            assert len(data["datasets"]) == 12 and data["ecosystem"] and data["aac_corpora"]
            assert len(client.get("/api/replay").json()) == 18
            assert len(client.get("/api/personalization").json()) == 14
            benchmarks = client.get("/api/benchmarks").json()
            assert benchmarks["exp01"] and benchmarks["exp02"] and benchmarks["stats"]
            assert len(benchmarks["figures"]) == 3
            for url in benchmarks["figures"]:
                assert client.get(url).headers["content-type"] == "image/png"
            assert not registry.get_data_dir(create=False).is_relative_to(root)
            assert not registry.WORK_ROOT.is_relative_to(root)
            print("PASS wheel resources, API, board, studies, figures and data paths")
        finally:
            os.chdir(cwd)


if __name__ == "__main__":
    main()
