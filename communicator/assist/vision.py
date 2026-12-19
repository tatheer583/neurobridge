"""Explicit, read-only local resources for the isolated camera practice page."""

import hashlib
from html import escape
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
HASHES = {
    "face_landmarker.task": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    "vision_bundle.mjs": "40f4123dfcd75cfa58add046919cc6f52fde66f009ff582997c09ba54c6ba27c",
    "vision_wasm_internal.js": "4a97e2520ba506c680ecd6ba6acfb146888afa0e2746d57f205352bc6ebb82eb",
    "vision_wasm_internal.wasm": "f00ec4731faa23b3e714d00e88d4d10e2df5c0a427d3a2b4ae6e3526fdd14ef7",
    "vision_wasm_nosimd_internal.js": "927def7b465c51b86e4b3060f93646aca4e27121f4b8fc0483786e407ea9cf1f",
    "vision_wasm_nosimd_internal.wasm": "3821ea9b1f7fb8c549ef2a064ef5c85750bf375c545a49fd6eea0df44a95f1f4",
}
ROOT = Path(__file__).resolve().parents[2]
STATIC = ROOT / "communicator" / "workspace" / "vision"


def asset_path(name):
    if name.endswith(".task"):
        return ROOT / "build" / name
    base = ROOT / "node_modules" / "@mediapipe" / "tasks-vision"
    return base / name if name.endswith(".mjs") else base / "wasm" / name


def verified(name):
    path = asset_path(name)
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == HASHES[name]


def vision_router(headers):
    router = APIRouter()
    page_headers = {
        **headers,
        "Permissions-Policy": headers["Permissions-Policy"].replace("camera=()", "camera=(self)"),
        "Content-Security-Policy": headers["Content-Security-Policy"] + "; worker-src 'self'; media-src 'self' blob:",
    }
    worker_headers = {
        **headers,
        "Content-Security-Policy": "default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; connect-src 'self'",
    }

    @router.get("/vision")
    def practice():
        page = (STATIC / "index.html").read_text(encoding="utf-8")
        for locale in ("en", "ur-PK"):
            words = (STATIC.parent / "locales" / f"{locale}.json").read_text(encoding="utf-8")
            page = page.replace("{{" + locale + "}}", escape(words, quote=False))
        return HTMLResponse(page, headers=page_headers)

    @router.get("/vision/{name}")
    def vision_asset(name: str):
        if name in {"camera.js", "blink.js", "landmarks.worker.js", "practice.css", "calibration.js", "gaze.js", "writer.js"}:
            policy = worker_headers if name == "landmarks.worker.js" else headers
            return FileResponse(STATIC / name, headers=policy)
        if name not in HASHES:
            raise HTTPException(404)
        if not verified(name):
            raise HTTPException(503, "Local vision asset missing or unverified")
        mime = {".wasm": "application/wasm", ".task": "application/octet-stream"}
        return FileResponse(asset_path(name), media_type=mime.get(Path(name).suffix, "text/javascript"), headers=headers)

    return router


if __name__ == "__main__":
    import urllib.request

    target = asset_path("face_landmarker.task")
    if not target.exists():
        target.parent.mkdir(exist_ok=True)
        with urllib.request.urlopen(MODEL_URL, timeout=60) as response:
            content = response.read(5_000_000)
        if hashlib.sha256(content).hexdigest() != HASHES[target.name]:
            raise SystemExit("Face Landmarker checksum mismatch")
        with target.open("xb") as model:
            model.write(content)
    for filename in HASHES:
        if not verified(filename):
            raise SystemExit(f"Missing or mismatched {filename}. Check npm ci and model version.")
    print("Verified the local model, runtime and WebAssembly files.")
