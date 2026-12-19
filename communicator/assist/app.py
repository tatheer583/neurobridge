"""Serve read-only interface assets. Drafts never enter this application."""

from html import escape
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse

from communicator.assist.vision import vision_router
from communicator.backend.local import LocalResearchOnly

WORKSPACE = Path(__file__).resolve().parents[1] / "workspace"
BOARD = WORKSPACE.parent / "frontend" / "board.html"
ASSETS = {"styles.css", "mark.svg", "main.js", "icons.js", "access.js", "speech.js", "state.js", "review.js"}
HEADERS = {
    "Cache-Control": "no-store",
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; "
        "connect-src 'none'; form-action 'none'; frame-ancestors 'none'; base-uri 'none'"
    ),
    "Permissions-Policy": "camera=(), microphone=(), geolocation=(), display-capture=()",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
}


def create_app() -> FastAPI:
    service = FastAPI(title="NeuroBridge · Communicate", openapi_url=None)
    service.add_middleware(LocalResearchOnly)
    service.include_router(vision_router(HEADERS))

    @service.get("/")
    def home():
        return RedirectResponse("/communicate", headers=HEADERS)

    @service.get("/communicate")
    def communicate():
        page = (WORKSPACE / "index.html").read_text(encoding="utf-8")
        # Embed both dictionaries as inert text. No fetching after startup.
        for locale in ("en", "ur-PK"):
            data = (WORKSPACE / "locales" / f"{locale}.json").read_text(encoding="utf-8")
            page = page.replace("{{" + locale + "}}", escape(data, quote=False))
        return HTMLResponse(page, headers=HEADERS)

    @service.get("/assets/{name}")
    def asset(name: str):
        if name not in ASSETS:
            raise HTTPException(404)
        media = {".css": "text/css", ".svg": "image/svg+xml", ".js": "text/javascript"}[Path(name).suffix]
        return FileResponse(WORKSPACE / name, media_type=media, headers=HEADERS)

    @service.get("/board")
    def board():
        # The portable document owns its own inline-only CSP.
        headers = {k: v for k, v in HEADERS.items() if k != "Content-Security-Policy"}
        return FileResponse(BOARD, headers=headers)

    @service.get("/api/v2/capabilities")
    def capabilities():
        return JSONResponse(
            {
                "input": ["typing", "pointer", "switch_scan"],
                "locales": ["en", "ur-PK"],
                "speech": "device_local_if_available",
                "storage": "tab_memory",
                "camera": False,
                "eeg": False,
                "external_delivery": False,
                "cloud": False,
            },
            headers=HEADERS,
        )

    return service


app = create_app()
