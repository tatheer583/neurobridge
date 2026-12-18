"""Shared loopback boundary for the two research-only ASGI applications."""

from starlette.datastructures import URL, Headers
from starlette.responses import PlainTextResponse

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


class LocalResearchOnly:
    """Reject non-local peers, unexpected Host values and cross-origin requests."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] not in {"http", "websocket"}:
            return await self.app(scope, receive, send)
        headers = Headers(scope=scope)
        peer = scope.get("client")
        hosts = headers.getlist("host")
        origins = headers.getlist("origin")
        allowed = bool(peer and peer[0] in LOCAL_HOSTS and len(hosts) == 1)
        if allowed:
            try:
                url = URL(scope=scope)
                scheme = "https" if scope["scheme"] in ("https", "wss") else "http"
                allowed = url.hostname in LOCAL_HOSTS and url.username is None
                if origins or scope["type"] == "websocket":
                    allowed = allowed and origins == [f"{scheme}://{hosts[0]}"]
            except ValueError:
                allowed = False
        if allowed:
            return await self.app(scope, receive, send)
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
        else:
            await PlainTextResponse("Local research access only", status_code=403)(scope, receive, send)
