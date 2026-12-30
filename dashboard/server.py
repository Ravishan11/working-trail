"""Local dashboard: pushes every live tick to the browser over a WebSocket."""
from __future__ import annotations

import csv
import io
from datetime import datetime, timezone

import asyncio
import json
import math
from pathlib import Path

from fastapi import Body, FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response

STATIC = Path(__file__).parent / "static"
# Nov24: header the dashboard page adds to every POST. A page on another site
# cannot set a custom header on a cross-origin request without a CORS preflight,
# and this app answers no preflight, so drive-by "Close all" / "Reset" clicks
# from another tab are refused. This is NOT a login: anyone who can open the
# dashboard itself (e.g. on your LAN with DASHBOARD_HOST=auto) can still use it.
CSRF_HEADER = "x-astra-dashboard"


def clean(o):
    """Make data strict-JSON safe (NaN/inf -> null, numpy scalars -> float)."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if hasattr(o, "item"):  # numpy scalar
        return clean(o.item())
    return o


def dumps(o) -> str:
    return json.dumps(clean(o), separators=(",", ":"))


def _iso(ts):
    """Epoch seconds -> readable UTC stamp; blank when missing."""
    try:
        return datetime.fromtimestamp(float(ts), timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError):
        return ""


class SafeJSON(JSONResponse):
    def render(self, content) -> bytes:
        return dumps(content).encode()


def create_app(engine) -> FastAPI:
    app = FastAPI(title="CoinDCX Paper Bot", docs_url=None, redoc_url=None)

    @app.middleware("http")
    async def require_dashboard_header(request: Request, call_next):
        if request.method == "POST" and request.headers.get(CSRF_HEADER) != "1":
            return JSONResponse({"ok": False, "error": "missing dashboard header"},
                                status_code=403)
        return await call_next(request)

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/api/snapshot")
    async def snapshot():
        return SafeJSON(engine.snapshot())

    @app.get("/api/candles/{pair}")
    async def candles(pair: str):
        return SafeJSON(engine.candles_view(pair))

    @app.get("/api/trades.csv")
    def trades_csv():
        """Full closed-trade history as CSV. Streams from SQLite, so it is the whole
        history rather than the 100 rows the dashboard keeps in view."""
        rows = engine.store.all_trades()
        cols = ["closed_at", "pair", "side", "entry", "exit", "qty", "pnl_inr", "r_multiple",
                "max_pnl", "min_pnl", "fees_inr", "funding_inr", "reason", "opened_at",
                "position_id"]
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(cols)
        for t in rows:
            w.writerow([_iso(t.get(c)) if c in ("opened_at", "closed_at") else t.get(c, "")
                        for c in cols])
        stamp = datetime.now().strftime("%Y%m%d_%H%M")
        return Response(buf.getvalue(), media_type="text/csv", headers={
            "Content-Disposition": f'attachment; filename="astra_trades_{stamp}.csv"'})

    @app.post("/api/pause")
    async def pause():
        engine.set_paused(True)
        return {"ok": True}

    @app.post("/api/resume")
    async def resume():
        engine.set_paused(False)
        return {"ok": True}

    @app.post("/api/close/{pair}")
    async def close(pair: str):
        await engine.close_pair(pair, "manual")
        return {"ok": True}

    @app.get("/api/settings")
    async def get_settings():
        return SafeJSON(engine.live_settings())

    @app.post("/api/settings")
    async def set_settings(data: dict = Body(...)):
        try:
            return SafeJSON({"ok": True, **engine.update_live_settings(data)})
        except (ValueError, TypeError) as e:
            return SafeJSON({"ok": False, "error": str(e)}, status_code=400)

    @app.post("/api/settings/reset")
    async def reset_settings():
        return SafeJSON({"ok": True, **engine.reset_live_settings()})

    @app.post("/api/flatten")
    async def flatten():
        await engine.flatten("manual_flatten")
        return {"ok": True}

    @app.post("/api/cooldowns/reset")
    async def reset_cooldowns():
        """Clear global/pair cooldowns for test runs without deleting trade history."""
        return SafeJSON(engine.reset_cooldowns())

    @app.post("/api/cooldowns/reset_all")
    async def reset_cooldowns_and_count():
        """Nov25: also restart today's trade counter (history kept)."""
        return SafeJSON(engine.reset_cooldowns(include_daily=True))

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        q: asyncio.Queue = asyncio.Queue(maxsize=5000)
        engine.subscribers.add(q)
        try:
            await sock.send_text(dumps({"type": "snapshot", "data": engine.snapshot()}))
            while True:
                msg = await q.get()
                batch = [msg]
                while not q.empty() and len(batch) < 200:  # drain without waiting: zero added delay
                    batch.append(q.get_nowait())
                await sock.send_text(dumps({"type": "batch", "data": batch} if len(batch) > 1 else msg))
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            engine.subscribers.discard(q)

    return app
