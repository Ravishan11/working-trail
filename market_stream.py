"""CoinDCX futures WebSocket (Socket.IO) stream with heartbeat, watchdog and
automatic re-subscription. Public channels only, no API key required."""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from typing import Awaitable, Callable

import socketio

from config import settings as S

log = logging.getLogger("stream")

Handler = Callable[[str, str, dict], Awaitable[None] | None]
_PAIR_RE = re.compile(r"^([A-Z0-9]+-[A-Z0-9]+_[A-Z0-9]+)")


def _parse(args) -> tuple[str | None, dict]:
    """Socket.IO payloads arrive as {'channel':..,'data': '<json str>'} or variants."""
    channel, data = None, {}
    for a in args:
        if isinstance(a, str) and a.startswith("{"):
            try:
                a = json.loads(a)
            except ValueError:
                continue
        if isinstance(a, str):
            channel = channel or a
            continue
        if isinstance(a, dict):
            channel = channel or a.get("channel") or a.get("channelName")
            inner = a.get("data", a)
            if isinstance(inner, str):
                try:
                    inner = json.loads(inner)
                except ValueError:
                    inner = {}
            if isinstance(inner, list) and inner and isinstance(inner[0], dict):
                inner = inner[0]
            if isinstance(inner, dict):
                data = inner
                channel = channel or inner.get("channel")
    return channel, data


def pair_from(channel: str | None, data: dict) -> str | None:
    s = data.get("s") or data.get("pair")
    if isinstance(s, str) and "-" in s:
        return s
    if channel:
        m = _PAIR_RE.match(channel)
        if m:
            return m.group(1)
    # Dec28: order-book messages name the coin "ETHUSDT", with no channel. Unmatched,
    # every one was dropped, so the bot never had a live book or a depth check.
    if isinstance(s, str) and data.get("pr") == "futures" and s.endswith("USDT") and len(s) > 4:
        return f"B-{s[:-4]}_USDT"
    return None


class MarketStream:
    EVENTS = ("new-trade", "price-change", "depth-snapshot", "depth-update",
              "currentPrices@futures#update", "candlestick")

    def __init__(self, on_event: Handler):
        self.on_event = on_event
        self.pairs: set[str] = set()
        # reconnection handled by run() so there is exactly one reconnect loop
        self.sio = socketio.AsyncClient(reconnection=False, logger=False, engineio_logger=False)
        self.connected = False
        self.last_msg = 0.0
        self.msg_count = 0
        self._stop = False
        self._register()

    def _channels(self, pair: str) -> list[str]:
        return [f"{pair}@trades-futures", f"{pair}@prices-futures", f"{pair}@orderbook@20-futures"]

    def _register(self):
        @self.sio.event
        async def connect():
            self.connected = True
            self.last_msg = time.time()
            log.info("WebSocket connected: %s", S.socket_url)
            await self.sio.emit("join", {"channelName": "currentPrices@futures@rt"})
            for p in list(self.pairs):
                for ch in self._channels(p):
                    await self.sio.emit("join", {"channelName": ch})

        @self.sio.event
        async def disconnect(*_):
            self.connected = False
            log.warning("WebSocket disconnected")

        for ev in self.EVENTS:
            self.sio.on(ev, self._make_handler(ev))

    def _make_handler(self, ev: str):
        async def handler(*args):
            self.last_msg = time.time()
            self.msg_count += 1
            channel, data = _parse(args)
            try:
                res = self.on_event(ev, channel or "", data)
                if asyncio.iscoroutine(res):
                    await res
            except Exception:
                log.exception("handler error for %s", ev)
        return handler

    async def subscribe(self, pairs: list[str]):
        new = [p for p in pairs if p not in self.pairs]
        self.pairs.update(pairs)
        if self.connected:
            for p in new:
                for ch in self._channels(p):
                    await self.sio.emit("join", {"channelName": ch})

    async def unsubscribe(self, pairs: list[str]):
        for p in pairs:
            if p in self.pairs:
                self.pairs.discard(p)
                if self.connected:
                    for ch in self._channels(p):
                        await self.sio.emit("leave", {"channelName": ch})

    async def run(self):
        backoff = 1
        while not self._stop:
            try:
                if not self.sio.connected:
                    await self.sio.connect(S.socket_url, transports=["websocket"], wait_timeout=15)
                backoff = 1
                await self._heartbeat_and_watch()
            except Exception as e:
                self.connected = False
                log.warning("WebSocket error: %s (reconnecting in %ss)", e, backoff)
                try:
                    await self.sio.disconnect()
                except Exception:
                    pass
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30)

    async def _heartbeat_and_watch(self):
        last_ping = 0.0
        while not self._stop and self.sio.connected:
            await asyncio.sleep(1)
            now = time.time()
            if now - last_ping >= 25:
                last_ping = now
                try:
                    await self.sio.emit("ping", {"data": "ping"})
                except Exception:
                    pass
            if self.last_msg and now - self.last_msg > 30:
                raise ConnectionError("no market data for 30s")

    async def stop(self):
        self._stop = True
        try:
            await self.sio.disconnect()
        except Exception:
            pass
