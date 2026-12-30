"""Async REST wrapper for the CoinDCX endpoints this bot needs.

Only public market-data endpoints and one optional read-only authenticated call
(USDT/INR futures conversion rate) are used. This module contains NO order
placement code: the bot is paper-trading only.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import time
from typing import Any

import aiohttp

from config import settings

log = logging.getLogger("client")


class CoinDCXError(Exception):
    pass


class CoinDCXClient:
    def __init__(self, timeout: float = 10.0):
        self._timeout = aiohttp.ClientTimeout(total=timeout)
        self._session: aiohttp.ClientSession | None = None

    async def __aenter__(self):
        await self.open()
        return self

    async def __aexit__(self, *exc):
        await self.close()

    async def open(self):
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=self._timeout)

    async def close(self):
        if self._session and not self._session.closed:
            await self._session.close()

    # ------------------------------------------------------------------ core
    async def _request(self, method: str, url: str, *, params=None, body: dict | None = None,
                       signed: bool = False, retries: int = 4) -> Any:
        await self.open()
        delay = 0.5
        last_err: Exception | None = None
        for attempt in range(retries + 1):
            headers = {"Content-Type": "application/json"}
            data = None
            if body is not None:
                payload = dict(body)
                if signed:
                    payload["timestamp"] = int(time.time() * 1000)
                data = json.dumps(payload, separators=(",", ":"))
                if signed:
                    sig = hmac.new(settings.api_secret.encode(), data.encode(), hashlib.sha256).hexdigest()
                    headers["X-AUTH-APIKEY"] = settings.api_key
                    headers["X-AUTH-SIGNATURE"] = sig
            try:
                async with self._session.request(method, url, params=params, data=data, headers=headers) as r:
                    text = await r.text()
                    if r.status == 429 or r.status >= 500:
                        raise CoinDCXError(f"HTTP {r.status}: {text[:200]}")
                    if r.status >= 400:
                        # client errors are not retried
                        raise CoinDCXError(f"HTTP {r.status} (no retry): {text[:300]}")
                    return json.loads(text) if text else None
            except CoinDCXError as e:
                if "(no retry)" in str(e):
                    raise
                last_err = e
            except (aiohttp.ClientError, asyncio.TimeoutError, json.JSONDecodeError) as e:
                last_err = e
            if attempt < retries:
                log.debug("retry %s %s in %.1fs (%s)", method, url, delay, last_err)
                await asyncio.sleep(delay)
                delay = min(delay * 2, 8)
        raise CoinDCXError(f"{method} {url} failed after {retries + 1} attempts: {last_err}")

    # --------------------------------------------------------------- futures
    async def active_instruments(self, margin: str = "INR") -> list[str]:
        url = f"{settings.api_base}/exchange/v1/derivatives/futures/data/active_instruments"
        return await self._request("GET", url, params={"margin_currency_short_name[]": margin})

    async def instrument(self, pair: str, margin: str = "INR") -> dict:
        url = f"{settings.api_base}/exchange/v1/derivatives/futures/data/instrument"
        data = await self._request("GET", url, params={"pair": pair, "margin_currency_short_name": margin})
        return data.get("instrument", data) if isinstance(data, dict) else data

    async def candles(self, pair: str, from_s: int, to_s: int, resolution: str = "5") -> list[dict]:
        """resolution: '1' | '5' | '60' | '1D'. Timestamps in seconds; returned `time` is ms."""
        url = f"{settings.public_base}/market_data/candlesticks"
        data = await self._request("GET", url, params={
            "pair": pair, "from": from_s, "to": to_s, "resolution": resolution, "pcode": "f"})
        rows = data.get("data", []) if isinstance(data, dict) else (data or [])
        out = [{"time": int(c["time"]), "open": float(c["open"]), "high": float(c["high"]),
                "low": float(c["low"]), "close": float(c["close"]), "volume": float(c["volume"])}
               for c in rows]
        out.sort(key=lambda c: c["time"])
        return out

    async def candles_range(self, pair: str, from_s: int, to_s: int, resolution: str = "5",
                            chunk_bars: int = 900) -> list[dict]:
        step = {"1": 60, "5": 300, "60": 3600, "1D": 86400}[resolution] * chunk_bars
        out: dict[int, dict] = {}
        start = from_s
        while start < to_s:
            end = min(start + step, to_s)
            for c in await self.candles(pair, start, end, resolution):
                out[c["time"]] = c
            start = end
        return [out[k] for k in sorted(out)]

    async def current_prices(self) -> dict[str, dict]:
        url = f"{settings.public_base}/market_data/v3/current_prices/futures/rt"
        data = await self._request("GET", url, retries=1)
        return data.get("prices", {}) if isinstance(data, dict) else {}

    async def orderbook(self, pair: str, depth: int = 20) -> dict:
        url = f"{settings.public_base}/market_data/v3/orderbook/{pair}-futures/{depth}"
        return await self._request("GET", url, retries=1)

    # ------------------------------------------------------------ conversion
    async def usdt_inr_rate(self) -> tuple[float, str]:
        """Returns (rate, source). Priority: .env override -> CoinDCX futures
        conversion (needs API key) -> CoinDCX spot USDTINR last price."""
        if settings.usdt_inr_override > 0:
            return settings.usdt_inr_override, "manual (.env)"
        if settings.api_key and settings.api_secret:
            try:
                url = f"{settings.api_base}/api/v1/derivatives/futures/data/conversions"
                data = await self._request("POST", url, body={}, signed=True, retries=1)
                for row in data or []:
                    if row.get("margin_currency_short_name") == "INR":
                        return float(row["conversion_price"]), "CoinDCX futures conversion"
            except Exception as e:  # fall through to spot proxy
                log.warning("Futures conversion rate unavailable (%s); using spot USDTINR.", e)
        tick = await self._request("GET", f"{settings.api_base}/exchange/ticker")
        for t in tick or []:
            if t.get("market") == "USDTINR":
                return float(t["last_price"]), "CoinDCX spot USDTINR (proxy)"
        raise CoinDCXError("Could not determine USDT/INR rate; set USDT_INR_RATE in .env")
