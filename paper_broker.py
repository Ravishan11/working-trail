"""Paper execution. Orders are never sent to CoinDCX.

A simulated market order waits SIM_LATENCY_MS (like a real round-trip), then
walks the LIVE order book level by level, so fills include real spread and
depth slippage. If the streamed book is stale, a fresh REST snapshot is used.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from config import settings as S
from market_data import OrderBook, PairState
from risk_manager import effective_fee

log = logging.getLogger("paper")


@dataclass
class Fill:
    price: float
    qty: float
    fee_usdt: float
    slippage_pct: float
    book_source: str


class PaperBroker:
    def __init__(self, client):
        self.client = client

    async def _book(self, st: PairState) -> tuple[OrderBook, str]:
        if st.book.best_bid() and st.book.best_ask() and st.book.age() <= S.stale_book_sec:
            return st.book, "stream"
        try:
            raw = await self.client.orderbook(st.pair, 20)
            ob = OrderBook()
            ob.apply(raw, snapshot=True)
            if ob.best_bid() and ob.best_ask():
                st.book.apply(raw, snapshot=True)
                return ob, "rest"
        except Exception as e:
            log.warning("orderbook snapshot failed for %s: %s", st.pair, e)
        return st.book, "stale"

    async def market(self, st: PairState, side: str, qty: float) -> Fill:
        if S.sim_latency_ms > 0:
            await asyncio.sleep(S.sim_latency_ms / 1000)
        book, source = await self._book(st)
        bb, ba = book.best_bid(), book.best_ask()
        fee_rate = effective_fee(st.instrument)
        if bb and ba:
            mid = (bb + ba) / 2
            avg, filled, worst = book.walk(side, qty)
            if filled < qty:  # book depth exhausted: remainder 0.1% beyond the worst level
                pen = (worst or mid) * (1.001 if side == "buy" else 0.999)
                avg = (avg * filled + pen * (qty - filled)) / qty
            price = avg
        else:
            ref = st.price()
            mid = ref
            price = ref * (1 + S.max_slippage_pct / 100 if side == "buy" else 1 - S.max_slippage_pct / 100)
            source = "ltp-fallback"
        slip = abs(price - mid) / mid * 100 if mid else 0.0
        return Fill(price, qty, price * qty * fee_rate, slip, source)
