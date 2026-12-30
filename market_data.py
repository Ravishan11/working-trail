"""Live market state: order books, last/mark prices, funding, and candles."""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import pandas as pd


class OrderBook:
    def __init__(self):
        self.bids: dict[float, float] = {}
        self.asks: dict[float, float] = {}
        self.version = 0
        self.updated = 0.0  # local monotonic-ish wall time

    def apply(self, data: dict, snapshot: bool) -> None:
        vs = int(data.get("vs") or 0)
        if not snapshot and vs and self.version and vs <= self.version:
            return
        if snapshot:
            self.bids, self.asks = {}, {}
        for side, book in (("bids", self.bids), ("asks", self.asks)):
            for p, q in (data.get(side) or {}).items():
                p, q = float(p), float(q)
                if q <= 0:
                    book.pop(p, None)
                else:
                    book[p] = q
        if vs:
            self.version = vs
        self.updated = time.time()
        self._trim()

    def _trim(self, keep: int = 60):
        if len(self.bids) > keep:
            for p in sorted(self.bids)[:-keep]:
                del self.bids[p]
        if len(self.asks) > keep:
            for p in sorted(self.asks)[keep:]:
                del self.asks[p]
        # remove crossed levels left by missed deltas
        bb, ba = self.best_bid(), self.best_ask()
        while bb and ba and bb >= ba:
            if len(self.bids) >= len(self.asks):
                del self.bids[bb]
            else:
                del self.asks[ba]
            bb, ba = self.best_bid(), self.best_ask()

    def best_bid(self) -> float | None:
        return max(self.bids) if self.bids else None

    def best_ask(self) -> float | None:
        return min(self.asks) if self.asks else None

    def age(self) -> float:
        return time.time() - self.updated if self.updated else 1e9

    def walk(self, side: str, qty: float) -> tuple[float, float, float]:
        """Simulate a market order. side='buy' consumes asks, 'sell' consumes bids.
        Returns (avg_price, filled_qty, worst_price)."""
        levels = sorted(self.asks.items()) if side == "buy" else sorted(self.bids.items(), reverse=True)
        remaining, cost, worst = qty, 0.0, 0.0
        for price, size in levels:
            take = min(size, remaining)
            cost += take * price
            remaining -= take
            worst = price
            if remaining <= 1e-12:
                break
        filled = qty - max(remaining, 0.0)
        return (cost / filled if filled > 0 else 0.0), filled, worst

    def slippage_pct(self, side: str, qty: float) -> float | None:
        bb, ba = self.best_bid(), self.best_ask()
        if not bb or not ba:
            return None
        mid = (bb + ba) / 2
        avg, filled, _ = self.walk(side, qty)
        if filled < qty * 0.999:
            return None
        return abs(avg - mid) / mid * 100

    def depth_metrics(self, levels: int = 10) -> dict:
        """Top-of-book liquidity summary. Imbalance is in [-1,+1].

        Positive imbalance means more bid notional than ask notional in the
        selected levels; negative means more ask notional. This is visible
        liquidity only and can change/cancel quickly, so callers should use it
        as confirmation rather than a standalone signal.
        """
        bb, ba = self.best_bid(), self.best_ask()
        if not bb or not ba or levels <= 0:
            return {"available": False}
        bids = sorted(self.bids.items(), reverse=True)[:levels]
        asks = sorted(self.asks.items())[:levels]
        if not bids or not asks:
            return {"available": False}
        bid_notional = sum(float(p) * float(q) for p, q in bids)
        ask_notional = sum(float(p) * float(q) for p, q in asks)
        total = bid_notional + ask_notional
        mid = (bb + ba) / 2
        return {
            "available": total > 0,
            "levels": levels,
            "bid_notional": bid_notional,
            "ask_notional": ask_notional,
            "imbalance": (bid_notional - ask_notional) / total if total > 0 else 0.0,
            "bid_share": bid_notional / total if total > 0 else 0.5,
            "spread_pct": (ba - bb) / mid * 100 if mid > 0 else None,
        }


class CandleBuilder:
    """Keeps closed bars for one pair at `tf_min` and builds the forming bar from trades."""

    def __init__(self, tf_min: int, maxlen: int = 1500):
        self.tf_ms = tf_min * 60_000
        self.bars: deque[dict] = deque(maxlen=maxlen)
        self.current: dict | None = None

    def bucket(self, ts_ms: int) -> int:
        return ts_ms - (ts_ms % self.tf_ms)

    def load(self, bars: list[dict]) -> None:
        self.bars.clear()
        for b in bars:
            self.bars.append(dict(b))
        self.current = None

    def on_trade(self, price: float, qty: float, ts_ms: int) -> dict | None:
        """Returns the bar that just closed, if this trade opened a new bucket."""
        b = self.bucket(ts_ms)
        closed = None
        if self.current and b < self.current["time"]:
            return None  # out-of-order trade for an earlier bucket
        if self.current and b > self.current["time"]:
            closed = self._close_current()
        if self.bars and b <= self.bars[-1]["time"] and not self.current:
            return closed  # late trade for an already-closed bar
        if not self.current:
            o = self.bars[-1]["close"] if self.bars else price
            self.current = {"time": b, "open": o, "high": max(o, price), "low": min(o, price),
                            "close": price, "volume": 0.0}
        c = self.current
        c["high"] = max(c["high"], price)
        c["low"] = min(c["low"], price)
        c["close"] = price
        c["volume"] += qty
        return closed

    def roll(self, now_ms: int) -> dict | None:
        """Close the forming bar on the clock even if no trade arrives."""
        if self.current and self.bucket(now_ms) > self.current["time"]:
            return self._close_current()
        return None

    def _close_current(self) -> dict:
        c = self.current
        self.bars.append(c)
        self.current = None
        return c

    def replace_closed(self, bars: list[dict]) -> None:
        """Reconcile recently closed bars with exchange-official candles."""
        if not bars:
            return
        cutoff = self.current["time"] if self.current else None
        merged = {b["time"]: b for b in self.bars}
        for nb in bars:
            if cutoff is None or nb["time"] < cutoff:
                merged[nb["time"]] = dict(nb)
        ordered = [merged[k] for k in sorted(merged)]
        self.bars.clear()
        self.bars.extend(ordered[-self.bars.maxlen:])

    def frame(self) -> pd.DataFrame:
        df = pd.DataFrame(list(self.bars))
        if df.empty:
            return df
        df.index = pd.to_datetime(df["time"], unit="ms", utc=True)
        return df


@dataclass
class PairState:
    pair: str
    book: OrderBook = field(default_factory=OrderBook)
    ltp: float = 0.0
    ltp_ts: int = 0            # exchange trade timestamp (ms)
    ltp_local: float = 0.0     # local receive time (s), ANY price source
    # Local receive time of the last real TRADE print. Kept apart from ltp_local
    # because the ticker fallback has to ask "has the trade stream gone quiet?", and
    # ltp_local is refreshed by the fallback itself - using it would let the first
    # ticker update switch the fallback off and freeze the pair.
    trade_local: float = 0.0
    mark: float = 0.0
    funding_rate: float = 0.0
    change_24h: float = 0.0
    volume_24h: float = 0.0
    candles: CandleBuilder | None = None
    last_latency_ms: float = 0.0
    recent_trades: deque = field(default_factory=lambda: deque(maxlen=50))
    instrument: dict = field(default_factory=dict)
    signal_check: dict = field(default_factory=dict)
    last_signal_bar: int = 0   # newest bar already evaluated (never act on it twice)
    # Per-source copy of the above. Two chart handlers can run on the same bar close
    # when SIGNAL_SOURCE was switched while a position is still open, and a single
    # shared marker would let the first one silence the second.
    seen_bars: dict = field(default_factory=dict)

    def seen_bar(self, source: str) -> int:
        """Newest bar this source has already evaluated.

        ``last_signal_bar`` stays the shared marker and mark_bar() only ever raises it,
        so normally it is >= the per-source value and this returns the per-source one.
        When it is moved BACKWARDS - a deliberate reset, or a replayed gap after a
        restart - that reset must apply to every source, hence the min().
        """
        return min(self.seen_bars.get(source, 0), self.last_signal_bar)

    def mark_bar(self, source: str, bar_time: int) -> None:
        self.seen_bars[source] = bar_time
        self.last_signal_bar = max(self.last_signal_bar, bar_time)

    def price(self) -> float:
        return self.ltp or self.mark
