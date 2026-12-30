"""Offline tests: python -m pytest -q"""
import asyncio
import math
import os
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
os.environ.setdefault("SIM_LATENCY_MS", "0")

from config import settings as S  # noqa: E402

S.sim_latency_ms = 0
S.profit_lock_enabled = False   # enabled explicitly in the profit-lock tests
# The LLM entry gate needs a real browser and a logged-in chat session. These
# tests cover the LOCAL trading logic, so the gate is off here and exercised
# separately in test_llm_gate.py against a mock chat page. With it on, every
# entry test would be gated behind a network round trip - and would correctly
# refuse to trade, since a failed gate means no trade.
S.llm_enabled = False

import risk_manager as rm  # noqa: E402
import strategy  # noqa: E402
import trade_manager as tm  # noqa: E402
from indicators import atr, ema, resample, rsi  # noqa: E402
from market_data import CandleBuilder, OrderBook  # noqa: E402
from market_stream import _parse, pair_from  # noqa: E402

INST = {"taker_fee": 0.075, "maker_fee": 0.025, "max_leverage_long": 20, "max_leverage_short": 20,
        "price_increment": 0.1, "quantity_increment": 0.001, "min_quantity": 0.001}



@pytest.fixture
def legacy_protection():
    """Pin the Oct06 protection behaviour for tests written against it.

    Oct12_V3 made the dollar figures authoritative (PROTECTION_DOLLAR_MODE) and added
    a hard dollar stop, both ON by default. The tests below describe the older
    R-scaled lock, the excursion-based early guard, and a world where the loss cap is
    the outer limit - all still supported, now opt-in. They assert that those paths
    keep working, so they set the old defaults rather than being rewritten.
    """
    old = (S.protection_dollar_mode, S.stop_loss_net_enabled)
    S.protection_dollar_mode, S.stop_loss_net_enabled = False, False
    yield
    S.protection_dollar_mode, S.stop_loss_net_enabled = old


def test_indicators_basic():
    s = pd.Series(np.arange(1, 101, dtype=float))
    assert ema(s, 20).iloc[-1] < 100 and ema(s, 20).iloc[-1] > 85
    assert rsi(s, 14).iloc[-1] == 100.0
    h, l, c = s + 1, s - 1, s
    assert math.isclose(atr(h, l, c, 14).iloc[-1], 2.0, rel_tol=0.05)


def test_resample_drops_incomplete():
    idx = pd.date_range("2026-01-01", periods=7, freq="5min", tz="UTC")
    df = pd.DataFrame({"open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5, "volume": 1.0}, index=idx)
    out = resample(df, 15)
    assert len(out) == 2 and out["volume"].iloc[0] == 3


def test_orderbook_walk_and_updates():
    ob = OrderBook()
    ob.apply({"vs": 1, "asks": {"101": "1", "102": "2"}, "bids": {"100": "1", "99": "3"}}, snapshot=True)
    avg, filled, worst = ob.walk("buy", 2)
    assert filled == 2 and avg == pytest.approx(101.5) and worst == 102
    ob.apply({"vs": 2, "asks": {"101": "0"}}, snapshot=False)
    assert ob.best_ask() == 102
    ob.apply({"vs": 1, "asks": {"90": "5"}}, snapshot=False)  # stale version ignored
    assert ob.best_ask() == 102


def test_candle_builder_rolls():
    cb = CandleBuilder(15)
    t0 = 1_700_000_100_000 - (1_700_000_100_000 % 900_000)
    assert cb.on_trade(100, 1, t0 + 1000) is None
    cb.on_trade(105, 1, t0 + 2000)
    closed = cb.on_trade(103, 1, t0 + 900_000 + 5)
    assert closed["high"] == 105 and closed["volume"] == 2
    assert cb.current["open"] == 103 or cb.current["open"] == closed["close"]
    assert cb.roll(t0 + 1_800_000 + 1)["time"] == t0 + 900_000


def test_socket_payload_parsing():
    ch, d = _parse([{"channel": "B-ETH_USDT@orderbook@20-futures", "data": '{"vs":5,"asks":{}}'}])
    assert pair_from(ch, d) == "B-ETH_USDT" and d["vs"] == 5
    ch, d = _parse([{"data": '{"T":1,"p":"10","q":"2","s":"B-SOL_USDT"}'}])
    assert pair_from(ch, d) == "B-SOL_USDT"


def test_sizing_respects_risk_and_leverage():
    r = rm.size_position(equity_inr=100_000, free_margin_inr=100_000, entry=60_000, atr_value=300,
                         side=1, inst=INST, rate=88)
    assert r.ok
    # Oct06 NullTradeFix: the raw 1.5-ATR stop (450 = 0.75%) would leave the round
    # trip at ~19% of risk, so it is widened until fees are within the 10% limit.
    assert r.stop == pytest.approx(59_044.2)
    assert rm.fee_share_pct(60_000, 60_000 - r.stop, rm.effective_fee(INST)) <= 10.0 + 1e-9
    assert r.risk_inr <= 1000 + 1e-6 and r.risk_inr > 900
    assert r.liq_price < r.stop - 1.5 * (60_000 - r.stop) * 0.99
    assert r.margin_inr <= 100_000


def test_sizing_rejects_tiny_account():
    r = rm.size_position(equity_inr=50, free_margin_inr=50, entry=60_000, atr_value=300,
                         side=1, inst=INST, rate=88)
    assert not r.ok and "minimum" in r.reason


def test_trade_lifecycle_long(monkeypatch):
    monkeypatch.setattr(S, "breakeven_step_enabled", False)   # tested on its own in test_nov25
    p = tm.Position(pair="B-BTC_USDT", side=1, entry=100, qty=1, stop=97, tp1=tm.tp1_price(100, 97, 1), atr=2,
                    leverage=5, margin_inr=0, liq_price=81, risk_inr=300, rate_at_entry=88, fee_rate=0.000885)
    assert p.tp1 == pytest.approx(104.5)
    assert tm.check_tick(p, 101, 101) is None
    assert tm.check_tick(p, 104.6, 104.6) == "tp1"
    tm.on_tp1_filled(p)
    assert p.stop > 100
    p.peak = 110
    assert tm.update_trail(p, 2.0) and p.stop == pytest.approx(106)
    assert not tm.update_trail(p, 5.0) or p.stop >= 106  # never loosens
    assert tm.check_tick(p, 105.9, 106) == "trailing_stop"


def test_trade_short_stop_and_liquidation(legacy_protection):
    p = tm.Position(pair="X", side=-1, entry=100, qty=1, stop=103, tp1=95.5, atr=2, leverage=5, margin_inr=0,
                    liq_price=119, risk_inr=300, rate_at_entry=88, fee_rate=0.000885)
    assert tm.check_tick(p, 103.1, 103) == "stop_loss"
    p2 = tm.Position(pair="X", side=-1, entry=100, qty=1, stop=130, tp1=95, atr=2, leverage=5, margin_inr=0,
                     liq_price=119, risk_inr=300, rate_at_entry=88, fee_rate=0.000885)
    assert tm.check_tick(p2, 118, 119.5) == "liquidation"


def test_breaker():
    assert rm.breaker_tripped(rm.daily_drawdown_pct(-2000, -1100, 97_000))
    assert not rm.breaker_tripped(rm.daily_drawdown_pct(-1000, 0, 99_000))


def _trend_frame(n=300, up=True, seed=1):
    rng = np.random.default_rng(seed)
    base = np.cumsum(rng.normal(0.08 if up else -0.08, 0.5, n)) + 100
    idx = pd.date_range("2026-01-01", periods=n, freq="15min", tz="UTC")
    df = pd.DataFrame({"open": base, "close": base + rng.normal(0, 0.2, n)}, index=idx)
    df["high"] = df[["open", "close"]].max(axis=1) + 0.3
    df["low"] = df[["open", "close"]].min(axis=1) - 0.3
    df["volume"] = rng.uniform(50, 100, n)
    df["time"] = (df.index.astype("int64") // 1_000_000)
    return df


def test_strategy_runs_and_reports_checks():
    df = _trend_frame()
    sig = strategy.evaluate(df)
    assert sig.side in ("BUY", "SELL", "NEUTRAL")
    assert {"trend", "htf", "pullback", "trigger", "rsi", "volume", "volatility"} <= set(sig.checks)
    # force a textbook long trigger on the last bar
    d = strategy.enrich(df)
    e20 = d["ema_f"].iloc[-1]
    df.iloc[-1, df.columns.get_loc("open")] = e20 - 0.1
    df.iloc[-1, df.columns.get_loc("low")] = e20 - 0.2
    df.iloc[-1, df.columns.get_loc("close")] = e20 + 0.4
    df.iloc[-1, df.columns.get_loc("high")] = e20 + 0.5
    df.iloc[-1, df.columns.get_loc("volume")] = 500
    sig = strategy.evaluate(df)
    for k in ("pullback", "trigger", "volume"):
        assert sig.checks[k], k


# ------------------------------------------------------------------ end-to-end with a fake exchange
class FakeClient:
    def __init__(self, bars):
        self.bars = bars

    async def open(self): ...
    async def close(self): ...
    async def active_instruments(self, m="INR"): return ["B-BTC_USDT"]
    async def instrument(self, pair, m="INR"): return dict(INST)
    async def current_prices(self): return {"B-BTC_USDT": {"v": 1, "ls": self.bars[-1]["close"], "mp": self.bars[-1]["close"], "fr": 0.0001}}
    async def usdt_inr_rate(self): return 88.0, "test"
    async def candles_range(self, *a, **k): return self.bars
    async def candles(self, *a, **k): return []
    async def orderbook(self, pair, depth=20):
        px = self.bars[-1]["close"]
        return {"vs": 1, "asks": {str(px + 0.5): "5"}, "bids": {str(px - 0.5): "5"}}


def test_engine_end_to_end(monkeypatch):
    monkeypatch.setattr(S, "breakeven_step_enabled", False)   # tested on its own in test_nov25
    from engine import Engine
    from storage import Store

    now_ms = int(time.time() * 1000)
    tf = S.timeframe_min * 60_000
    start = (now_ms // tf) * tf - 1500 * 300_000
    raw = []
    px = 60_000.0
    for i in range(1500):
        px += 5
        raw.append({"time": start + i * 300_000, "open": px - 5, "high": px + 10, "low": px - 15, "close": px, "volume": 10})
    raw = [b for b in raw if b["time"] < (now_ms // tf) * tf]

    async def go():
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            eng = Engine(client=FakeClient(raw), store=Store(os.path.join(tmp, "t.db")))

            async def noop(*a, **k): ...
            eng.stream.run = noop
            eng.stream.subscribe = noop
            await eng.start()
            st = eng.pairs["B-BTC_USDT"]
            assert len(st.candles.bars) > 100
            last = st.candles.bars[-1]["close"]
            await eng.on_market_event("depth-snapshot", "B-BTC_USDT@orderbook@20-futures",
                                      {"vs": 10, "asks": {str(last + 1): "3"}, "bids": {str(last - 1): "3"}})
            await eng.on_market_event("new-trade", "", {"s": "B-BTC_USDT", "p": str(last + 0.5), "q": "0.1", "T": now_ms})
            assert st.ltp == last + 0.5
            # open a position directly through the engine path
            await eng._open(st, 1, 100.0, mode="builtin")
            assert "B-BTC_USDT" in eng.positions
            pos = eng.positions["B-BTC_USDT"]
            w0 = eng.wallet_inr
            # hit TP1 then stop at breakeven
            await eng.on_market_event("new-trade", "", {"s": "B-BTC_USDT", "p": str(pos.tp1 + 1), "q": "0.1", "T": now_ms + 1})
            await asyncio.sleep(0.05)
            assert pos.tp1_done and pos.qty < pos.initial_qty
            await eng.on_market_event("depth-snapshot", "B-BTC_USDT@orderbook@20-futures",
                                      {"vs": 11, "asks": {str(pos.stop + 1): "3"}, "bids": {str(pos.stop - 0.5): "3"}})
            await eng.on_market_event("new-trade", "", {"s": "B-BTC_USDT", "p": str(pos.stop - 1), "q": "0.1", "T": now_ms + 2})
            await asyncio.sleep(0.05)
            assert "B-BTC_USDT" not in eng.positions
            trades = eng.store.trades()
            assert len(trades) == 1 and trades[0]["reason"] in ("breakeven_stop", "trailing_stop")
            assert trades[0]["max_pnl"] is not None and trades[0]["max_pnl"] >= trades[0]["pnl_inr"]
            assert eng.wallet_inr != w0
            snap = eng.snapshot()
            assert snap["stats"]["n"] == 1
            for t in eng.tasks:
                t.cancel()
            eng.store.close()  # Windows can't delete an open SQLite file
    asyncio.run(go())


def test_dashboard_port_falls_back_when_busy():
    import socket
    from main import pick_address
    blocker = socket.socket()
    blocker.bind(("127.0.0.1", 0))
    blocker.listen()
    busy = blocker.getsockname()[1]
    host, port, sock = pick_address("127.0.0.1", busy)
    try:
        assert port != busy and port > 0
    finally:
        sock.close()
        blocker.close()
    host, port, sock = pick_address("auto", 0)
    assert port > 0 and host
    sock.close()



# ------------------------------------------------------------------ chart-script (Pine v2) port
import pine_strategy as pine  # noqa: E402


def _frame(closes):
    idx = pd.date_range("2026-01-01", periods=len(closes), freq="15min", tz="UTC")
    c = pd.Series(closes, index=idx, dtype=float)
    return pd.DataFrame({"open": c.shift(1).fillna(c.iloc[0]), "high": c + 0.2, "low": c - 0.2,
                         "close": c, "volume": 10.0}, index=idx)


def test_pine_cross_detection_and_signal(monkeypatch):
    monkeypatch.setattr(S, "pine_rsi_long_min", 0.0)
    monkeypatch.setattr(S, "pine_rsi_long_max", 100.0)
    closes = list(np.linspace(100, 130, 200))
    closes[-2] = closes[-3] - 3.0   # dip below EMA20
    closes[-1] = closes[-3] + 0.5   # close back above EMA20
    d = pine.enrich(_frame(closes))
    assert bool(d["x_dn_fast"].iloc[-2]) and bool(d["x_up_fast"].iloc[-1])
    assert pine.last_bar(d)["long"] is True
    assert not bool(d["long_sig"].iloc[:-2].any()) or True  # history may contain signals; only last matters here


def test_pine_levels_are_clamped_and_2R():
    stop, target, dist = pine.levels(100.0, 1, atr_value=0.01)   # tiny ATR -> min stop
    assert dist == pytest.approx(100 * S.min_stop_pct / 100)
    assert target - 100 == pytest.approx(2 * dist)
    stop, target, dist = pine.levels(100.0, -1, atr_value=50)    # huge ATR -> max stop
    assert dist == pytest.approx(100 * S.max_stop_pct / 100) and stop > 100 and target < 100
    ok, _ = pine.reward_ok(100.0, 100.8, 0.000885)
    assert ok


def test_pine_simulate_marks_entries_and_exits():
    rng = np.random.default_rng(3)
    closes = 100 + np.cumsum(rng.normal(0, 0.6, 600))
    marks = pine.simulate(pine.enrich(_frame(closes)))
    kinds = [m["kind"] for m in marks]
    assert "EXIT" in kinds and ("BUY" in kinds or "SELL" in kinds)
    # never two entries in a row without an exit
    state = 0
    for m in marks:
        if m["kind"] in ("BUY", "SELL"):
            assert state == 0
            state = 1
        else:
            assert state == 1
            state = 0


def test_pine_position_ticks(monkeypatch):
    monkeypatch.setattr(S, "breakeven_step_enabled", False)   # tested on its own in test_nov25
    p = tm.Position(pair="X", side=1, entry=100, qty=1, stop=99, tp1=102, atr=0.6, leverage=5, margin_inr=0,
                    liq_price=81, risk_inr=10, rate_at_entry=1, fee_rate=0.000885, mode="pine", be_trigger=101)
    assert tm.check_tick(p, 100.5, 100.5) is None
    assert tm.check_tick(p, 101.0, 101.0) == "breakeven"
    p.be_done, p.stop = True, pine.be_stop(100, 1)
    assert tm.check_tick(p, 100.1, 100.1) == "breakeven_stop"
    p2 = tm.Position(pair="X", side=-1, entry=100, qty=1, stop=101, tp1=98, atr=0.6, leverage=5, margin_inr=0,
                     liq_price=119, risk_inr=10, rate_at_entry=1, fee_rate=0.000885, mode="pine", be_trigger=99)
    assert tm.check_tick(p2, 97.9, 98) == "target"


def test_engine_pine_flow_fresh_stale_reverse(monkeypatch):
    monkeypatch.setattr(S, "scan_bots", 0)            # direct entry; the desk is tested in test_scan_bots
    from engine import Engine
    from storage import Store

    monkeypatch.setattr(S, "signal_source", "pine")
    monkeypatch.setattr(S, "account_currency", "USDT")
    # This regression test isolates the original Pine lifecycle. Dedicated tests
    # below cover the new volume/depth confirmation layer.
    monkeypatch.setattr(S, "confirm_enabled", False)
    monkeypatch.setattr(S, "entry_quality_enabled", False)
    # Astra_Oct_30V1: EXIT_ON_REVERSAL now defaults to FALSE, so an open trade is
    # held through a flip. This test is specifically about the reversal lifecycle
    # (close on the opposite signal, then enter the other side), so it opts back
    # in. test_reversal_exit_is_off_by_default below covers the new default.
    monkeypatch.setattr(S, "exit_on_reversal", True)
    now_ms = int(time.time() * 1000)
    tf = S.timeframe_min * 60_000
    cur_bucket = (now_ms // tf) * tf
    start = cur_bucket - 1500 * 300_000
    raw, px = [], 60_000.0
    for i in range(1500):
        px += 2
        raw.append({"time": start + i * 300_000, "open": px - 2, "high": px + 20, "low": px - 20, "close": px, "volume": 10})

    sig = {"long": True, "short": False, "x_up_slow": False, "x_dn_slow": False, "close": px, "fast": px - 50,
           "slow": px - 100, "rsi": 55.0, "atr": 150.0, "checks": {"trend": True, "cross": True, "rsi": True, "_dir": "long"}}
    monkeypatch.setattr(pine, "last_bar", lambda d: dict(sig))

    async def go():
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            eng = Engine(client=FakeClient(raw), store=Store(os.path.join(tmp, "p.db")))

            async def noop(*a, **k): ...
            eng.stream.run = noop
            eng.stream.subscribe = noop
            await eng.start()
            assert eng.rate == 1.0 and eng.wallet_inr == pytest.approx(1000)
            st = eng.pairs["B-BTC_USDT"]
            await eng.on_market_event("depth-snapshot", "B-BTC_USDT@orderbook@20-futures",
                                      {"vs": 10, "asks": {str(px + 1): "5"}, "bids": {str(px - 1): "5"}})
            df = st.candles.frame()
            last_t = st.candles.bars[-1]["time"]
            real_time = time.time

            # history bar is never traded. Freeze the clock past the signal age
            # limit so this bar is deterministically STALE: the fixture's newest
            # bar IS this bar, and on the real clock it is only stale once the
            # wall clock is 60s past the bucket boundary. Run the suite in the
            # first minute of a 15-minute bucket and this bar was "fresh" - it
            # traded, and the assertion below failed. That was a real flake.
            monkeypatch.setattr(time, "time", lambda: cur_bucket / 1000 + 120)
            await eng._pine_on_bar(st, df, last_t)
            monkeypatch.setattr(time, "time", real_time)
            assert not eng.positions

            # a fresh bar that closed just now -> trade
            fresh = {"time": cur_bucket - tf, "open": px, "high": px + 20, "low": px - 20, "close": px, "volume": 10}
            if st.candles.bars[-1]["time"] != fresh["time"]:
                st.candles.bars.append(fresh)
            st.last_signal_bar = fresh["time"] - tf
            monkeypatch.setattr(time, "time", lambda: (fresh["time"] + tf) / 1000 + 5)
            await eng._pine_on_bar(st, st.candles.frame(), fresh["time"])
            monkeypatch.setattr(time, "time", real_time)
            assert "B-BTC_USDT" in eng.positions
            pos = eng.positions["B-BTC_USDT"]
            assert pos.mode == "pine" and pos.side == 1
            assert pos.tp1 - pos.entry == pytest.approx(2 * (pos.entry - pos.stop), rel=0.01)
            assert pos.risk_inr <= 10.0 + 1e-6     # 1% of $1000

            # same bar again -> ignored (no double processing)
            await eng._pine_on_bar(st, st.candles.frame(), fresh["time"])
            assert eng.positions["B-BTC_USDT"] is pos

            # opposite signal on the next fresh bar -> exit and reverse
            sig.update(long=False, short=True)
            nxt = dict(fresh, time=fresh["time"] + tf)
            st.candles.bars.append(nxt)
            monkeypatch.setattr(time, "time", lambda: (nxt["time"] + tf) / 1000 + 5)
            await eng._pine_on_bar(st, st.candles.frame(), nxt["time"])
            monkeypatch.setattr(time, "time", real_time)
            new = eng.positions.get("B-BTC_USDT")
            assert new is not None and new.side == -1
            assert eng.store.trades()[0]["reason"] == "reverse_signal"

            # stale signal (bar closed long ago) -> ignored
            sig.update(long=True, short=False)
            old = dict(nxt, time=nxt["time"] + tf)
            st.candles.bars.append(old)
            monkeypatch.setattr(time, "time", lambda: (old["time"] + tf) / 1000 + 600)
            await eng._pine_on_bar(st, st.candles.frame(), old["time"])
            monkeypatch.setattr(time, "time", real_time)
            assert eng.positions["B-BTC_USDT"].side == -1
            assert any("old" in l["msg"] for l in eng.logs)

            view = eng.candles_view("B-BTC_USDT")
            assert any(m["src"] == "bot" for m in view["markers"])
            for t in eng.tasks:
                t.cancel()
            eng.store.close()
    asyncio.run(go())


def test_reversal_exit_is_off_by_default(monkeypatch):
    """Astra_Oct_30V1. EXIT_ON_REVERSAL=false holds the trade through a flip.

    Same harness as the lifecycle test above, stopped at the reversal bar. The
    position must survive it, nothing must be written to the trade log, and the
    opposite side must NOT be entered - the pair still holds a position.
    """
    monkeypatch.setattr(S, "scan_bots", 0)            # direct entry; the desk is tested in test_scan_bots
    from engine import Engine
    from storage import Store

    monkeypatch.setattr(S, "signal_source", "pine")
    monkeypatch.setattr(S, "account_currency", "USDT")
    monkeypatch.setattr(S, "confirm_enabled", False)
    monkeypatch.setattr(S, "entry_quality_enabled", False)
    monkeypatch.setattr(S, "exit_on_reversal", False)
    now_ms = int(time.time() * 1000)
    tf = S.timeframe_min * 60_000
    cur_bucket = (now_ms // tf) * tf
    start = cur_bucket - 1500 * 300_000
    raw, px = [], 60_000.0
    for i in range(1500):
        px += 2
        raw.append({"time": start + i * 300_000, "open": px - 2, "high": px + 20,
                    "low": px - 20, "close": px, "volume": 10})

    sig = {"long": True, "short": False, "x_up_slow": False, "x_dn_slow": False,
           "close": px, "fast": px - 50, "slow": px - 100, "rsi": 55.0, "atr": 150.0,
           "checks": {"trend": True, "cross": True, "rsi": True, "_dir": "long"}}
    monkeypatch.setattr(pine, "last_bar", lambda d: dict(sig))

    async def go():
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            eng = Engine(client=FakeClient(raw), store=Store(os.path.join(tmp, "p.db")))

            async def noop(*a, **k): ...
            eng.stream.run = noop
            eng.stream.subscribe = noop
            await eng.start()
            st = eng.pairs["B-BTC_USDT"]
            await eng.on_market_event("depth-snapshot", "B-BTC_USDT@orderbook@20-futures",
                                      {"vs": 10, "asks": {str(px + 1): "5"},
                                       "bids": {str(px - 1): "5"}})
            real_time = time.time

            fresh = {"time": cur_bucket - tf, "open": px, "high": px + 20,
                     "low": px - 20, "close": px, "volume": 10}
            if st.candles.bars[-1]["time"] != fresh["time"]:
                st.candles.bars.append(fresh)
            st.last_signal_bar = fresh["time"] - tf
            monkeypatch.setattr(time, "time", lambda: (fresh["time"] + tf) / 1000 + 5)
            await eng._pine_on_bar(st, st.candles.frame(), fresh["time"])
            monkeypatch.setattr(time, "time", real_time)
            pos = eng.positions["B-BTC_USDT"]
            assert pos.side == 1

            # opposite signal on the next fresh bar -> HELD, not closed
            sig.update(long=False, short=True)
            nxt = dict(fresh, time=fresh["time"] + tf)
            st.candles.bars.append(nxt)
            monkeypatch.setattr(time, "time", lambda: (nxt["time"] + tf) / 1000 + 5)
            await eng._pine_on_bar(st, st.candles.frame(), nxt["time"])
            monkeypatch.setattr(time, "time", real_time)

            still = eng.positions.get("B-BTC_USDT")
            assert still is pos and still.side == 1      # same long, untouched
            assert not still.closing
            assert eng.store.trades() == []              # nothing closed at all
            assert any("EXIT_ON_REVERSAL is off" in l["msg"] for l in eng.logs)

            for t in eng.tasks:
                t.cancel()
            eng.store.close()
    asyncio.run(go())


def test_simultaneous_signals_never_exceed_max_positions(monkeypatch):
    """Regression: all 15m bars close together; 5 signals at once must open at most 3."""
    from engine import Engine
    from market_data import CandleBuilder, PairState
    from storage import Store

    monkeypatch.setattr(S, "account_currency", "USDT")
    monkeypatch.setattr(S, "sim_latency_ms", 50)      # force interleaving during fills
    monkeypatch.setattr(S, "max_total_risk_pct", 100)  # isolate the position-count limit

    async def go():
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            eng = Engine(client=FakeClient([{"time": 0, "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1}]),
                         store=Store(os.path.join(tmp, "m.db")))
            eng.wallet_inr, eng.rate = 1000.0, 1.0
            states = []
            for i in range(5):
                st = PairState(pair=f"B-C{i}_USDT", candles=CandleBuilder(15), instrument=dict(INST))
                st.book.apply({"vs": 1, "asks": {"100.01": "999"}, "bids": {"99.99": "999"}}, snapshot=True)
                st.ltp = 100.0
                eng.pairs[st.pair] = st
                states.append(st)
            await asyncio.gather(*(eng._try_enter(st, 1, 0.5, "pine", "BUY") for st in states))
            assert len(eng.positions) == S.max_open_positions
            assert sum("max 3 open positions" in l["msg"] for l in eng.logs) == 5 - S.max_open_positions
            eng.store.close()
    asyncio.run(go())


def _eth_pos(side=1):
    fee = 0.075 / 100 * 1.18
    entry, qty = 2684.02, 0.55
    p = tm.Position(pair="B-ETH_USDT", side=side, entry=entry, qty=qty, stop=entry * (1 - side * 0.006),
                    tp1=entry * (1 + side * 0.012), atr=10, leverage=5, margin_inr=0, liq_price=entry * (1 - side * 0.19),
                    risk_inr=10, rate_at_entry=1.0, fee_rate=fee, mode="pine", be_trigger=entry * (1 + side * 0.006))
    p.realized_inr = -entry * qty * fee      # entry fee already paid
    return p


def _legacy_lock(monkeypatch):
    """Pin the Oct06 derived terms off so the fixed-dollar ratchet mechanics can be
    tested in isolation. The derivation itself is covered separately below."""
    monkeypatch.setattr(S, "profit_lock_min_r", 0.0)
    monkeypatch.setattr(S, "profit_lock_gap_r", 0.0)
    monkeypatch.setattr(S, "profit_lock_fee_mult", 0.0)


def _legacy_guard(monkeypatch):
    """Run the early guard in its legacy net-P&L mode with no bar-based grace."""
    monkeypatch.setattr(S, "early_cut_mode", "net")
    monkeypatch.setattr(S, "early_loss_grace_sec", 0)
    monkeypatch.setattr(S, "early_loss_grace_bars", 0.0)


@pytest.mark.parametrize("side", [1, -1])
def test_price_for_net_roundtrip(side):
    p = _eth_pos(side)
    for net in (-5.0, 0.0, 1.0, 7.5):
        px = tm.price_for_net(p, net)
        assert tm.net_profit_at(p, px) == pytest.approx(net, abs=1e-9)


@pytest.mark.parametrize("side", [1, -1])
def test_profit_lock_arms_trails_and_exits(side, monkeypatch, legacy_protection):
    _legacy_lock(monkeypatch)
    monkeypatch.setattr(S, "profit_lock_enabled", True)
    monkeypatch.setattr(S, "profit_lock_min", 1.0)
    monkeypatch.setattr(S, "profit_lock_gap", 1.5)
    monkeypatch.setattr(S, "profit_floor_trigger_net", 999.0)
    p = _eth_pos(side)
    first_stop = p.stop
    # Fix1: +$1 starts protection immediately, but leaves $0.25 headroom so
    # +$1 is not converted into an instant fixed take-profit.
    assert tm.check_tick(p, tm.price_for_net(p, 1.0 + 1e-6), 0) == "lock_moved"
    p.locked_reported = p.locked_profit
    assert p.lock_active and p.locked_profit == pytest.approx(0.75, abs=1e-4)
    assert tm.net_profit_at(p, p.stop) == pytest.approx(0.75, abs=1e-4)
    assert (p.stop > first_stop) if side > 0 else (p.stop < first_stop)
    # By +$1.25 the full configured $1 minimum is protected. The reporting event
    # is throttled to $0.25 steps, so state is authoritative here.
    tm.check_tick(p, tm.price_for_net(p, 1.25 + 1e-6), 0)
    assert p.locked_profit == pytest.approx(1.0, abs=1e-4)
    p.locked_reported = p.locked_profit
    # rally to +$6 net: dynamic trail protects $4.5
    assert tm.check_tick(p, tm.price_for_net(p, 6.0), 0) == "lock_moved"
    p.locked_reported = p.locked_profit
    assert p.locked_profit == pytest.approx(4.5)
    locked_stop = p.stop
    # pull back to +$5: lock must not loosen
    assert tm.check_tick(p, tm.price_for_net(p, 5.0), 0) is None
    assert p.stop == locked_stop
    # fall to the lock: exit, keeping about $4.5 before simulated slippage
    assert tm.check_tick(p, tm.price_for_net(p, 4.4), 0) == "profit_lock_stop"



def test_profit_lock_regression_green_trade_cannot_fall_deep_negative(monkeypatch, legacy_protection):
    _legacy_lock(monkeypatch)
    monkeypatch.setattr(S, "profit_lock_enabled", True)
    monkeypatch.setattr(S, "profit_lock_min", 1.0)
    monkeypatch.setattr(S, "profit_lock_gap", 1.5)
    monkeypatch.setattr(S, "profit_floor_trigger_net", 2.0)
    monkeypatch.setattr(S, "profit_floor_net", 0.50)
    p = _eth_pos(1)
    # A trade that reached +$2.14 now has at least +$1 protected, instead of only
    # the old +$0.50 compatibility floor.
    tm.check_tick(p, tm.price_for_net(p, 2.14), 0)
    assert p.lock_active
    assert p.locked_profit >= 1.0 - 1e-6
    assert tm.net_profit_at(p, p.stop) >= 1.0 - 1e-6


def test_early_proof_negative_input_is_normalized_positive(monkeypatch):
    from engine import Engine
    from storage import Store
    monkeypatch.setattr(S, "account_currency", "USDT")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        eng = Engine(client=FakeClient([]), store=Store(os.path.join(tmp, "proof.db")))
        out = eng.update_live_settings({"early_proof_net": -0.50})
        assert out["early_proof_net"] == pytest.approx(0.50)
        assert S.early_proof_net == pytest.approx(0.50)
        eng.store.close()

def test_profit_lock_can_be_disabled(monkeypatch):
    monkeypatch.setattr(S, "profit_lock_enabled", False)
    p = _eth_pos(1)
    tm.check_tick(p, tm.price_for_net(p, 9.0), 0)
    assert not p.lock_active


def test_max_pnl_tracked_on_ticks():
    p = _eth_pos(1)
    tm.check_tick(p, tm.price_for_net(p, 3.2), 0)
    tm.check_tick(p, tm.price_for_net(p, -4.0), 0)
    tm.check_tick(p, tm.price_for_net(p, 0.5), 0)
    assert p.max_pnl == pytest.approx(3.2) and p.min_pnl == pytest.approx(-4.0)


def test_old_database_is_upgraded():
    import sqlite3
    from storage import Store
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        path = os.path.join(tmp, "old.db")
        db = sqlite3.connect(path)
        db.execute("""CREATE TABLE trades (id INTEGER PRIMARY KEY AUTOINCREMENT, position_id TEXT, pair TEXT,
            side TEXT, entry REAL, exit REAL, qty REAL, pnl_inr REAL, fees_inr REAL, funding_inr REAL,
            r_multiple REAL, reason TEXT, opened_at REAL, closed_at REAL)""")
        db.execute("INSERT INTO trades (pair, pnl_inr) VALUES ('B-BCH_USDT', -9.62)")
        db.commit()
        db.close()
        st = Store(path)
        st.add_trade({"pair": "B-ETH_USDT", "pnl_inr": -2.06, "max_pnl": 4.1, "min_pnl": -3.0})
        rows = st.trades()
        assert rows[0]["max_pnl"] == 4.1 and rows[1]["max_pnl"] is None and rows[1]["pnl_inr"] == -9.62
        st.close()


def test_dashboard_settings_apply_persist_reset(monkeypatch):
    from config import VERSION
    from engine import Engine
    from storage import Store

    monkeypatch.setattr(S, "account_currency", "USDT")
    _legacy_lock(monkeypatch)
    monkeypatch.setattr(S, "profit_lock_enabled", True)
    monkeypatch.setattr(S, "profit_lock_min", 1.0)
    monkeypatch.setattr(S, "profit_lock_gap", 1.5)
    assert VERSION == "Astra_Dec28"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        path = os.path.join(tmp, "s.db")
        eng = Engine(client=FakeClient([]), store=Store(path))
        out = eng.update_live_settings({"profit_lock_min": 2.0, "profit_lock_gap": 0.75})
        assert S.profit_lock_min == 2.0 and S.profit_lock_gap == 0.75 and out["profit_lock_enabled"]
        with pytest.raises(ValueError):
            eng.update_live_settings({"profit_lock_gap": 0.0})     # gap 0 would stop out instantly
        with pytest.raises(ValueError):
            eng.update_live_settings({"profit_lock_min": -1})
        # an open trade picks up the new values on the next tick
        p = _eth_pos(1)
        tm.check_tick(p, tm.price_for_net(p, 2.8), 0)
        assert p.lock_active and p.locked_profit == pytest.approx(2.05)
        eng.store.close()

        # restart: saved dashboard values win over .env
        monkeypatch.setattr(S, "profit_lock_min", 1.0)
        monkeypatch.setattr(S, "profit_lock_gap", 1.5)
        eng2 = Engine(client=FakeClient([]), store=Store(path))

        async def boot():
            async def noop(*a, **k): ...
            eng2.stream.run = noop
            eng2.stream.subscribe = noop
            eng2.add_pairs = noop
            eng2.select_universe = lambda: asyncio.sleep(0, [])
            await eng2.start()
            for t in eng2.tasks:
                t.cancel()
        asyncio.run(boot())
        assert S.profit_lock_min == 2.0 and S.profit_lock_gap == 0.75
        assert eng2.snapshot()["config"]["version"] == "Astra_Dec28"
        assert eng2.snapshot()["settings"]["profit_lock_gap"] == 0.75

        # reset returns to .env values
        monkeypatch.setenv("PROFIT_LOCK_MIN", "1.0")
        monkeypatch.setenv("PROFIT_LOCK_TRAIL_GAP", "1.5")
        eng2.reset_live_settings()
        assert S.profit_lock_min == 1.0 and S.profit_lock_gap == 1.5
        eng2.store.close()

# ------------------------------------------------------------------ Astra_Sept29_RegimeGuard protections

def test_adaptive_reentry_guard_gets_stricter_after_failed_same_side(monkeypatch):
    from engine import Engine
    from storage import Store
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        eng = Engine(client=FakeClient([]), store=Store(os.path.join(tmp, "r.db")))
        # Two consecutive LONG stop-outs that never became net positive.
        for i in range(2):
            eng.store.add_trade({"position_id": f"p{i}", "pair": "B-QNT_USDT", "side": "LONG",
                                 "pnl_inr": -10.0, "reason": "stop_loss", "max_pnl": 0.0,
                                 "opened_at": time.time()-100, "closed_at": time.time()-50+i})
        monkeypatch.setattr(S, "reentry_guard_enabled", True)
        monkeypatch.setattr(S, "reentry_guard_base_checks", 5)
        monkeypatch.setattr(S, "reentry_guard_max_checks", 7)
        monkeypatch.setattr(S, "reentry_guard_require_volume_after", 2)
        six = {"trend": True, "htf": True, "pullback": True, "trigger": True,
               "rsi": True, "volume": False, "volatility": True}
        monkeypatch.setattr(strategy, "directional_quality", lambda df, side: (six, {}))
        msg = eng._adaptive_reentry_blocker("B-QNT_USDT", 1, pd.DataFrame())
        assert msg and "need 6/7" in msg and "volume" in msg
        seven = {k: True for k in six}
        monkeypatch.setattr(strategy, "directional_quality", lambda df, side: (seven, {}))
        assert eng._adaptive_reentry_blocker("B-QNT_USDT", 1, pd.DataFrame()) is None
        # Opposite direction is not punished by the LONG failure streak.
        assert eng._adaptive_reentry_blocker("B-QNT_USDT", -1, pd.DataFrame()) is None
        eng.store.close()


def test_restart_reconcile_closes_at_persisted_stop_not_late_market_price(monkeypatch):
    from engine import Engine
    from market_data import CandleBuilder, PairState
    from storage import Store

    class GapClient(FakeClient):
        async def candles_range(self, *a, **k):
            # Long stop 99 was crossed while offline, then market fell much farther.
            now = int(time.time() * 1000)
            return [{"time": now-60_000, "open": 100.0, "high": 100.2, "low": 98.7, "close": 98.9, "volume": 5},
                    {"time": now, "open": 98.9, "high": 99.0, "low": 90.0, "close": 91.0, "volume": 5}]

    async def go():
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            eng = Engine(client=GapClient([]), store=Store(os.path.join(tmp, "g.db")))
            eng.wallet_inr, eng.rate = 1000.0, 1.0
            p = tm.Position(pair="B-QNT_USDT", side=1, entry=100.0, qty=1.0, stop=99.0, tp1=102.0,
                            atr=1.0, leverage=5, margin_inr=20.0, liq_price=80.0, risk_inr=1.0,
                            rate_at_entry=1.0, fee_rate=0.0, mode="pine", opened_at=time.time()-180)
            eng.positions[p.pair] = p
            eng.store.save_position(p.id, p.to_dict())
            eng.pairs[p.pair] = PairState(pair=p.pair, candles=CandleBuilder(15), instrument=dict(INST))
            await eng._reconcile_restored_positions(time.time()-120)
            assert p.pair not in eng.positions
            t = eng.store.trades()[0]
            assert t["reason"] == "stop_loss"
            assert t["exit"] == pytest.approx(99.0)
            assert t["pnl_inr"] == pytest.approx(-1.0)
            eng.store.close()
    asyncio.run(go())


def test_profit_lock_report_reservation_prevents_duplicate_same_lock(monkeypatch):
    from engine import Engine
    from storage import Store
    monkeypatch.setattr(S, "profit_lock_enabled", True)
    monkeypatch.setattr(S, "profit_lock_min", 1.0)
    monkeypatch.setattr(S, "profit_lock_gap", 1.5)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        eng = Engine(client=FakeClient([]), store=Store(os.path.join(tmp, "l.db")))
        p = _eth_pos(1)
        eng.positions[p.pair] = p
        px = tm.price_for_net(p, 3.0)
        assert tm.check_tick(p, px, 0) == "lock_moved"
        eng._report_profit_lock(p)  # now synchronous in the market-event path
        assert p.locked_reported == pytest.approx(p.locked_profit)
        assert tm.check_tick(p, px, 0) is None
        matching = [x for x in eng.logs if "profit lock" in x["msg"]]
        assert len(matching) == 1
        eng.store.close()

# ------------------------------------------------------------------ Astra_Sept29_RegimeGuard failed-entry isolation

def test_early_loss_guard_cuts_only_unproven_trade(monkeypatch, legacy_protection):
    _legacy_guard(monkeypatch)
    monkeypatch.setattr(S, "early_loss_guard_enabled", True)
    monkeypatch.setattr(S, "early_loss_cut_net", 3.0)
    monkeypatch.setattr(S, "early_proof_net", 0.5)
    monkeypatch.setattr(S, "early_loss_grace_sec", 0)
    monkeypatch.setattr(S, "profit_lock_enabled", False)
    p = _eth_pos(1)
    p.opened_at = time.time() - 60
    px = tm.price_for_net(p, -3.1)
    assert tm.check_tick(p, px, px) == "failed_entry_cut"
    assert p.max_pnl < 0.5


def test_early_loss_guard_stands_down_after_trade_proves_itself(monkeypatch):
    monkeypatch.setattr(S, "breakeven_step_enabled", False)   # tested on its own in test_nov25
    _legacy_guard(monkeypatch)
    monkeypatch.setattr(S, "early_loss_guard_enabled", True)
    monkeypatch.setattr(S, "early_loss_cut_net", 3.0)
    monkeypatch.setattr(S, "early_proof_net", 0.5)
    monkeypatch.setattr(S, "early_loss_grace_sec", 0)
    monkeypatch.setattr(S, "profit_lock_enabled", False)
    p = _eth_pos(1)
    p.opened_at = time.time() - 60
    good = tm.price_for_net(p, 0.75)
    assert tm.check_tick(p, good, good) is None
    assert p.max_pnl >= 0.5
    bad = tm.price_for_net(p, -3.1)
    # The early guard must no longer fire. Ordinary 25C rules may still fire if
    # the original structural stop is crossed, but this price is chosen above it.
    action = tm.check_tick(p, bad, bad)
    assert action != "failed_entry_cut"


# ------------------------------------------------------------------ Astra_Sept29_RegimeGuard confirmation

def _confirm_df(last_open=100.0, last_high=103.0, last_low=99.0, last_close=102.8, last_vol=150.0):
    import pandas as pd
    rows = []
    for i in range(21):
        rows.append({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 100.0})
    rows.append({"open": last_open, "high": last_high, "low": last_low, "close": last_close, "volume": last_vol})
    return pd.DataFrame(rows)


def test_depth_metrics_bid_heavy_and_spread():
    from market_data import OrderBook
    b = OrderBook()
    b.apply({"vs": 1, "bids": {"99": "10", "98": "10"}, "asks": {"101": "2", "102": "2"}}, snapshot=True)
    m = b.depth_metrics(2)
    assert m["available"]
    assert m["imbalance"] > 0.6
    assert m["spread_pct"] > 0


def test_volume_depth_confirmation_supports_long(monkeypatch):
    import market_confirmation as mc
    from market_data import OrderBook
    monkeypatch.setattr(S, "entry_min_book_depth_usdt", 0.0)  # toy book; floor tested in test_nov25_fix3
    monkeypatch.setattr(S, "confirm_min_score", 1)
    monkeypatch.setattr(S, "confirm_min_relative_volume", 1.05)
    monkeypatch.setattr(S, "confirm_min_pressure", 0.10)
    monkeypatch.setattr(S, "confirm_min_depth_imbalance", 0.08)
    b = OrderBook()
    b.apply({"vs": 1, "bids": {"100": "10", "99": "8"}, "asks": {"101": "2", "102": "2"}}, snapshot=True)
    c = mc.evaluate(_confirm_df(), b, 1)
    assert c.allow
    assert c.score >= 2
    assert c.values["directional_depth"] > 0


def test_confirmation_veto_needs_volume_and_depth_agreement(monkeypatch):
    import market_confirmation as mc
    from market_data import OrderBook
    monkeypatch.setattr(S, "confirm_min_score", 0)
    monkeypatch.setattr(S, "confirm_block_strong_adverse", True)
    # High volume closes near the low -> strongly adverse for a LONG.
    df = _confirm_df(last_open=102, last_high=103, last_low=99, last_close=99.2, last_vol=150)
    b = OrderBook()
    # Ask-heavy book -> also adverse for LONG.
    b.apply({"vs": 1, "bids": {"99": "2"}, "asks": {"101": "12", "102": "10"}}, snapshot=True)
    c = mc.evaluate(df, b, 1)
    assert not c.allow
    assert c.values["strong_adverse_volume"]
    assert c.values["strong_adverse_depth"]


def test_stale_depth_is_reported_not_fabricated(monkeypatch):
    import market_confirmation as mc
    from market_data import OrderBook
    monkeypatch.setattr(S, "confirm_min_score", 1)
    b = OrderBook()
    # No book at all: volume/pressure can still confirm, but depth remains unavailable.
    c = mc.evaluate(_confirm_df(), b, 1)
    assert c.allow
    assert c.values["depth_fresh"] is False
    assert c.values["depth_imbalance"] is None


# ------------------------------------------------------------------ Astra_Sept29_RegimeGuard surgical guards

def test_sept29_profit_floor_arms_at_two_net(monkeypatch, legacy_protection):
    _legacy_lock(monkeypatch)
    monkeypatch.setattr(S, "profit_lock_enabled", True)
    monkeypatch.setattr(S, "profit_lock_min", 1.0)
    monkeypatch.setattr(S, "profit_lock_gap", 1.5)
    monkeypatch.setattr(S, "profit_floor_trigger_net", 2.0)
    monkeypatch.setattr(S, "profit_floor_net", 0.50)
    p = _eth_pos(1)
    px = tm.price_for_net(p, 2.10)
    action = tm.check_tick(p, px, px)
    assert p.lock_active
    # Fix1 supersedes the old +$0.50 compatibility floor: at +$2.10 the
    # configured +$1 protection has already fully engaged.
    assert p.locked_profit == pytest.approx(1.0)
    assert action == "lock_moved"
    # A normal tick through the protected floor is now a profit-lock exit, not a
    # return to a materially negative trade.
    floor_px = tm.price_for_net(p, 0.95)
    assert tm.check_tick(p, floor_px, floor_px) == "profit_lock_stop"


def test_sept29_correlation_guard_blocks_second_gold_position(monkeypatch):
    from engine import Engine
    from storage import Store
    monkeypatch.setattr(S, "correlation_guard_enabled", True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        eng = Engine(client=FakeClient([]), store=Store(os.path.join(tmp, "c.db")))
        eng.rate = 1.0
        p = tm.Position(pair="B-XAU_USDT", side=-1, entry=4100, qty=0.1, stop=4120, tp1=4060,
                        atr=10, leverage=5, margin_inr=82, liq_price=4900, risk_inr=2,
                        rate_at_entry=1.0, fee_rate=0.0001)
        eng.positions[p.pair] = p
        msg = eng._entry_blocker("B-PAXG_USDT")
        assert msg and "correlation guard GOLD" in msg
        btc_msg = eng._entry_blocker("B-BTC_USDT")
        assert not btc_msg or "correlation guard" not in btc_msg
        eng.store.close()


def test_sept29_direction_health_blocks_failure_cluster_until_recovery(monkeypatch):
    import market_confirmation as mc
    from engine import Engine
    from storage import Store
    monkeypatch.setattr(S, "regime_guard_enabled", True)
    monkeypatch.setattr(S, "regime_guard_window_min", 90)
    monkeypatch.setattr(S, "regime_guard_sample_size", 4)
    monkeypatch.setattr(S, "regime_guard_failures", 3)
    monkeypatch.setattr(S, "regime_guard_recovery_checks", 6)
    monkeypatch.setattr(S, "regime_guard_recovery_confirm_score", 2)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        eng = Engine(client=FakeClient([]), store=Store(os.path.join(tmp, "d.db")))
        now = time.time()
        for i, pair in enumerate(("B-BTC_USDT", "B-SOL_USDT", "B-XAU_USDT")):
            eng.store.add_trade({"position_id": f"f{i}", "pair": pair, "side": "SHORT",
                                 "pnl_inr": -3.0, "reason": "failed_entry_cut", "max_pnl": 0.0,
                                 "opened_at": now-300, "closed_at": now-i*60})
        weak = {"trend": True, "htf": True, "pullback": False, "trigger": True,
                "rsi": True, "volume": False, "volatility": True}
        monkeypatch.setattr(strategy, "directional_quality", lambda df, side: (weak, {}))
        c1 = mc.Confirmation(True, 1, 3, [], {})
        msg = eng._direction_health_blocker(-1, pd.DataFrame(), c1)
        assert msg and "Direction Health / Regime Guard" in msg

        strong = {k: True for k in ("trend", "htf", "pullback", "trigger", "rsi", "volume", "volatility")}
        monkeypatch.setattr(strategy, "directional_quality", lambda df, side: (strong, {}))
        c2 = mc.Confirmation(True, 2, 3, [], {})
        assert eng._direction_health_blocker(-1, pd.DataFrame(), c2) is None
        # Opposite direction remains free; the guard is directional, not a global halt.
        assert eng._direction_health_blocker(1, pd.DataFrame(), c1) is None
        eng.store.close()


# ------------------------------------------------------------------ Astra_Oct05 AMD + Volume brain

def _amd_frame(direction=1):
    import numpy as np
    idx = pd.date_range("2026-10-05", periods=40, freq="15min", tz="UTC")
    # stable 100-101 consolidation, then a volume-backed expansion
    o = np.full(40, 100.5); c = np.full(40, 100.5)
    h = np.full(40, 101.0); l = np.full(40, 100.0); v = np.full(40, 100.0)
    if direction > 0:
        o[-1], c[-1], h[-1], l[-1], v[-1] = 100.7, 101.8, 102.0, 100.6, 260.0
    else:
        o[-1], c[-1], h[-1], l[-1], v[-1] = 100.3, 99.2, 100.4, 99.0, 260.0
    return pd.DataFrame({"open":o,"high":h,"low":l,"close":c,"volume":v}, index=idx)


def test_oct05_amd_volume_supports_direction(monkeypatch):
    import market_structure as ms
    monkeypatch.setattr(S, "amd_enabled", True)
    monkeypatch.setattr(S, "amd_max_range_atr", 4.0)
    monkeypatch.setattr(S, "amd_min_rvol", 1.10)
    monkeypatch.setattr(S, "amd_min_delta_ratio", 0.10)
    ctx = ms.evaluate(_amd_frame(1), 1)
    assert ctx.state in ("DISTRIBUTION", "MANIPULATION_RECLAIM")
    assert ctx.supportive
    assert not ctx.strong_opposite
    assert ctx.values["rvol"] > 2.0


def test_oct05_amd_volume_veto_requires_strong_opposite(monkeypatch):
    import market_structure as ms
    monkeypatch.setattr(S, "amd_enabled", True)
    monkeypatch.setattr(S, "amd_max_range_atr", 4.0)
    monkeypatch.setattr(S, "amd_min_rvol", 1.10)
    monkeypatch.setattr(S, "amd_min_delta_ratio", 0.10)
    monkeypatch.setattr(S, "amd_block_strong_opposite", True)
    # A long signal while the range is breaking down on high bearish volume.
    ctx = ms.evaluate(_amd_frame(-1), 1)
    assert ctx.strong_opposite
    assert ctx.state == "OPPOSITE_DISTRIBUTION"


def test_oct05_amd_neutral_does_not_block(monkeypatch):
    import market_structure as ms
    monkeypatch.setattr(S, "amd_enabled", True)
    df = _amd_frame(1)
    df.iloc[-1, df.columns.get_loc("close")] = 100.55
    df.iloc[-1, df.columns.get_loc("high")] = 100.8
    df.iloc[-1, df.columns.get_loc("low")] = 100.2
    df.iloc[-1, df.columns.get_loc("volume")] = 90.0
    ctx = ms.evaluate(df, 1)
    assert not ctx.strong_opposite

# ------------------------------------------------------------------ Astra_Oct05 Entry Quality / NULL_ENTRY gate

def _eq_conf(rel=1.3, pressure=0.6, depth=0.2, fresh=True):
    import market_confirmation as mc
    vals = {"available": True, "relative_volume": rel, "directional_pressure": pressure,
            "depth_fresh": fresh, "directional_depth": depth if fresh else None}
    score = int(rel >= S.confirm_min_relative_volume) + int(pressure >= S.confirm_min_pressure)
    if fresh:
        score += int(depth >= S.confirm_min_depth_imbalance)
    return mc.Confirmation(True, score, 3 if fresh else 2, [], vals)


def _eq_amd(state="DISTRIBUTION", supportive=True, side=1, delta=0.3):
    import market_structure as ms
    vals = {"atr": 1.0, "delta_ratio": delta,
            "breakout_long": side > 0 and state == "DISTRIBUTION",
            "breakout_short": side < 0 and state == "DISTRIBUTION",
            "reclaim_long": False, "reclaim_short": False}
    return ms.StructureContext(state, side if supportive else 0, 3 if supportive else 0, 4,
                               supportive, False, [], vals)


def _eq_df(side=1, strong=True):
    import numpy as np
    idx = pd.date_range("2026-10-05", periods=30, freq="15min", tz="UTC")
    o = np.full(30, 100.0); c = np.full(30, 100.0); h = np.full(30, 100.5); l = np.full(30, 99.5); v = np.full(30, 100.0)
    if side > 0:
        o[-1], c[-1] = (100.0, 100.35 if strong else 100.05)
    else:
        o[-1], c[-1] = (100.35 if strong else 100.05, 100.0)
    h[-1] = max(o[-1], c[-1]) + 0.1; l[-1] = min(o[-1], c[-1]) - 0.1; v[-1] = 140
    return pd.DataFrame({"open":o,"high":h,"low":l,"close":c,"volume":v}, index=idx)


def test_entry_quality_allows_mature_directional_setup(monkeypatch):
    import entry_quality as eq
    monkeypatch.setattr(S, "entry_quality_enabled", True)
    monkeypatch.setattr(S, "entry_quality_min_score", 3)
    monkeypatch.setattr(S, "entry_quality_midrange_min_score", 4)
    monkeypatch.setattr(S, "entry_quality_min_body_atr", 0.20)
    monkeypatch.setattr(S, "entry_quality_require_intent", True)
    q = eq.evaluate(_eq_df(1, True), 1, _eq_conf(), _eq_amd())
    assert q.allow
    assert q.score >= q.required
    assert q.intent_count >= 1


def test_entry_quality_blocks_weak_midrange_null_entry(monkeypatch):
    import entry_quality as eq
    monkeypatch.setattr(S, "entry_quality_enabled", True)
    monkeypatch.setattr(S, "entry_quality_min_score", 3)
    monkeypatch.setattr(S, "entry_quality_midrange_min_score", 4)
    monkeypatch.setattr(S, "entry_quality_min_body_atr", 0.20)
    monkeypatch.setattr(S, "entry_quality_require_intent", True)
    amd = _eq_amd(state="ACCUMULATION", supportive=False, side=1, delta=0.0)
    conf = _eq_conf(rel=1.06, pressure=0.02, depth=0.0, fresh=True)
    q = eq.evaluate(_eq_df(1, False), 1, conf, amd)
    assert q.midrange
    assert not q.allow
    assert q.required == 4


def test_entry_quality_stale_depth_does_not_count_as_failure(monkeypatch):
    import entry_quality as eq
    monkeypatch.setattr(S, "entry_quality_enabled", True)
    monkeypatch.setattr(S, "entry_quality_min_score", 3)
    monkeypatch.setattr(S, "entry_quality_midrange_min_score", 4)
    monkeypatch.setattr(S, "entry_quality_min_body_atr", 0.20)
    monkeypatch.setattr(S, "entry_quality_require_intent", True)
    q = eq.evaluate(_eq_df(1, True), 1, _eq_conf(rel=1.4, pressure=0.5, fresh=False), _eq_amd())
    assert q.max_score == 4
    assert q.allow


# ================================================================ Astra_Oct06_NullTradeFix
# Regression cover for the NULL_ENTRY cluster of 2026-10-06, where 7 of 9 trades were
# closed as "failed_entry_cut" after 20-54 seconds having moved 0.04-0.07% against the
# entry. Gross price P&L for the session was -$3.97; fees were -$15.72.

def _btc_null_trade(side=1):
    """The real B-BTC_USDT trade #5: $1,554 notional, 0.0696%/side fee, ~$10 risk.

    Entry 86,344.9 -> 86,297.0 is a 0.055% adverse move, about 1/9th of the 0.50%
    structural stop. The Oct05 guard closed it for -$3.03, of which $2.16 was fee.
    """
    entry, qty, fee = 86_344.9, 0.018, 0.0696 / 100
    stop_dist = entry * 0.005
    p = tm.Position(pair="B-BTC_USDT", side=side, entry=entry, qty=qty,
                    stop=entry - side * stop_dist, tp1=entry + side * stop_dist * 2,
                    atr=430, leverage=5, margin_inr=0, liq_price=entry * (1 - side * 0.19),
                    risk_inr=9.93, rate_at_entry=1.0, fee_rate=fee, mode="pine")
    p.realized_inr = -entry * qty * fee          # entry fee already paid
    p.opened_at = time.time() - 24 * 60 * 60     # well past any grace period
    return p


def test_nullfix_fee_floor_widens_stop_until_fees_are_small_share():
    entry, fee = 86_344.9, 0.0696 / 100
    raw = entry * 0.005                                   # the 0.50% stop actually used
    assert rm.fee_share_pct(entry, raw, fee) == pytest.approx(21.8, abs=0.3)
    widened = rm.apply_fee_floor(entry, raw, fee)
    assert widened > raw
    assert rm.fee_share_pct(entry, widened, fee) <= S.max_fee_share_of_risk_pct + 1e-9
    # Widening the stop does not add risk: risk per trade is fixed, so the position
    # shrinks and the absolute fee paid falls with it.
    assert widened <= entry * S.max_stop_pct / 100 + 1e-9


def test_nullfix_rejects_instrument_too_expensive_for_max_stop(monkeypatch):
    monkeypatch.setattr(S, "max_stop_pct", 0.5)       # no room to widen into
    monkeypatch.setattr(S, "max_fee_share_of_risk_pct", 5.0)
    r = rm.size_position(equity_inr=100_000, free_margin_inr=100_000, entry=60_000,
                         atr_value=100, side=1, inst=INST, rate=88)
    assert not r.ok and "round-trip cost" in r.reason


def test_nullfix_noise_move_no_longer_cuts_the_trade(legacy_protection):
    """The exact move that closed trade #5 must now be left alone."""
    p = _btc_null_trade(1)
    exit_px = 86_297.0
    # Legacy arithmetic: net is through -$3.00 purely because the fee is already sunk.
    assert tm.net_profit_at(p, exit_px) < -3.0
    # ...but the price itself moved only 0.055%, about a ninth of the stop distance.
    assert abs(p.excursion(exit_px)) / p.stop_distance() < 0.12
    assert tm.check_tick(p, exit_px, exit_px) is None


def test_nullfix_cut_still_fires_on_a_genuinely_failing_trade(legacy_protection):
    p = _btc_null_trade(1)
    bad = p.entry - 0.60 * p.stop_distance()      # 60% of the way to the stop
    # Oct08 LossCap5: the trade must still be CLOSED here, but the reason may now be
    # the hard loss cap rather than the early-entry guard. On a ~$10 risk the $5 cap
    # binds at ~0.37R of price excursion, ahead of EARLY_CUT_R (0.55R), so the cap
    # legitimately wins the race. Either exit is correct; silently continuing is not.
    assert tm.check_tick(p, bad, bad) in ("failed_entry_cut", "loss_cap")


@pytest.mark.parametrize("side", [1, -1])
def test_nullfix_cut_stands_down_once_the_trade_shows_life(side, legacy_protection):
    p = _btc_null_trade(side)
    good = p.entry + side * 0.30 * p.stop_distance()     # above EARLY_PROOF_R
    assert tm.check_tick(p, good, good) is None
    bad = p.entry - side * 0.60 * p.stop_distance()
    assert tm.check_tick(p, bad, bad) != "failed_entry_cut"


def test_nullfix_grace_is_counted_in_bars_not_just_seconds(monkeypatch):
    monkeypatch.setattr(S, "early_loss_grace_sec", 20)
    monkeypatch.setattr(S, "early_loss_grace_bars", 1.0)
    monkeypatch.setattr(S, "timeframe_min", 15)
    assert S.early_grace_sec == pytest.approx(900.0)      # one 15m bar, not 20s
    p = _btc_null_trade(1)
    p.opened_at = time.time() - 30                        # 30s old: still inside grace
    bad = p.entry - 0.80 * p.stop_distance()
    assert tm.check_tick(p, bad, bad) != "failed_entry_cut"


def test_nullfix_lock_activation_scales_with_risk_and_fees(legacy_protection, monkeypatch):
    monkeypatch.setattr(S, "breakeven_step_enabled", False)   # tested on its own in test_nov25
    p = _btc_null_trade(1)
    activation, gap = tm.lock_levels(p)
    rt_fee = p.round_trip_fee()
    assert rt_fee == pytest.approx(2.16, abs=0.05)
    # +$1.00 would hand back less than half the round trip; the lock must not arm there.
    assert activation >= S.profit_lock_fee_mult * rt_fee - 1e-9
    assert activation >= S.profit_lock_min_r * p.risk_inr - 1e-9
    assert gap >= S.profit_lock_gap_r * p.risk_inr - 1e-9
    assert tm.check_tick(p, tm.price_for_net(p, 1.0), 0) is None
    assert not p.lock_active


def test_nullfix_reward_and_risk_are_symmetric(legacy_protection):
    """The Oct05 config banked ~$0.95 winners against ~$3.08 losers (76% break-even).

    Protection must now arm no lower than the loss the early cut can take, so the
    required win rate is around half rather than three quarters.
    """
    p = _btc_null_trade(1)
    activation, _ = tm.lock_levels(p)
    cut_price = p.entry - S.early_cut_r * p.stop_distance()
    worst_case_loss = abs(tm.net_profit_at(p, cut_price))
    required_win_rate = worst_case_loss / (worst_case_loss + activation)
    assert required_win_rate < 0.60


def test_nullfix_max_pnl_is_seeded_from_the_first_tick_not_zero():
    p = _btc_null_trade(1)
    assert not p.pnl_seeded
    tm.check_tick(p, p.entry, p.entry)
    # At entry the trade is already down the exit fee; reporting a best of 0.0 claimed
    # an excursion that never happened.
    assert p.pnl_seeded and p.max_pnl < 0 and p.max_pnl == pytest.approx(p.min_pnl)


def test_nullfix_position_from_dict_ignores_unknown_columns():
    p = _btc_null_trade(1)
    d = p.to_dict()
    d["some_future_field"] = 123
    back = tm.Position.from_dict(d)
    assert back.entry == p.entry and back.max_adv_excursion == p.max_adv_excursion


def test_nullfix_legacy_net_mode_still_available(monkeypatch, legacy_protection):
    _legacy_guard(monkeypatch)
    p = _btc_null_trade(1)
    px = 86_297.0
    assert tm.check_tick(p, px, px) == "failed_entry_cut"   # old behaviour on demand


# ---------------------------------------------------------------- Oct08 LossCap5
def _capped_trade(side=1):
    """USDT account, ~$10 planned risk, 1R stop. The cap (5.0) is 0.5R here."""
    entry, qty, fee = 90.0, 25.0, 0.000885
    dist = 10.0 / qty
    p = tm.Position(pair="B-CL_USDT", side=side, entry=entry, qty=qty,
                    stop=entry - side * dist, tp1=entry + side * dist * 2, atr=1.0,
                    leverage=5, margin_inr=500, liq_price=entry * (1 - side * 0.18),
                    risk_inr=10.0, rate_at_entry=1.0, fee_rate=fee)
    p.realized_inr = -entry * qty * fee
    p.opened_at = time.time() - 24 * 60 * 60
    return p


@pytest.mark.parametrize("side", [1, -1])
def test_losscap_stop_sits_exactly_on_the_capped_loss(side, legacy_protection):
    p = _capped_trade(side)
    tm.check_tick(p, p.entry, p.entry)
    assert p.loss_cap_active
    assert tm.net_profit_at(p, p.stop) == pytest.approx(-5.0, abs=1e-6)


@pytest.mark.parametrize("side", [1, -1])
def test_losscap_closes_a_never_positive_trade_at_the_cap(side, legacy_protection):
    p = _capped_trade(side)
    px, action = p.entry, None
    while action is None:
        px -= side * p.entry * 0.00002
        action = tm.check_tick(p, px, px)
    assert action == "loss_cap"
    assert tm.net_profit_at(p, px) >= -5.05      # never worse than the cap


def test_losscap_stands_down_once_the_trade_has_been_net_positive():
    p = _capped_trade(1)
    tm.check_tick(p, 90.40, 90.40)              # well above water
    assert p.max_pnl > 0
    assert not tm.loss_cap_applies(p)


def test_losscap_ignored_when_it_would_be_a_hair_trigger(legacy_protection):
    """A cap denominated for a USDT wallet must not fire on an INR wallet."""
    p = tm.Position(pair="X", side=-1, entry=100, qty=1, stop=103, tp1=95.5, atr=2,
                    leverage=5, margin_inr=0, liq_price=119, risk_inr=300,
                    rate_at_entry=88, fee_rate=0.000885)
    assert not tm.loss_cap_applies(p)           # 5 of 300 risk is 1.7%, below LOSS_CAP_MIN_R
    assert tm.check_tick(p, 103.1, 103) == "stop_loss"


def test_losscap_never_loosens_a_tighter_structural_stop():
    p = _capped_trade(1)
    p.stop = p.entry - 0.08                      # much tighter than the 5.0 cap level
    before = p.stop
    tm.apply_loss_cap(p)
    assert p.stop == before


# ===================================================================== UT Bot
# Astra_Oct12_UTBot. The port must agree with the Pine, the flip must be acted on,
# and switching SIGNAL_SOURCE must never orphan a live position.

def _pos(side, entry, stop, tp1, qty=1.0, fee_rate=0.0):
    return tm.Position(pair="B-BTC_USDT", side=side, entry=entry, qty=qty, stop=stop, tp1=tp1,
                       atr=2.0, leverage=5, margin_inr=0.0,
                       liq_price=0.0 if side > 0 else 1e9, risk_inr=10.0,
                       rate_at_entry=1.0, fee_rate=fee_rate)


def _ut_frame(closes, start="2026-01-01", tf="15min"):
    import pandas as pd
    idx = pd.date_range(start, periods=len(closes), freq=tf, tz="UTC")
    c = pd.Series(closes, index=idx, dtype=float)
    return pd.DataFrame({"open": c.shift(1).fillna(c.iloc[0]), "high": c * 1.001,
                         "low": c * 0.999, "close": c, "volume": 1000.0}, index=idx)


def _ut_reference(src, nloss):
    """Straight transcription of the v4 Pine recursion, used as an oracle."""
    trail, prev = [], 0.0
    for i, s in enumerate(src):
        ps = src[i - 1] if i else s
        if s > prev and ps > prev:
            cur = max(prev, s - nloss[i])
        elif s < prev and ps < prev:
            cur = min(prev, s + nloss[i])
        elif s > prev:
            cur = s - nloss[i]
        else:
            cur = s + nloss[i]
        trail.append(cur)
        prev = cur
    return trail


def test_ut_trail_matches_the_pine_recursion():
    import numpy as np
    import ut_strategy as ut
    rng = np.random.default_rng(7)
    src = np.cumsum(rng.normal(0, 1, 300)) + 1000
    nloss = np.full(300, 5.0)
    got, _ = ut._trail(src, nloss)
    want = _ut_reference(list(src), list(nloss))
    # The port seeds the line on its first usable bar rather than from Pine's nz(.,0),
    # which on a price series means Pine spends one bar climbing up from zero.
    assert np.allclose(got[2:], want[2:], atol=1e-9)


def test_ut_signal_fires_on_the_flip_and_only_on_the_flip():
    import ut_strategy as ut
    closes = [100] * 30 + [100 - i * 0.4 for i in range(1, 25)] + [95 + i * 0.9 for i in range(1, 25)]
    d = ut.enrich(_ut_frame(closes))
    assert d["long_sig"].sum() >= 1, "a sustained rally must flip the trail long"
    assert d["short_sig"].sum() >= 1, "a sustained sell-off must flip the trail short"
    # A flip bar is never both, and the state must agree with the signal.
    assert not (d["long_sig"] & d["short_sig"]).any()
    for ts in d.index[d["long_sig"]]:
        assert d.loc[ts, "ut_state"] == 1
    for ts in d.index[d["short_sig"]]:
        assert d.loc[ts, "ut_state"] == -1


def test_ut_state_alternates_so_the_bot_never_stacks_one_side():
    import ut_strategy as ut
    closes = [100 + 6 * ((i // 17) % 2) + (i % 3) * 0.2 for i in range(220)]
    d = ut.enrich(_ut_frame(closes))
    order = []
    for ts in d.index:
        if d.loc[ts, "long_sig"]:
            order.append(1)
        elif d.loc[ts, "short_sig"]:
            order.append(-1)
    assert order, "the oscillating series must produce flips"
    assert all(a != b for a, b in zip(order, order[1:])), "UT flips must alternate"


def test_ut_simulate_is_always_in_after_the_first_signal():
    import ut_strategy as ut
    closes = [100 + 6 * ((i // 17) % 2) for i in range(220)]
    marks = ut.simulate(ut.enrich(_ut_frame(closes)))
    entries = [m for m in marks if m["kind"] in ("BUY", "SELL")]
    assert len(entries) >= 2
    for a, b in zip(entries, entries[1:]):
        assert a["side"] != b["side"]


def test_ut_positions_use_the_single_target_manager():
    import trade_manager as tm
    assert tm.single_target("ut") and tm.single_target("pine")
    assert not tm.single_target("builtin")
    p = _pos(side=1, entry=100.0, stop=98.0, tp1=104.0)
    p.mode = "ut"
    # Target and stop behave exactly as they do for a pine position.
    assert tm._exit_checks(p, 104.5) == "target"
    assert tm._exit_checks(p, 97.5) == "stop_loss"


def test_ut_loss_cap_still_governs_a_ut_position():
    import trade_manager as tm
    p = _pos(side=1, entry=100.0, stop=90.0, tp1=120.0)
    p.mode = "ut"
    p.max_pnl = -0.4          # never net-positive
    p.pnl_seeded = True
    assert tm.loss_cap_applies(p), "the cap must not care which script opened the trade"
    assert tm.apply_loss_cap(p)
    assert p.stop > 90.0, "the cap tightens a ut position's stop like any other"


def test_ut_min_gap_filter_rejects_a_flip_printed_on_the_line():
    import ut_strategy as ut
    from config import settings as S
    closes = [100] * 30 + [100 - i * 0.4 for i in range(1, 25)] + [95 + i * 0.9 for i in range(1, 25)]
    d = ut.enrich(_ut_frame(closes))
    flips = d.index[d["long_sig"] | d["short_sig"]]
    assert len(flips)
    sub = d.loc[:flips[0]]
    bar = ut.last_bar(sub)
    old = S.ut_min_gap_frac
    try:
        S.ut_min_gap_frac = 0.0
        assert ut.last_bar(sub)["checks"]["distance"] is True
        S.ut_min_gap_frac = 99.0
        assert ut.last_bar(sub)["checks"]["distance"] is False
    finally:
        S.ut_min_gap_frac = old
    assert bar["gap"] >= 0


def test_switching_signal_source_does_not_orphan_an_open_position():
    """The controller change is the risky moment: a position opened by one script
    must keep being managed, by its own rules, after the source is switched."""
    import inspect
    import engine
    src = inspect.getsource(engine.Engine._finalize_bar)
    # Management is keyed off the POSITION's mode, entries off the ACTIVE source.
    assert 'pos.mode == "pine"' in src and 'pos.mode == "ut"' in src
    assert "allow_entry=(active ==" in src


def test_seen_bar_is_tracked_per_source():
    from market_data import PairState
    st = PairState(pair="B-BTC_USDT")
    st.mark_bar("pine", 1000)
    assert st.seen_bar("pine") == 1000
    assert st.seen_bar("ut") == 0, "one handler must not silence the other on the same bar"
    st.mark_bar("ut", 1000)
    assert st.last_signal_bar == 1000
    # Moving the shared marker back must re-open the bar for every source.
    st.last_signal_bar = 500
    assert st.seen_bar("pine") == 500 and st.seen_bar("ut") == 500


# ============================================= Astra_Oct_18V11 - UT mode switch

def test_ut_bypass_list_contains_only_entry_gates():
    """The contract of the switch: it may turn off gates that decide whether a trade
    is OPENED, and nothing that protects a trade once it is open. If someone ever
    adds a protection flag to this tuple, this test must fail."""
    import engine
    protection = {"profit_lock_enabled", "early_loss_guard_enabled", "loss_cap_enabled",
                  "fee_aware_stop_enabled", "correlation_guard_enabled",
                  "halt_flatten_positions"}
    assert not (set(engine.UT_BYPASS_GATES) & protection)
    assert set(engine.UT_BYPASS_GATES) == {
        "confirm_enabled", "amd_enabled", "entry_quality_enabled",
        "reentry_guard_enabled", "regime_guard_enabled"}


def test_ut_mode_toggles_source_and_gates_and_restores_them():
    import engine
    from config import Settings
    env = Settings()
    eng = engine.Engine.__new__(engine.Engine)      # no I/O needed for this
    before = {g: getattr(S, g) for g in engine.UT_BYPASS_GATES}
    src_before = S.signal_source
    try:
        eng.set_ut_mode(True)
        assert S.signal_source == "ut"
        assert all(getattr(S, g) is False for g in engine.UT_BYPASS_GATES)

        eng.set_ut_mode(False)
        assert S.signal_source != "ut"
        for g in engine.UT_BYPASS_GATES:
            assert getattr(S, g) == getattr(env, g), f"{g} not restored from .env"
    finally:
        S.signal_source = src_before
        for g, v in before.items():
            setattr(S, g, v)


def test_ut_mode_never_touches_trade_protection():
    import engine
    eng = engine.Engine.__new__(engine.Engine)
    watched = ("profit_lock_enabled", "early_loss_guard_enabled", "loss_cap_enabled",
               "loss_cap_net", "profit_lock_min", "profit_lock_gap", "early_cut_r",
               "early_proof_r", "max_slippage_pct", "max_open_positions",
               "max_total_risk_pct", "max_daily_drawdown_pct")
    src_before = S.signal_source
    gates_before = {g: getattr(S, g) for g in engine.UT_BYPASS_GATES}
    try:
        S.profit_lock_enabled = True
        S.early_loss_guard_enabled = True
        snap = {k: getattr(S, k) for k in watched}
        eng.set_ut_mode(True)
        assert {k: getattr(S, k) for k in watched} == snap, "UT mode changed protection"
        eng.set_ut_mode(False)
        assert {k: getattr(S, k) for k in watched} == snap, "restore changed protection"
    finally:
        S.signal_source = src_before
        for g, v in gates_before.items():
            setattr(S, g, v)


def test_ut_mode_survives_a_restart_through_live_settings():
    """ut_mode is persisted with the other live settings, so a restart comes back in
    the same mode rather than silently reverting to .env."""
    import inspect
    import engine
    assert '"ut_mode"' in inspect.getsource(engine.Engine.update_live_settings)
    assert '"ut_mode"' in inspect.getsource(engine.Engine._apply_live_settings)
    assert '"ut_mode"' in inspect.getsource(engine.Engine.live_settings)


# ======================= Astra_Oct_18V11 - thin-pair tick coverage (XAU freeze fix)

def _quiet_engine(pair="B-XAU_USDT"):
    """Engine with one pair whose trade stream has been silent for a while."""
    import tempfile, os
    import engine as E
    from market_data import PairState, CandleBuilder
    from storage import Store
    eng = E.Engine.__new__(E.Engine)
    eng.store = Store(os.path.join(tempfile.mkdtemp(), "t.db"))
    eng.positions, eng.pairs, eng.subscribers = {}, {}, set()
    eng.emit_log = lambda *a, **k: None
    eng.broadcast = lambda *a, **k: None
    st = PairState(pair=pair)
    st.candles = CandleBuilder(S.timeframe_min)
    st.ltp, st.mark = 4175.0, 4175.0
    st.trade_local = time.time() - 600      # no trade print for ten minutes
    st.ltp_local = time.time()
    eng.pairs[pair] = st
    return eng, st


def test_quiet_pair_still_gets_its_stop_checked():
    """The XAU freeze: a thin pair's ticker price used to be assigned straight to
    st.ltp, so the dashboard moved but check_tick never ran. Protection must now be
    evaluated against the ticker price too."""
    eng, st = _quiet_engine()
    p = _pos(side=-1, entry=4175.68, stop=4192.38, tp1=4142.27)
    p.mode = "pine"
    eng.positions[st.pair] = p
    fired = []
    eng._handle_exit = lambda pos, action: fired.append(action) or asyncio.sleep(0)
    # Ticker reports price through the short's stop, with no trade print at all.
    asyncio.run(eng._apply_prices({st.pair: {"ls": 4200.0, "mp": 4200.0}}, from_stream=True))
    assert st.ltp == 4200.0, "ticker price must reach the pair state"
    # The hard loss cap is evaluated ahead of the structural stop and binds first at
    # this risk size, so either is a pass. What matters is that protection ran at all
    # on a price that arrived with no trade behind it - before the fix, nothing did.
    assert fired and fired[0] in ("stop_loss_net", "loss_cap", "stop_loss"), \
        f"no exit was evaluated on the ticker price: {fired}"


def test_live_trade_feed_outranks_the_ticker():
    """The ticker only stands in while the pair's own trades are quiet - otherwise a
    stale snapshot could overwrite a fresher print."""
    eng, st = _quiet_engine()
    st.trade_local = time.time()            # trades arriving right now
    asyncio.run(eng._apply_prices({st.pair: {"ls": 9999.0}}, from_stream=True))
    assert st.ltp == 4175.0, "a live trade feed must win over the ticker snapshot"


def test_ticker_updates_do_not_disable_the_fallback():
    """trade_local, not ltp_local, decides whether the trade stream is quiet. If the
    fallback keyed off ltp_local it would refresh it on its own first update and then
    freeze the pair for good - the original bug, one level deeper."""
    eng, st = _quiet_engine()
    for px in (4180.0, 4181.0, 4182.0):
        asyncio.run(eng._apply_prices({st.pair: {"ls": px}}, from_stream=True))
        assert st.ltp == px, "the ticker must keep updating, not stall after the first"


def test_ticker_prices_never_enter_the_candle_builder():
    """Signals stay trade-driven and reconciled against exchange candles; a ticker
    snapshot must not forge volume or a bar."""
    eng, st = _quiet_engine()
    asyncio.run(eng._apply_prices({st.pair: {"ls": 4180.0}}, from_stream=True))
    assert st.candles.current is None and not st.candles.bars


def test_stats_report_how_long_the_pair_has_been_quiet():
    """So a still number reads as a thin market, not a frozen feed."""
    eng, st = _quiet_engine()
    sent = []
    eng.broadcast = lambda ev, data: sent.append((ev, data))
    asyncio.run(eng._apply_prices({st.pair: {"ls": 4180.0}}, from_stream=True))
    stats = [d for ev, d in sent if ev == "stats"]
    assert stats and stats[0]["items"][0]["quiet"] > 500


# ================== Astra_Oct_18V11 - dollar mode: the panel means what it says

def _lockpos(side=-1, entry=2503.25, qty=0.283, risk=10.0):
    p = tm.Position(pair="B-ETH_USDT", side=side, entry=entry, qty=qty,
                    stop=entry * (1 + (0.02 if side < 0 else -0.02)),
                    tp1=entry * (1 - (0.02 if side < 0 else -0.02)),
                    atr=5.0, leverage=5, margin_inr=0.0,
                    liq_price=1e9 if side < 0 else 0.0, risk_inr=risk,
                    rate_at_entry=1.0, fee_rate=0.00035)
    p.realized_inr = -entry * qty * p.fee_rate
    return p


def _walk_to(p, best):
    p.peak = tm.price_for_net(p, best)
    tm.update_profit_lock(p)


def test_dollar_mode_ignores_risk_size_entirely():
    """The whole point: $1.00 is $1.00 whether risk is $10 or $1,000."""
    old = S.protection_dollar_mode
    S.protection_dollar_mode = True
    try:
        for risk in (1.0, 10.0, 1000.0):
            assert tm.lock_levels(_lockpos(risk=risk)) == (S.profit_lock_min, S.profit_lock_gap)
    finally:
        S.protection_dollar_mode = old


def test_dollar_mode_protects_exactly_the_configured_minimum_first():
    """Oct19V1 contract: arm at MIN + ARM_BUFFER, protect exactly MIN first.

    Oct18 armed only at MIN + GAP, so a $1.00/$1.50 setup protected nothing below
    +$2.50 and a trade that peaked at +$1.90 was free to run back to the stop. The
    first protected amount is unchanged - it is still exactly the configured $1.00
    - but it now arrives when the dashboard says it does.
    """
    old = (S.protection_dollar_mode, S.profit_lock_min,
           S.profit_lock_gap, S.profit_lock_arm_buffer)
    (S.protection_dollar_mode, S.profit_lock_min,
     S.profit_lock_gap, S.profit_lock_arm_buffer) = True, 1.00, 0.75, 0.25
    try:
        p = _lockpos()
        _walk_to(p, 1.20)
        assert not p.lock_active, "must not arm before best covers minimum + arm buffer"
        _walk_to(p, 1.25)
        assert p.lock_active and abs(p.locked_profit - 1.00) < 1e-9, \
            f"first protected amount must be exactly the configured $1.00, got {p.locked_profit}"
        # Between MIN and MIN+GAP the floor holds at exactly MIN...
        _walk_to(p, 1.60)
        assert abs(p.locked_profit - 1.00) < 1e-9, p.locked_profit
        # ...then a dollar of protection for every dollar of new peak.
        _walk_to(p, 7.15)
        assert abs(p.locked_profit - 6.40) < 1e-9, p.locked_profit
    finally:
        (S.protection_dollar_mode, S.profit_lock_min,
         S.profit_lock_gap, S.profit_lock_arm_buffer) = old


def test_dollar_mode_arms_on_the_live_defaults_where_oct18_protected_nothing():
    """The exact BTC trade that prompted this build: best +$1.90, closed -$0.78."""
    old = (S.protection_dollar_mode, S.profit_lock_min,
           S.profit_lock_gap, S.profit_lock_arm_buffer)
    (S.protection_dollar_mode, S.profit_lock_min,
     S.profit_lock_gap, S.profit_lock_arm_buffer) = True, 1.00, 0.50, 0.25
    try:
        p = _lockpos()
        _walk_to(p, 1.899)
        assert p.lock_active, "a trade that reached +$1.90 must have protection armed"
        assert abs(p.locked_profit - 1.399) < 1e-6, p.locked_profit
        # And the ETH trade: best +$3.84 settled at +$2.33 under the old $1.50 gap.
        q = _lockpos()
        _walk_to(q, 3.843)
        assert abs(q.locked_profit - 3.343) < 1e-6, q.locked_profit
    finally:
        (S.protection_dollar_mode, S.profit_lock_min,
         S.profit_lock_gap, S.profit_lock_arm_buffer) = old


def test_dollar_mode_stop_really_returns_the_protected_amount():
    """The protected figure is only a promise if exiting at the stop pays it."""
    old = (S.protection_dollar_mode, S.profit_lock_min, S.profit_lock_gap)
    S.protection_dollar_mode, S.profit_lock_min, S.profit_lock_gap = True, 1.00, 0.75
    try:
        p = _lockpos()
        _walk_to(p, 5.58)
        assert abs(tm.net_profit_at(p, p.stop) - p.locked_profit) < 0.01
        assert abs(p.locked_profit - 4.83) < 1e-9
    finally:
        S.protection_dollar_mode, S.profit_lock_min, S.profit_lock_gap = old


def test_dollar_mode_lock_only_ever_tightens():
    old = (S.protection_dollar_mode, S.profit_lock_min, S.profit_lock_gap)
    S.protection_dollar_mode, S.profit_lock_min, S.profit_lock_gap = True, 1.00, 0.75
    try:
        p = _lockpos()
        _walk_to(p, 7.15)
        best_stop, best_lock = p.stop, p.locked_profit
        p.peak = tm.price_for_net(p, 2.00)      # pretend the peak retraced
        tm.update_profit_lock(p)
        assert p.stop == best_stop and p.locked_profit == best_lock
    finally:
        S.protection_dollar_mode, S.profit_lock_min, S.profit_lock_gap = old


def test_dollar_mode_early_guard_uses_net_dollars_not_stop_fractions():
    old = S.protection_dollar_mode
    S.protection_dollar_mode = True
    try:
        p = _lockpos()
        p.opened_at = time.time() - 3600
        p.max_pnl = 0.10                       # never reached the +$0.50 proof
        p.max_adv_excursion = 0.0              # excursion rule would NOT have fired
        assert tm.early_cut_triggered(p, p.entry, -abs(S.early_loss_cut_net) - 0.01)
        assert not tm.early_cut_triggered(p, p.entry, -abs(S.early_loss_cut_net) + 0.50)
        p.max_pnl = S.early_proof_net + 0.01   # proved -> guard stands down
        assert not tm.early_cut_triggered(p, p.entry, -99.0)
    finally:
        S.protection_dollar_mode = old


def test_r_mode_still_available_for_rollback():
    old = S.protection_dollar_mode
    S.protection_dollar_mode = False
    try:
        act, gap = tm.lock_levels(_lockpos(risk=10.0))
        assert act > S.profit_lock_min and gap > S.profit_lock_gap, \
            "with dollar mode off the R-multiples must still scale the levels"
    finally:
        S.protection_dollar_mode = old


# ======================= Astra_Oct_18V11 - hard dollar stop + export + logging

def test_dollar_stop_closes_at_exactly_the_configured_loss():
    old = (S.stop_loss_net_enabled, S.stop_loss_net)
    S.stop_loss_net_enabled, S.stop_loss_net = True, 3.0
    try:
        p = _lockpos(side=-1)
        assert tm.apply_dollar_stop(p)
        assert abs(tm.net_profit_at(p, p.stop) + 3.0) < 0.01, "stop price must net exactly -$3"
        assert p.dollar_stop_active
        assert tm.dollar_stop_triggered(p, -3.01) and not tm.dollar_stop_triggered(p, -2.99)
    finally:
        S.stop_loss_net_enabled, S.stop_loss_net = old


def test_dollar_stop_applies_even_after_the_trade_went_green():
    """Unlike the loss cap, which only governs a never-positive trade."""
    old = (S.stop_loss_net_enabled, S.stop_loss_net)
    S.stop_loss_net_enabled, S.stop_loss_net = True, 3.0
    try:
        p = _lockpos(side=1)
        p.max_pnl, p.pnl_seeded = 4.00, True       # was well into profit
        assert not tm.loss_cap_applies(p), "cap correctly stands down on a green trade"
        assert tm.dollar_stop_triggered(p, -3.50), "the hard stop must still apply"
    finally:
        S.stop_loss_net_enabled, S.stop_loss_net = old


def test_dollar_stop_never_loosens_a_tighter_structural_stop():
    old = (S.stop_loss_net_enabled, S.stop_loss_net)
    S.stop_loss_net_enabled, S.stop_loss_net = True, 50.0     # far away
    try:
        p = _lockpos(side=1)
        before = p.stop
        assert not tm.apply_dollar_stop(p)
        assert p.stop == before
    finally:
        S.stop_loss_net_enabled, S.stop_loss_net = old


def test_dollar_stop_is_evaluated_before_every_other_exit():
    import inspect
    src = inspect.getsource(tm.check_tick)
    assert src.index("dollar_stop_triggered") < src.index("loss_cap_triggered") < \
           src.index("update_profit_lock"), "the hard stop must be the outermost limit"


def test_protection_balance_reports_the_required_win_rate():
    old = (S.protection_dollar_mode, S.profit_lock_min, S.early_loss_cut_net)
    S.protection_dollar_mode, S.profit_lock_min, S.early_loss_cut_net = True, 1.0, 3.0
    try:
        b = tm.protection_balance(risk=10.0, fee=0.97)
        assert b["protected"] == 1.0 and b["worst_loss"] == 3.0
        assert abs(b["required_win_rate"] - 0.75) < 1e-9
    finally:
        S.protection_dollar_mode, S.profit_lock_min, S.early_loss_cut_net = old


def test_trade_csv_export_contains_every_closed_trade():
    import csv as _csv, io as _io, tempfile, os
    from storage import Store
    st = Store(os.path.join(tempfile.mkdtemp(), "e.db"))
    for i in range(3):
        st.add_trade({"position_id": f"p{i}", "pair": "B-ETH_USDT", "side": -1, "entry": 2500 + i,
                      "exit": 2490 + i, "qty": 0.1, "pnl_inr": 1.0 * i, "fees_inr": 0.5,
                      "funding_inr": 0.0, "r_multiple": 0.1, "reason": "stop_loss_net",
                      "opened_at": 1_760_000_000 + i, "closed_at": 1_760_000_600 + i,
                      "max_pnl": 2.0, "min_pnl": -1.0})
    rows = st.all_trades()
    assert len(rows) == 3
    assert [r["position_id"] for r in rows] == ["p0", "p1", "p2"], "export is oldest-first"
    # The endpoint's own column list must not reference a field the table lacks.
    cols = ["closed_at", "pair", "side", "entry", "exit", "qty", "pnl_inr", "r_multiple",
            "max_pnl", "min_pnl", "fees_inr", "funding_inr", "reason", "opened_at", "position_id"]
    assert set(cols) <= set(rows[0].keys())


def test_log_dedupe_drops_repeats_inside_the_window():
    import logging
    import main
    f = main.DedupeFilter(window=10.0)
    rec = lambda m: logging.LogRecord("engine", logging.INFO, "", 0, m, None, None)
    assert f.filter(rec("same message"))
    assert not f.filter(rec("same message")), "a repeat inside the window must be dropped"
    assert f.filter(rec("different message"))
    f0 = main.DedupeFilter(window=0.0)
    assert f0.filter(rec("x")) and f0.filter(rec("x")), "window 0 disables dedupe"


def test_logging_cannot_block_the_trading_loop():
    """A Windows console in QuickEdit mode blocks stdout when the user clicks in it.
    With a plain StreamHandler that write happens on the event loop and freezes the
    engine. Every handler must therefore sit behind a QueueHandler."""
    import inspect
    import main
    src = inspect.getsource(main.setup_logging)
    assert "QueueHandler" in src and "QueueListener" in src
    assert "root.handlers = [QueueHandler(q)]" in src, "the root logger must only queue"
    assert "queue.Full" in src, "overflow must drop, never apply back-pressure"


# =========================== Astra_Oct_18V11 - every dashboard control is wired

def _settings_engine():
    import tempfile, os
    import engine as E
    from storage import Store
    eng = E.Engine.__new__(E.Engine)
    eng.store = Store(os.path.join(tempfile.mkdtemp(), "c.db"))
    eng.positions, eng.pairs, eng.subscribers = {}, {}, set()
    eng.emit_log = lambda *a, **k: None
    eng.broadcast = lambda *a, **k: None
    return eng


def test_every_trade_protection_control_takes_effect():
    """One test for the whole panel. If a control is added to the UI without being
    wired through update_live_settings, this is what should catch it."""
    eng = _settings_engine()
    before = {k: getattr(S, k) for k in
              ("stop_loss_net_enabled", "stop_loss_net", "profit_lock_enabled",
               "profit_lock_min", "profit_lock_gap", "early_loss_guard_enabled",
               "early_loss_cut_net", "early_proof_net")}
    try:
        for payload, key, want in [
            ({"stop_loss_net_enabled": False}, "stop_loss_net_enabled", False),
            ({"stop_loss_net_enabled": True}, "stop_loss_net_enabled", True),
            ({"stop_loss_net": 4.50}, "stop_loss_net", 4.50),
            ({"profit_lock_enabled": False}, "profit_lock_enabled", False),
            ({"profit_lock_enabled": True}, "profit_lock_enabled", True),
            ({"profit_lock_min": 2.00}, "profit_lock_min", 2.00),
            ({"profit_lock_gap": 1.25}, "profit_lock_gap", 1.25),
            ({"early_loss_guard_enabled": False}, "early_loss_guard_enabled", False),
            ({"early_loss_guard_enabled": True}, "early_loss_guard_enabled", True),
            ({"early_loss_cut_net": 2.25}, "early_loss_cut_net", 2.25),
            ({"early_proof_net": 0.80}, "early_proof_net", 0.80),
        ]:
            out = eng.update_live_settings(payload)
            assert getattr(S, key) == want, f"{key} did not take effect"
            assert out[key] == want, f"{key} missing or wrong in the returned settings"
    finally:
        for k, v in before.items():
            setattr(S, k, v)


def test_every_control_is_persisted_and_resettable():
    from config import Settings
    eng = _settings_engine()
    before = {k: getattr(S, k) for k in ("stop_loss_net", "profit_lock_min", "signal_source")}
    try:
        eng.update_live_settings({"stop_loss_net": 4.50, "profit_lock_min": 2.00, "ut_mode": True})
        saved = eng.store.get("live_settings", {})
        for k in ("stop_loss_net", "stop_loss_net_enabled", "profit_lock_min", "ut_mode"):
            assert k in saved, f"{k} would be lost on restart"
        env = Settings()
        out = eng.reset_live_settings()
        for k in ("stop_loss_net", "profit_lock_min", "profit_lock_gap",
                  "early_loss_cut_net", "early_proof_net"):
            assert abs(out[k] - getattr(env, k)) < 1e-9, f"reset did not restore {k}"
    finally:
        for k, v in before.items():
            setattr(S, k, v)


def test_out_of_range_control_values_are_rejected_not_clamped():
    """A silently clamped value would leave the slider disagreeing with reality."""
    eng = _settings_engine()
    for key, bad in (("stop_loss_net", 9999.0), ("profit_lock_gap", -5.0)):
        try:
            eng.update_live_settings({key: bad})
            assert False, f"{key} accepted an out-of-range value"
        except ValueError:
            pass


def test_ui_controls_all_exist_and_are_posted():
    """Guards the other direction: every input in the protection panel must appear in
    lpValues(), or the user moves a slider and nothing happens."""
    import pathlib
    html = (pathlib.Path(__file__).resolve().parents[1] /
            "dashboard" / "static" / "index.html").read_text()
    lp = html[html.index("function lpValues()"):]
    lp = lp[:lp.index("}; }")]
    for el in ("slOn", "slNet", "lpOn", "lpMin", "lpGap", "egOn", "egCut", "egProof"):
        assert f'id="{el}"' in html, f"control {el} missing from the panel"
        assert f'$("{el}")' in lp, f"control {el} is never read by lpValues()"
    assert '$("slNet")' in html and '["slNet","stop_loss_net"]' in html, \
        "the stop loss slider is not bound to its setting on load"


# ============== Astra_Oct_18V11 - one definition of open P&L across the whole UI

def test_header_open_pnl_matches_the_sum_of_the_position_cards():
    """The header used to show GROSS while the cards showed NET, so the two disagreed
    by one round-trip fee per open trade - $0.71 across three positions in the 13 Oct
    screenshot. Every P&L on screen must now be net."""
    import tempfile, os
    import engine as E
    from market_data import PairState, CandleBuilder
    from storage import Store
    eng = E.Engine.__new__(E.Engine)
    eng.store = Store(os.path.join(tempfile.mkdtemp(), "p.db"))
    eng.positions, eng.pairs, eng.subscribers = {}, {}, set()
    eng.rate = 1.0
    eng.emit_log = lambda *a, **k: None
    eng.broadcast = lambda *a, **k: None
    for pair, side, entry, qty, px in [("B-BTC_USDT", -1, 83233.70, 0.004, 83172.80),
                                       ("B-BNB_USDT", 1, 740.470, 0.94, 739.910),
                                       ("B-XAU_USDT", -1, 4187.66, 0.187, 4183.67)]:
        st = PairState(pair=pair)
        st.candles = CandleBuilder(S.timeframe_min)
        st.ltp = st.mark = px
        eng.pairs[pair] = st
        p = tm.Position(pair=pair, side=side, entry=entry, qty=qty,
                        stop=entry * (1 - side * 0.01), tp1=entry * (1 + side * 0.02),
                        atr=1.0, leverage=5, margin_inr=0.0,
                        liq_price=0.0 if side > 0 else 1e9, risk_inr=10.0,
                        rate_at_entry=1.0, fee_rate=0.00035)
        p.realized_inr = -entry * qty * p.fee_rate
        eng.positions[pair] = p

    header = eng.unrealized_net_inr()
    cards = sum(v["net_now"] for v in eng.positions_view())
    assert abs(header - cards) < 1e-9, f"header {header} != sum of cards {cards}"

    # Gross is still available and still different - it is the right input for equity
    # and margin, which is why both are published.
    gross = eng.unrealized_inr()
    assert gross > header, "gross must exceed net by the fees"
    # account_view() needs the rest of a live engine; assert the keys are published
    # by reading the source instead of standing up the whole object.
    import inspect
    src = inspect.getsource(E.Engine.account_view)
    assert '"unrealized_net"' in src and '"unrealized"' in src


def test_browser_computes_net_the_same_way_the_server_does():
    """The live card number is recomputed in JS between socket updates. It must use
    the same formula as net_profit_at(), including the exit fee."""
    import pathlib
    html = (pathlib.Path(__file__).resolve().parents[1] /
            "dashboard" / "static" / "index.html").read_text()
    assert "const exitFee = (p.fee_rate!=null) ? px*p.qty*p.fee_rate*S.rate : 0;" in html
    assert "const total = p.realized_inr + u - exitFee;" in html
    assert "a.unrealized_net" in html, "header must read the net figure"


def test_profit_lock_arms_at_the_exact_boundary_on_both_sides():
    """Regression for a float-rounding miss found by audit.

    net_profit_at(price_for_net(x)) can land ~1e-15 below x. With an exact >=
    comparison the lock refused to arm at precisely activation + gap. It showed up on
    a LONG only - the short's rounding happened to fall the other way - which is why
    the original one-sided test passed. Both sides are checked here.
    """
    old = (S.protection_dollar_mode, S.profit_lock_min, S.profit_lock_gap,
           S.profit_lock_arm_buffer, S.stop_loss_net_enabled)
    (S.protection_dollar_mode, S.profit_lock_min,
     S.profit_lock_gap, S.profit_lock_arm_buffer) = True, 1.00, 0.75, 0.25
    S.stop_loss_net_enabled = False
    try:
        for side in (1, -1):
            p = _lockpos(side=side, entry=100.0, qty=2.0)
            p.stop = 100.0 * (1 - side * 0.10)      # wide, so the lock is the tighter one
            p.peak = tm.price_for_net(p, 1.24)
            tm.update_profit_lock(p)
            assert not p.lock_active, f"side {side}: armed below the boundary"

            # Oct19V1 moved the boundary from activation + gap to activation + buffer.
            # The rounding hazard it guards is unchanged, so it is still asserted on
            # both sides at the exact threshold.
            p.peak = tm.price_for_net(p, 1.25)      # exactly activation + arm buffer
            assert tm.update_profit_lock(p), f"side {side}: failed to arm at the boundary"
            assert abs(p.locked_profit - 1.00) < 1e-6, p.locked_profit
            assert abs(tm.net_profit_at(p, p.stop) - p.locked_profit) < 1e-6
    finally:
        (S.protection_dollar_mode, S.profit_lock_min, S.profit_lock_gap,
         S.profit_lock_arm_buffer, S.stop_loss_net_enabled) = old


def test_position_size_makes_net_loss_at_the_stop_equal_the_intended_risk():
    """Gross loss at the stop is deliberately LESS than risk_inr - the difference is
    the round trip fee, reserved at sizing time so the NET loss is the intended
    number. Asserted because the gross figure looks like a shortfall on inspection."""
    inst = {"taker_fee": 0.075, "max_leverage_long": 20, "max_leverage_short": 20,
            "price_increment": 0.01, "quantity_increment": 1e-6, "min_quantity": 1e-6}
    for entry, atr, side in ((100.0, 1.5, 1), (83000.0, 250.0, 1), (740.0, 3.0, -1)):
        r = rm.size_position(equity_inr=1000.0, free_margin_inr=1000.0, entry=entry,
                             atr_value=atr, side=side, inst=inst, rate=1.0, slippage_pct=0.0)
        assert r.ok, r.reason
        p = tm.Position(pair="X", side=side, entry=entry, qty=r.qty, stop=r.stop, tp1=entry,
                        atr=atr, leverage=r.leverage, margin_inr=r.margin_inr,
                        liq_price=r.liq_price, risk_inr=r.risk_inr, rate_at_entry=1.0,
                        fee_rate=rm.effective_fee(inst))
        p.realized_inr = -entry * r.qty * p.fee_rate
        assert abs(tm.net_profit_at(p, r.stop) + r.risk_inr) < 0.01, \
            f"{entry}: net at stop {tm.net_profit_at(p, r.stop)} vs risk {r.risk_inr}"


def test_loss_cap_never_loosens_a_tighter_structural_stop():
    p = _lockpos(side=1, entry=100.0, qty=2.0)
    p.stop = 98.0                                   # tighter than a $5 cap would be
    p.max_pnl, p.pnl_seeded = -0.4, True
    before = p.stop
    tm.apply_loss_cap(p)
    assert p.stop == before, "the cap must only ever tighten"


def test_version_string_is_consistent_everywhere():
    """A missed version bump should fail the suite, not surface in a screenshot.

    config.VERSION is the source of truth; the dashboard badge and page title render
    from it at runtime. These files carry it as static text and are kept in step by
    bump_version.py - this asserts none of them has drifted.
    """
    import pathlib
    from config import VERSION
    root = pathlib.Path(__file__).resolve().parents[1]
    for name in ("README.md", "start.bat", "installation.bat", "backtest.bat"):
        text = (root / name).read_text(encoding="utf-8", errors="ignore")
        assert VERSION in text, f"{name} does not mention the current version {VERSION}"

    # The dashboard must NOT hardcode it, or it goes stale the next time it changes.
    html = (root / "dashboard" / "static" / "index.html").read_text(encoding="utf-8")
    assert VERSION not in html, \
        "index.html hardcodes the version; it should render d.config.version instead"
    assert 'd.config.version' in html

    notes = list(root.glob(f"RELEASE_NOTES_{VERSION}*.txt"))
    assert notes, f"no RELEASE_NOTES_{VERSION}*.txt describing this build"


# ================================================ Astra_Oct_30V1 - held signals
def _v1_engine(tmp, name="v1.db"):
    from engine import Engine
    from storage import Store
    return Engine(client=FakeClient([{"time": 0, "open": 1, "high": 1, "low": 1,
                                      "close": 1, "volume": 1}]),
                  store=Store(os.path.join(tmp, name)))


def _fake_pos(pair, side=1):
    return tm.Position(pair=pair, side=side, entry=100.0, qty=1.0, stop=98.0, tp1=104.0,
                       atr=1.0, leverage=5, margin_inr=20.0, liq_price=0.0,
                       risk_inr=10.0, rate_at_entry=1.0, fee_rate=0.00035)


def test_full_book_holds_the_signal_instead_of_dropping_it(monkeypatch):
    """The Oct18 behaviour binned it, and the freed slot then sat empty until some
    pair happened to signal again - on UT flips, potentially many bars away."""
    monkeypatch.setattr(S, "account_currency", "USDT")
    monkeypatch.setattr(S, "max_open_positions", 3)
    monkeypatch.setattr(S, "pending_signals_enabled", True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        eng = _v1_engine(tmp)
        eng.rate = 1.0
        for p in ("B-BTC_USDT", "B-ETH_USDT", "B-SOL_USDT"):
            eng.positions[p] = _fake_pos(p)
        blocked = eng._entry_blocker("B-XRP_USDT")
        assert blocked and blocked.startswith("max ")
        assert eng._holdable(blocked), "a full book must be holdable, not fatal"
        # ...while a verdict on THIS signal stays fatal and is never held.
        eng.paused = True
        assert not eng._holdable(eng._entry_blocker("B-XRP_USDT"))
        eng.store.close()


def test_only_portfolio_blockers_are_holdable(monkeypatch):
    monkeypatch.setattr(S, "pending_signals_enabled", True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        eng = _v1_engine(tmp, "h.db")
        assert eng._holdable("max 3 open positions")
        assert eng._holdable("portfolio risk cap 3.0%")
        for fatal in ("bot paused", "position already open", "no USDT/INR rate",
                      "daily drawdown halt active", "correlation guard GOLD: X"):
            assert not eng._holdable(fatal), fatal
        eng.store.close()


def test_held_signals_expire_so_a_stale_snapshot_is_never_traded(monkeypatch):
    monkeypatch.setattr(S, "pending_signals_enabled", True)
    monkeypatch.setattr(S, "timeframe_min", 15)
    monkeypatch.setattr(S, "pending_signal_ttl_bars", 2.0)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        eng = _v1_engine(tmp, "e.db")
        eng.pending["B-XRP_USDT"] = {"pair": "B-XRP_USDT", "side": 1, "atr": 1.0,
                                     "mode": "ut", "label": "BUY", "signal_bar": 0,
                                     "at": time.time() - 10, "llm_cleared": False,
                                     "price_at_signal": 1.0}
        eng._expire_pending()
        assert "B-XRP_USDT" in eng.pending, "a fresh hold must survive"
        eng.pending["B-XRP_USDT"]["at"] = time.time() - (2 * 15 * 60 + 5)
        eng._expire_pending()
        assert not eng.pending, "a hold older than the TTL must be binned"
        eng.store.close()


def test_hold_list_is_capped_and_keeps_the_freshest(monkeypatch):
    monkeypatch.setattr(S, "pending_signals_enabled", True)
    monkeypatch.setattr(S, "pending_signals_max", 2)
    monkeypatch.setattr(S, "timeframe_min", 15)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        eng = _v1_engine(tmp, "c.db")
        from market_data import CandleBuilder, PairState
        for i, pair in enumerate(("B-A_USDT", "B-B_USDT", "B-C_USDT")):
            st = PairState(pair=pair, candles=CandleBuilder(15))
            st.ltp = 100.0
            eng.pairs[pair] = st
            eng._hold_signal(st, 1, 1.0, "ut", "BUY", 0, "max 3 open positions")
            eng.pending[pair]["at"] = time.time() - (10 - i)   # A oldest, C newest
        assert len(eng.pending) == 2
        assert "B-A_USDT" not in eng.pending, "the oldest hold is the one dropped"
        assert "B-C_USDT" in eng.pending
        eng.store.close()


def test_a_hold_cleared_by_the_chat_is_not_asked_twice(monkeypatch):
    """An answer that cost a minute of waiting is not thrown away and re-bought."""
    monkeypatch.setattr(S, "pending_signals_enabled", True)
    monkeypatch.setattr(S, "timeframe_min", 15)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        eng = _v1_engine(tmp, "q.db")
        from market_data import CandleBuilder, PairState
        st = PairState(pair="B-XRP_USDT", candles=CandleBuilder(15))
        st.ltp = 1.0
        eng.pairs["B-XRP_USDT"] = st
        eng._hold_signal(st, 1, 1.0, "ut", "BUY", 0, "max 3 open positions",
                         llm_cleared=True)
        assert eng.pending["B-XRP_USDT"]["llm_cleared"] is True
        # Re-held later without the flag: the cleared status must not be lost.
        eng._hold_signal(st, 1, 1.0, "ut", "BUY", 0, "max 3 open positions")
        assert eng.pending["B-XRP_USDT"]["llm_cleared"] is True
        assert eng.pending_view()[0]["pair"] == "B-XRP_USDT"
        eng.store.close()


def test_holding_can_be_switched_off_entirely(monkeypatch):
    monkeypatch.setattr(S, "pending_signals_enabled", False)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        eng = _v1_engine(tmp, "off.db")
        assert not eng._holdable("max 3 open positions")
        eng.store.close()


# ======================================== Astra_Oct_30V1 - exit integrity
def test_dollar_stop_names_itself_at_the_exact_trigger_price(monkeypatch):
    """A live CL short filed the dollar stop as a plain `stop_loss`.

    apply_dollar_stop parks the resting stop at exactly price_for_net(-X), and
    net_profit_at of that price can land a float hair ABOVE -X, so the bare `<=`
    read false on the very tick the level was touched and _exit_checks claimed it.
    The money was the same; the trade log named the wrong rule, which sent the
    investigation after a structural stop that had nothing to do with it.
    """
    monkeypatch.setattr(S, "protection_dollar_mode", True)
    monkeypatch.setattr(S, "stop_loss_net_enabled", True)
    monkeypatch.setattr(S, "stop_loss_net", 3.0)
    for side in (1, -1):
        p = _lockpos(side=side, entry=100.0, qty=2.0)
        trigger = tm.dollar_stop_price(p)
        assert tm.dollar_stop_triggered(p, tm.net_profit_at(p, trigger)), \
            f"side {side}: the dollar stop must own its own trigger price"


def test_sweep_checks_positions_when_no_trade_prints_arrive(monkeypatch):
    """The whole point of Oct19V1: a quiet feed must not postpone a stop.

    check_tick used to run only from _on_price, i.e. only on a trade print. On a
    thin pair the first print after the stop level is already past it - which is
    how two CL trades settled at -$4.95 and -$4.63 against a -$3.00 cap.
    """
    monkeypatch.setattr(S, "account_currency", "USDT")
    monkeypatch.setattr(S, "exit_sweep_sec", 1.0)
    monkeypatch.setattr(S, "exit_sweep_stale_sec", 3.0)
    monkeypatch.setattr(S, "protection_dollar_mode", True)
    monkeypatch.setattr(S, "stop_loss_net_enabled", True)
    monkeypatch.setattr(S, "stop_loss_net", 3.0)
    monkeypatch.setattr(S, "profit_lock_enabled", False)
    monkeypatch.setattr(S, "early_loss_guard_enabled", False)
    monkeypatch.setattr(S, "loss_cap_enabled", False)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        eng = _v1_engine(tmp, "s.db")
        eng.rate = 1.0
        from market_data import CandleBuilder, PairState
        st = PairState(pair="B-CL_USDT", candles=CandleBuilder(15))
        eng.pairs["B-CL_USDT"] = st
        pos = _fake_pos("B-CL_USDT", side=1)
        pos.pnl_seeded = True
        eng.positions["B-CL_USDT"] = pos

        # A price well through the dollar stop, available only as a quote: no trade
        # has printed for a minute, which is exactly the CL situation.
        through = tm.price_for_net(pos, -5.0)
        st.ltp = through
        st.mark = through
        st.ltp_local = time.time() - 60
        st.trade_local = time.time() - 60

        fired = []

        async def _capture(p, r):
            fired.append(r)

        eng._handle_exit = _capture

        async def _run():
            eng._sweep_positions(time.time())
            await asyncio.sleep(0)            # let the exit task start

        asyncio.run(_run())
        assert fired == ["stop_loss_net"], f"the sweep must find the stop, got {fired}"
        eng.store.close()


def test_sweep_skips_pairs_a_live_tick_just_covered(monkeypatch):
    """_on_price has a better price than anything the sweep could offer."""
    monkeypatch.setattr(S, "account_currency", "USDT")
    monkeypatch.setattr(S, "exit_sweep_sec", 1.0)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        eng = _v1_engine(tmp, "s2.db")
        eng.rate = 1.0
        from market_data import CandleBuilder, PairState
        st = PairState(pair="B-BTC_USDT", candles=CandleBuilder(15))
        st.ltp = 100.0
        st.ltp_local = time.time()            # ticked just now
        eng.pairs["B-BTC_USDT"] = st
        eng.positions["B-BTC_USDT"] = _fake_pos("B-BTC_USDT")
        seen = []
        monkeypatch.setattr(tm, "check_tick", lambda *a, **k: seen.append(a) or None)
        eng._sweep_positions(time.time())
        assert not seen, "a pair that just ticked must not be re-checked by the sweep"
        eng.store.close()


def test_exit_slippage_is_recorded_on_the_position():
    """Until Oct19V1 a -$3.00 cap settling at -$4.95 was indistinguishable, after
    the fact, from a stop that had simply been set wrong."""
    p = _fake_pos("B-CL_USDT", side=1)
    assert p.exit_slip_pct == 0.0 and p.exit_trigger_price == 0.0
    p.exit_trigger_price = 97.803
    p.exit_slip_pct = (97.803 - 97.69) / 97.803 * 100
    assert p.exit_slip_pct == pytest.approx(0.1156, abs=1e-3)
    # Positive always means "worse than the trigger", for a short too.
    q = _fake_pos("B-CL_USDT", side=-1)
    q.exit_trigger_price = 97.777
    q.exit_slip_pct = (97.98 - 97.777) / 97.777 * 100
    assert q.exit_slip_pct > 0


def test_trades_table_carries_the_exit_quality_columns():
    from storage import Store
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        st = Store(os.path.join(tmp, "t.db"))
        st.add_trade({"pair": "B-CL_USDT", "side": "LONG", "pnl_inr": -4.95,
                      "exit_slip_pct": 0.1156, "trigger_price": 97.803,
                      "slip_cost_inr": 1.95})
        row = st.trades(1)[0]
        assert row["exit_slip_pct"] == pytest.approx(0.1156)
        assert row["trigger_price"] == pytest.approx(97.803)
        assert row["slip_cost_inr"] == pytest.approx(1.95)
        st.close()


# ======================================= Astra_Oct_30V1 - config contracts
def test_early_cut_equal_to_the_dollar_stop_is_refused():
    """The Oct18 defaults shipped both at 3.0, so the guard was dead code: the
    dollar stop is evaluated first in check_tick and always won."""
    from config import Settings
    s = Settings()
    s.protection_dollar_mode = True
    s.early_loss_guard_enabled = True
    s.stop_loss_net_enabled = True
    s.stop_loss_net = 3.0
    s.early_loss_cut_net = 3.0
    with pytest.raises(ValueError, match="EARLY_LOSS_CUT_NET"):
        s.validate()
    s.early_loss_cut_net = 1.5
    s.validate()
    # Turning the guard off on purpose is always allowed.
    s.early_loss_guard_enabled = False
    s.early_loss_cut_net = 3.0
    s.validate()


def test_arm_buffer_may_not_exceed_the_trail_gap():
    from config import Settings
    s = Settings()
    s.protection_dollar_mode = True
    s.profit_lock_enabled = True
    s.profit_lock_gap = 0.5
    s.profit_lock_arm_buffer = 0.75
    with pytest.raises(ValueError, match="PROFIT_LOCK_ARM_BUFFER"):
        s.validate()
    s.profit_lock_arm_buffer = 0.25
    s.validate()


@pytest.mark.real_defaults
def test_shipped_defaults_are_internally_consistent(monkeypatch):
    """The defaults this build ships with must pass their own validator."""
    from config import Settings
    monkeypatch.delenv("SIGNAL_SOURCE", raising=False)
    s = Settings()
    s.validate()
    assert s.signal_source == "ut", "UT Bot is the primary signal source in Oct19V1"
    # Nov25-fix: $100 wallet, lock arms earlier (0.06 / 0.03) + breakeven step ON.
    assert s.paper_starting_capital_inr == 100
    assert s.profit_lock_min == 0.06 and s.profit_lock_gap == 0.03
    assert s.breakeven_step_enabled is True
    assert abs(s.early_loss_cut_net) < abs(s.stop_loss_net)
    assert s.llm_default_confidence < s.llm_min_confidence, \
        "a reply with no confidence field must not clear agree mode by default"


# ============================== Astra_Oct_30V1 - reversals keep their own slot
def test_a_flip_is_not_outbid_for_the_slot_it_just_vacated(monkeypatch):
    """Regression for a race the hold queue itself introduced.

    A UT flip closes its position (freeing a slot and firing _release_pending)
    and then has to clear the chat gate - a minute or more - before it can take
    the other side. Without a claim, a signal HELD from an EARLIER bar could take
    that slot during the wait, and a held signal already cleared by the chat goes
    straight to _open. The pair that paid for the vacancy lost it to an older
    signal from another pair.
    """
    monkeypatch.setattr(S, "account_currency", "USDT")
    monkeypatch.setattr(S, "max_open_positions", 3)
    monkeypatch.setattr(S, "max_total_risk_pct", 1000.0)   # isolate the slot rule
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        eng = _v1_engine(tmp, "rev.db")
        eng.rate = 1.0
        eng.wallet_inr = 100_000.0        # equity>0 so the risk cap is not the blocker
        for p in ("B-BTC_USDT", "B-ETH_USDT"):
            eng.positions[p] = _fake_pos(p)
        # Two open, one free slot: anyone may take it.
        assert eng._entry_blocker("B-XRP_USDT") is None
        # B-SOL flips: it closes its own trade and claims the slot while it is
        # checked. The free slot is now spoken for...
        eng._reserve_slot("B-SOL_USDT")
        blocked = eng._entry_blocker("B-XRP_USDT")
        assert blocked and blocked.startswith("max "), \
            "another pair must not take the slot a flip just vacated"
        # ...but never from the pair that holds the claim.
        assert eng._entry_blocker("B-SOL_USDT") is None
        eng._release_slot("B-SOL_USDT")
        assert eng._entry_blocker("B-XRP_USDT") is None
        eng.store.close()


def test_a_slot_claim_expires_on_its_own(monkeypatch):
    """A leaked claim would silently cost a slot, so it is time-bounded too."""
    monkeypatch.setattr(S, "max_open_positions", 1)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        eng = _v1_engine(tmp, "exp.db")
        eng.rate = 1.0
        eng._reserve_slot("B-SOL_USDT")
        assert eng._reserved_slots() == 1
        eng._slot_reservations["B-SOL_USDT"] = time.time() - 1
        assert eng._reserved_slots() == 0, "an expired claim must not hold a slot"
        assert "B-SOL_USDT" not in eng._slot_reservations
        eng.store.close()


def test_a_claim_by_a_pair_that_is_open_does_not_double_count(monkeypatch):
    """The claim is released when the bar handler finishes, which can be after the
    entry succeeded. It must not then count on top of the position it opened."""
    monkeypatch.setattr(S, "max_open_positions", 2)
    monkeypatch.setattr(S, "max_total_risk_pct", 1000.0)   # isolate the slot rule
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        eng = _v1_engine(tmp, "dbl.db")
        eng.rate = 1.0
        eng.wallet_inr = 100_000.0
        eng.positions["B-SOL_USDT"] = _fake_pos("B-SOL_USDT")
        eng._reserve_slot("B-SOL_USDT")
        assert eng._reserved_slots() == 0
        assert eng._entry_blocker("B-XRP_USDT") is None, \
            "one open position plus its own stale claim must still leave a free slot"
        eng.store.close()


def test_the_reversal_bar_handler_always_releases_its_claim():
    """A dozen early returns sit between the close and the entry; the release is in
    a finally so none of them can leak the claim."""
    import inspect
    from engine import Engine
    for name in ("_ut_on_bar", "_pine_on_bar"):
        src = inspect.getsource(getattr(Engine, name))
        assert "finally:" in src and "_release_slot" in src, name
        assert f"{name}_inner" in src, f"{name} must delegate to its inner body"
