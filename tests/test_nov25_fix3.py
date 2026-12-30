"""Astra_Nov25_Fix3 - live monitor and structure stop, run through the real engine.

These use the real PairState on purpose: Fix2 read a field it does not have, and
unit tests on trade_manager alone could not see that.
"""
from __future__ import annotations

import asyncio
import os
import sys
import tempfile

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, os.path.dirname(__file__))

from config import settings as S  # noqa: E402
import llm_gate  # noqa: E402
import market_confirmation as mc  # noqa: E402
import trade_manager as tm  # noqa: E402
from llm_gate import MonitorDecision, parse_monitor_decision  # noqa: E402
from market_data import OrderBook, PairState  # noqa: E402
from test_nov25 import _engine  # noqa: E402

PAIR = "B-SOL_USDT"


def make_pos(side=1, **kw):
    d = dict(pair=PAIR, side=side, entry=100.0, qty=1.0, stop=100 - 2 * side, tp1=100 + 8 * side,
             atr=1.0, leverage=5, margin_inr=20.0, liq_price=100 - 18 * side, risk_inr=2.0,
             rate_at_entry=1.0, fee_rate=0.0006, mode="llm")
    d.update(kw)
    return tm.Position(**d)


def frame(price):
    n = 60
    return pd.DataFrame({"open": [price] * n, "high": [price + 0.5] * n, "low": [price - 0.5] * n,
                         "close": [price] * n, "volume": [100.0] * n},
                        index=pd.date_range("2026-01-01", periods=n, freq="15min", tz="UTC"))


def run_bar(monkeypatch, pos, reply, ltp, during=None):
    """One bar close with the chat faked. Returns (engine state, saved rows, closes)."""
    monkeypatch.setattr(S, "llm_enabled", True)
    monkeypatch.setattr(S, "llm_provider", "browser")
    monkeypatch.setattr(S, "llm_monitor_enabled", True)
    out = {"asked": 0, "closed": []}

    async def go(tmp):
        eng = _engine(tmp)
        st = PairState(PAIR)
        st.ltp = ltp
        eng.pairs[PAIR], eng.positions[PAIR] = st, pos
        eng._persist(pos)

        async def ask(pair, pos_snap, market):
            out["asked"] += 1
            if during:
                during(eng, st)
            return reply

        async def close(p, qty, reason, **k):
            out["closed"].append((reason, qty))
            p.qty -= qty
            if p.qty <= 1e-12:
                eng.positions.pop(p.pair, None)
                eng.store.delete_position(p.id)
        eng.llm.monitor, eng._close = ask, close
        await eng._llm_manage_on_bar(st, frame(ltp))
        out["rows"] = eng.store.load_positions()
        eng.store.close()

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        asyncio.run(go(tmp))
    return out


def test_monitor_really_runs_and_stamps_hold(monkeypatch):
    p = make_pos()
    out = run_bar(monkeypatch, p, MonitorDecision("HOLD", 0.8, "ok"), 100.2)
    assert out["asked"] == 1 and out["closed"] == []
    assert p.monitor_count == 1 and p.monitor_last_at > 0


@pytest.mark.parametrize("side", [1, -1])
def test_structure_stop_locks_profit_and_is_saved(monkeypatch, side):
    p = make_pos(side)
    ltp = p.peak = 100 + 4 * side
    out = run_bar(monkeypatch, p, MonitorDecision("HOLD", 0.8, ""), ltp)
    assert side * (p.stop - p.entry) > 0 and side * (ltp - p.stop) > 0
    assert out["rows"][0]["stop"] == p.stop


@pytest.mark.parametrize("side", [1, -1])
def test_structure_stop_never_crosses_price(side):
    p = make_pos(side, peak=100 + 4 * side)
    assert not tm.apply_structure_stop(p, 100 + 3 * side, 100 + 3 * side, 0.0, ltp=100 + 2 * side)
    assert p.stop == 100 - 2 * side


@pytest.mark.parametrize("side", [1, -1])
def test_monitor_stop_through_price_is_ignored(monkeypatch, side):
    p = make_pos(side)
    ltp = 100 + 0.2 * side
    run_bar(monkeypatch, p, MonitorDecision("TIGHTEN_STOP", 0.8, "", new_stop=100 + 5 * side), ltp)
    assert p.stop == 100 - 2 * side
    p = make_pos(side)
    run_bar(monkeypatch, p, MonitorDecision("TIGHTEN_STOP", 0.8, "", new_stop=100 - side), ltp)
    assert p.stop == 100 - side


def test_monitor_stop_uses_price_at_reply_time(monkeypatch):
    p = make_pos()

    def drop(eng, st):
        st.ltp = 98.8
    run_bar(monkeypatch, p, MonitorDecision("TIGHTEN_STOP", 0.8, "", new_stop=99.0), 100.2, drop)
    assert p.stop == 98.0


@pytest.mark.parametrize("action", ["HOLD", "EXIT", "PARTIAL", "TIGHTEN_STOP"])
def test_trade_closed_during_the_wait_leaves_no_ghost(monkeypatch, action):
    p = make_pos()

    def stopped_out(eng, st):
        p.qty = 0.0
        eng.positions.pop(PAIR)
        eng.store.delete_position(p.id)
    out = run_bar(monkeypatch, p, MonitorDecision(action, 0.8, "", new_stop=99.0), 100.2, stopped_out)
    assert out["rows"] == [] and out["closed"] == []


def test_monitor_exit_and_partial_reach_the_engine(monkeypatch):
    out = run_bar(monkeypatch, make_pos(), MonitorDecision("EXIT", 0.8, "broken"), 100.2)
    assert out["closed"] == [("monitor_exit", 1.0)] and out["rows"] == []
    p = make_pos()
    out = run_bar(monkeypatch, p, MonitorDecision("PARTIAL", 0.8, "", partial_pct=40), 100.2)
    assert out["closed"] == [("partial_monitor", 0.4)]
    assert p.partial_done and out["rows"][0]["qty"] == pytest.approx(0.6)


@pytest.mark.parametrize("text", ["HOLD. Price is close to the stop but structure is intact.",
                                  "I would not exit here, keep holding.", '{"action":"EXIT",', "", None])
def test_only_json_can_act(text):
    assert parse_monitor_decision(text).action == "HOLD"


def test_json_inside_text_still_works():
    assert parse_monitor_decision('Here you go:\n{"action":"EXIT","confidence":0.9}').action == "EXIT"


def test_entry_depth_floors(monkeypatch):
    from test_core import _confirm_df
    monkeypatch.setattr(S, "confirm_min_score", 1)
    monkeypatch.setattr(S, "entry_min_book_depth_usdt", 5000.0)
    monkeypatch.setattr(S, "entry_min_depth_imbalance", 0.15)

    def allow(bid, ask):
        b = OrderBook()
        b.apply({"vs": 1, "bids": {"100": str(bid)}, "asks": {"101": str(ask)}}, snapshot=True)
        return mc.evaluate(_confirm_df(), b, 1).allow
    assert allow(80, 20)            # deep and supportive
    assert not allow(8, 2)          # thin
    assert not allow(50, 50)        # deep but not supportive


# ------------------------------------------------------------ Dec28 monitor follow-ups
def test_low_confidence_reply_is_a_hold(monkeypatch):
    p = make_pos()
    out = run_bar(monkeypatch, p, MonitorDecision("EXIT", S.llm_min_confidence - 0.01, "unsure"), 100.2)
    assert out["closed"] == [] and p.qty == 1.0 and p.monitor_count == 1


def test_partial_is_rounded_to_the_exchange_step(monkeypatch):
    def step(size):
        return lambda eng, st: st.instrument.update(quantity_increment=size)
    out = run_bar(monkeypatch, make_pos(), MonitorDecision("PARTIAL", 0.8, "", partial_pct=45), 100.2, step(0.1))
    assert out["closed"] == [("partial_monitor", pytest.approx(0.4))]
    p = make_pos()
    out = run_bar(monkeypatch, p, MonitorDecision("PARTIAL", 0.8, "", partial_pct=45), 100.2, step(1.0))
    assert out["closed"] == [] and p.partial_done and p.qty == 1.0


def test_giveback_is_reviewed_between_bars_once_per_peak(monkeypatch):
    monkeypatch.setattr(S, "llm_enabled", True)
    monkeypatch.setattr(S, "llm_provider", "browser")
    monkeypatch.setattr(S, "llm_monitor_enabled", True)
    monkeypatch.setattr(S, "llm_monitor_adverse_r", 0.4)
    asked = []

    async def go(tmp):
        from market_data import CandleBuilder
        eng = _engine(tmp)
        st = PairState(PAIR, candles=CandleBuilder(15))
        st.candles.load([dict(time=i * 900_000, open=100, high=101, low=99, close=100, volume=1) for i in range(60)])
        p = make_pos(peak=102.0)
        eng.pairs[PAIR], eng.positions[PAIR] = st, p

        async def ask(*a):
            asked.append(1)
            await asyncio.sleep(0.02)
            return MonitorDecision("HOLD", 0.8, "")
        eng.llm.monitor = ask

        async def tick(price):
            st.ltp = price
            eng._check_givebacks()
            eng._check_givebacks()                       # still waiting: no second ask
            await asyncio.sleep(0.05)
        await tick(101.5)                                # 0.25R back: too little
        assert len(asked) == 0
        await tick(101.0)                                # 0.5R back
        assert len(asked) == 1 and not eng._monitoring
        p.monitor_last_at = 0
        await tick(100.9)                                # same peak: not again
        assert len(asked) == 1
        p.peak = 103.0
        await tick(101.0)                                # new peak given back
        assert len(asked) == 2
        eng.store.close()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        asyncio.run(go(tmp))
