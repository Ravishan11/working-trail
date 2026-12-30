"""Astra_Dec28 - scan bots: no overlap, best picks only, trade manager hand-over."""
from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, os.path.dirname(__file__))

from config import settings as S  # noqa: E402
import scan_desk  # noqa: E402
from market_data import PairState  # noqa: E402
from test_nov25 import _engine  # noqa: E402
from test_nov25_fix3 import make_pos  # noqa: E402


def check(eq, conf, rvol=1.0):
    return {"entry_quality": {"score": eq, "max_score": 7},
            "confirmation": {"score": conf, "max_score": 3, "values": {"relative_volume": rvol}}}


def test_deal_never_overlaps_and_covers_everything():
    coins = [f"C{i}" for i in range(62)]
    hands = scan_desk.deal(coins, 5)
    flat = [c for h in hands for c in h]
    assert sorted(flat) == sorted(coins) and len(set(flat)) == 62
    assert max(map(len, hands)) - min(map(len, hands)) <= 1
    assert [h[0] for h in hands] == coins[:5]           # each bot gets one of the biggest


def test_missing_evidence_scores_zero():
    assert scan_desk.score({}) == 0.0
    assert scan_desk.score(check(7, 3, 9)) == pytest.approx(3.0)


def run_desk(monkeypatch, signals, picks=3, prepare=None, age=0.0):
    """signals: [(pair, check)]. Returns (pairs sent to the entry path, engine log)."""
    monkeypatch.setattr(S, "scan_bots", 5)
    monkeypatch.setattr(S, "scan_picks_per_bar", picks)
    monkeypatch.setattr(S, "scan_collect_sec", 0.05)
    monkeypatch.setattr(S, "account_guard_enabled", False)
    sent, busy = [], []

    async def go(tmp):
        eng = _engine(tmp)
        eng.rate, eng.wallet_inr = 1.0, 1000.0
        for pair, chk in signals:
            st = PairState(pair)
            st.ltp, st.volume_24h, st.signal_check = 10.0, 100.0, chk
            eng.pairs[pair] = st
        eng._assign_scan_bots([p for p, _ in signals])
        if prepare:
            prepare(eng)

        async def enter(st, *a, **k):
            busy.append(1)
            assert len(busy) == 1, "the chat must be asked one at a time"
            await asyncio.sleep(0.01)
            busy.pop()
            sent.append(st.pair)
        eng._try_enter = enter
        for pair, _ in signals:
            await eng._nominate(eng.pairs[pair], 1, 0.1, "ut", "BUY", signal_bar=7)
        if age:
            for c in eng._nominations[7]:
                c["at"] -= age
        await asyncio.sleep(0.3)
        assert not eng._nominations
        logs = [x["msg"] for x in eng.logs]
        view = eng.scan_view()
        eng.store.close()
        return logs, view

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        logs, view = asyncio.run(go(tmp))
    return sent, logs, view


def test_each_bot_sends_only_its_best_and_best_goes_first(monkeypatch):
    # 10 coins, 5 bots: bot 1 owns C0 and C5, bot 2 owns C1 and C6, ...
    q = [1, 2, 3, 4, 5, 7, 1, 1, 1, 1]
    sent, _, view = run_desk(monkeypatch, [(f"B-C{i}_USDT", check(q[i], 1)) for i in range(10)])
    assert sent == ["B-C5_USDT", "B-C4_USDT", "B-C3_USDT"]
    assert view["bots"][0]["last"]["pair"] == "B-C5_USDT" and view["bots"][1]["last"] is None


def test_coin_in_a_trade_cannot_use_up_a_pick(monkeypatch):
    def open_trade(eng):
        eng.positions["B-C0_USDT"] = make_pos(pair="B-C0_USDT", risk_inr=1.0)
    sent, _, view = run_desk(monkeypatch, [(f"B-C{i}_USDT", check(7 - i, 1)) for i in range(6)],
                             picks=5, prepare=open_trade)
    assert "B-C0_USDT" not in sent and "B-C5_USDT" in sent      # same bot, next best is sent
    assert view["bots"][0]["managed"] == 1


def test_stale_pick_is_dropped(monkeypatch):
    sent, logs, _ = run_desk(monkeypatch, [("B-C0_USDT", check(7, 3))], age=9999)
    assert sent == [] and any("pick dropped" in m for m in logs)


def test_scan_bots_off_goes_straight_to_entry(monkeypatch):
    monkeypatch.setattr(S, "scan_bots", 0)
    sent = []

    async def go(tmp):
        eng = _engine(tmp)
        st = PairState("B-C0_USDT")

        async def enter(st, *a, **k):
            sent.append(st.pair)
        eng._try_enter = enter
        await eng._nominate(st, 1, 0.1, "ut", "BUY", signal_bar=7)
        eng.store.close()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        asyncio.run(go(tmp))
    assert sent == ["B-C0_USDT"]


def test_universe_is_the_tradable_part_of_the_top_n(monkeypatch):
    monkeypatch.setattr(S, "pairs", [])
    monkeypatch.setattr(S, "scan_bots", 5)
    monkeypatch.setattr(S, "scan_universe", 20)

    async def go(tmp):
        eng = _engine(tmp)
        eng.rate = 1.0
        names = [f"B-C{i}_USDT" for i in range(30)]
        up = {"ok": True}

        async def active(m): return names

        async def prices():
            if not up["ok"]:
                raise OSError("down")
            return {n: {"v": 1000 - i, "ls": 1} for i, n in enumerate(names)}

        async def keep(ps, *_): return [p for p in ps if p != "B-C3_USDT"]
        eng.client.active_instruments, eng.client.current_prices = active, prices
        eng._liquid_only, eng._affordable_only = keep, keep
        got = await eng.select_universe()
        eng.pairs = {p: PairState(p) for p in got}
        up["ok"] = False                                 # an outage must not swap the list
        with pytest.raises(RuntimeError):
            await eng.select_universe()
        eng.store.close()
        return got
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        got = asyncio.run(go(tmp))
    assert got == [f"B-C{i}_USDT" for i in range(20) if i != 3]


def test_live_order_book_message_reaches_its_coin():
    from market_stream import _parse
    msg = {"event": "depth-snapshot", "data": '{"ts":1,"vs":5,"asks":{"101":"60"},"bids":{"100":"70"},'
                                              '"type":"depth-snapshot","pr":"futures","s":"ETHUSDT"}'}

    async def go(tmp):
        eng = _engine(tmp)
        st = eng.pairs["B-ETH_USDT"] = PairState("B-ETH_USDT")
        channel, data = _parse([msg])
        await eng.on_market_event("depth-snapshot", channel or "", data)
        eng.store.close()
        return st
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        st = asyncio.run(go(tmp))
    assert st.book.best_bid() == 100 and st.book.best_ask() == 101 and st.book.age() < 3
