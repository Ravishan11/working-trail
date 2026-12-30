"""Astra_CNov10 - the LLM trade plan.

The chat replies with a whole plan (stop, target, optional partial take-profit,
breakeven trigger, ATR trail, time stop) and trade_manager manages the trade by
that plan instead of the signal source's own exit rules.
"""
from __future__ import annotations

import asyncio
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, os.path.dirname(__file__))

from config import settings as S  # noqa: E402
import llm_gate  # noqa: E402
import trade_manager as tm  # noqa: E402
from llm_gate import Decision, parse_decision, resolve_plan  # noqa: E402

FEE = 0.075 / 100 * 1.18

PLAN_REPLY = ('{"action":"BUY","confidence":0.82,"stop_loss":98.5,"target":104,'
              '"partial_tp":102,"partial_pct":40,"breakeven_at":101,"trail_atr":1.5,'
              '"max_hold_bars":12,"reason":"htf up, reclaim of ema20"}')


@pytest.fixture(autouse=True)
def _plan_defaults(monkeypatch):
    monkeypatch.setattr(S, "llm_trade_plan", True)
    monkeypatch.setattr(S, "llm_levels_mode", "clamped")
    monkeypatch.setattr(S, "llm_plan_protections", "safety")


# ------------------------------------------------------------------ parsing
def test_parse_reads_the_whole_plan():
    d = parse_decision(PLAN_REPLY, price=100.0)
    assert d.action == "BUY" and d.stop == 98.5 and d.target == 104.0
    assert d.partial_tp == 102.0 and d.partial_pct == 40.0
    assert d.breakeven_at == 101.0 and d.trail_atr == 1.5 and d.max_hold_bars == 12
    plan = d.plan(100.0)
    assert plan["ref"] == 100.0 and plan["partial_tp"] == 102.0


def test_parse_plan_aliases_and_missing_fields():
    d = parse_decision('{"action":"SELL","confidence":0.8,"sl":101.5,"tp":97,'
                       '"tp1":99,"be_at":100.5}', price=100.0)
    assert d.partial_tp == 99.0 and d.breakeven_at == 100.5
    assert d.trail_atr == 0.0 and d.max_hold_bars == 0 and d.partial_pct == 0.0


def test_hold_and_broken_geometry_carry_no_plan():
    hold = parse_decision('{"action":"HOLD","confidence":0.6,"stop_loss":0,"target":0,'
                          '"partial_tp":5,"trail_atr":2}', price=100.0)
    assert hold.action == "HOLD" and hold.partial_tp == 0 and hold.trail_atr == 0
    # BUY with the stop ABOVE price: levels dropped, so the plan hanging off them too.
    bad = parse_decision('{"action":"BUY","confidence":0.9,"stop_loss":103,"target":105,'
                         '"partial_tp":104,"breakeven_at":103.5}', price=100.0)
    assert not bad.has_levels and bad.partial_tp == 0 and bad.breakeven_at == 0


# ------------------------------------------------------------------ guardrails
def test_resolve_plan_turns_prices_into_distances():
    d = parse_decision(PLAN_REPLY, price=100.0)
    status, plan, note = resolve_plan(1, 100.0, 100.0, d.plan(100.0), FEE)
    assert status == "ok"
    # clamped mode: the model's 1.5 may be widened past the fee floor, never narrowed
    assert 1.5 <= plan.stop_dist < 1.7
    assert plan.target_dist == pytest.approx(4.0)
    assert plan.partial_dist == pytest.approx(2.0) and plan.partial_frac == pytest.approx(0.4)
    assert plan.be_dist == pytest.approx(1.0)
    assert plan.trail_atr == 1.5 and plan.max_hold_bars == 12


def test_resolve_plan_drops_bad_optional_steps_but_keeps_the_trade(monkeypatch):
    monkeypatch.setattr(S, "llm_plan_max_hold_bars", 20)
    levels = {"stop": 98.5, "target": 104, "ref": 100.0,
              "partial_tp": 105,          # beyond the target
              "breakeven_at": 100.1,      # inside the fee buffer
              "trail_atr": 9.0,           # above the band
              "max_hold_bars": 500}       # above the cap
    status, plan, note = resolve_plan(1, 100.0, 100.0, levels, FEE)
    assert status == "ok"
    assert plan.partial_dist == 0 and plan.be_dist == 0
    assert plan.trail_atr == S.llm_plan_trail_atr_max
    assert plan.max_hold_bars == 20
    assert "partial_tp dropped" in note and "breakeven_at dropped" in note


def test_resolve_plan_partial_share_rules():
    base = {"stop": 98.5, "target": 104, "ref": 100.0, "partial_tp": 102}
    _, p, _ = resolve_plan(1, 100.0, 100.0, {**base, "partial_pct": 0}, FEE)
    assert p.partial_frac == pytest.approx(S.llm_plan_default_partial_pct / 100)
    _, p, _ = resolve_plan(1, 100.0, 100.0, {**base, "partial_pct": 0.3}, FEE)
    assert p.partial_frac == pytest.approx(0.3)           # fraction read as 30%
    _, p, note = resolve_plan(1, 100.0, 100.0, {**base, "partial_pct": 99}, FEE)
    assert p.partial_frac == pytest.approx(S.llm_plan_partial_max_pct / 100)
    assert "clamped" in note


def test_resolve_plan_bad_stop_target_still_falls_back():
    status, plan, _ = resolve_plan(1, 100.0, 100.0,
                                   {"stop": 101, "target": 104, "ref": 100.0}, FEE)
    assert status == "fallback" and plan is None


def test_plan_limits_mirror_the_guardrails():
    lim = llm_gate.plan_limits(100.0, FEE)
    assert lim["min_stop_distance"] == pytest.approx(100 * S.min_stop_pct / 100)
    assert lim["max_stop_distance"] == pytest.approx(100 * S.max_stop_pct / 100)
    assert lim["max_target_distance"] == pytest.approx(100 * S.llm_max_target_pct / 100)
    assert lim["min_target_distance"] == pytest.approx(100 * S.min_reward_fee_mult * 2 * FEE, abs=1e-2)


# ------------------------------------------------------------------ prompt
def test_prompt_asks_for_the_plan(monkeypatch):
    monkeypatch.setattr(S, "llm_mode", "decide")
    prompt = llm_gate.build_prompt("B-BTC_USDT", "BUY", {"price": 100.0})
    for k in ("partial_tp", "partial_pct", "breakeven_at", "trail_atr", "max_hold_bars"):
        assert f'"{k}":' in prompt
    assert "Your plan IS the exit logic" in prompt
    assert "snapshot.limits" in prompt


def test_prompt_without_plan_is_the_short_contract(monkeypatch):
    monkeypatch.setattr(S, "llm_mode", "decide")
    monkeypatch.setattr(S, "llm_trade_plan", False)
    prompt = llm_gate.build_prompt("B-BTC_USDT", "BUY", {"price": 100.0})
    assert '"stop_loss":' in prompt and '"partial_tp":' not in prompt


def test_prompt_wording_follows_protections_setting(monkeypatch):
    monkeypatch.setattr(S, "llm_mode", "decide")
    monkeypatch.setattr(S, "llm_plan_protections", "all")
    assert "profit lock" in llm_gate.build_prompt("X", "BUY", {})
    monkeypatch.setattr(S, "llm_plan_protections", "none")
    assert "and nothing else," in llm_gate.build_prompt("X", "BUY", {})


# ------------------------------------------------------------------ trade manager
def _pos(**kw) -> tm.Position:
    base = dict(pair="B-BTC_USDT", side=1, entry=100.0, qty=1.0, stop=98.5, tp1=104.0,
                atr=0.5, leverage=5, margin_inr=20.0, liq_price=80.0, risk_inr=1.5,
                rate_at_entry=1.0, fee_rate=FEE, mode="llm", be_trigger=101.0,
                partial_tp=102.0, partial_frac=0.4, trail_atr_mult=1.5, max_hold_bars=12)
    base.update(kw)
    return tm.Position(**base)


def test_plan_exit_order_long():
    p = _pos()
    assert tm._exit_checks(p, 100.5) is None
    assert tm._exit_checks(p, 101.0) == "breakeven"
    p.be_done = True
    assert tm._exit_checks(p, 102.0) == "tp1"            # the partial
    p.partial_done = True
    assert tm._exit_checks(p, 104.0) == "target"
    assert tm._exit_checks(p, 98.4) == "breakeven_stop"  # be_done, stop not moved in this unit test


def test_plan_exit_order_short_and_plain_stop():
    p = _pos(side=-1, stop=101.5, tp1=96.0, be_trigger=99.0, partial_tp=98.0, liq_price=120.0)
    assert tm._exit_checks(p, 101.6) == "stop_loss"
    assert tm._exit_checks(p, 99.0) == "breakeven"
    assert tm._exit_checks(p, 95.9) == "target"


def test_plan_time_stop():
    p = _pos(opened_at=time.time() - 13 * S.timeframe_min * 60)
    assert tm._exit_checks(p, 100.2) == "time_stop"
    assert tm._exit_checks(_pos(max_hold_bars=0, opened_at=0), 100.2) is None


def test_plan_trail_waits_for_proof_then_ratchets():
    p = _pos()
    p.peak = 103.0
    assert tm.update_plan_trail(p, 0.5) is False and p.stop == 98.5   # not proved yet
    tm.on_partial_filled(p)
    assert p.partial_done and p.trail_active
    assert tm.update_plan_trail(p, 0.5) is True
    assert p.stop == pytest.approx(103.0 - 1.5 * 0.5)
    p.peak = 102.0                                                    # never loosens
    assert tm.update_plan_trail(p, 0.5) is False
    assert tm._exit_checks(p, p.stop - 0.01) == "trailing_stop"


def test_plan_without_steps_trails_from_entry():
    p = _pos(be_trigger=0.0, partial_tp=0.0, partial_frac=0.0)
    p.peak = 101.0
    assert tm.update_plan_trail(p, 0.5) is True
    assert p.stop == pytest.approx(101.0 - 0.75)


def test_protections_follow_the_setting(monkeypatch):
    p = _pos()
    other = _pos(mode="pine")
    monkeypatch.setattr(S, "llm_plan_protections", "safety")
    assert tm.protection_on(p, "dollar_stop")
    assert not tm.protection_on(p, "profit_lock")
    assert not tm.protection_on(p, "loss_cap") and not tm.protection_on(p, "early_cut")
    assert all(tm.protection_on(other, n) for n in ("dollar_stop", "profit_lock", "loss_cap", "early_cut"))
    monkeypatch.setattr(S, "llm_plan_protections", "none")
    assert not tm.protection_on(p, "dollar_stop")
    monkeypatch.setattr(S, "llm_plan_protections", "all")
    assert tm.protection_on(p, "profit_lock") and tm.protection_on(p, "early_cut")


def test_profit_lock_does_not_move_a_planned_stop(monkeypatch):
    monkeypatch.setattr(S, "profit_lock_enabled", True)
    monkeypatch.setattr(S, "llm_plan_protections", "safety")
    p = _pos(be_trigger=0.0, partial_tp=0.0, partial_frac=0.0, trail_atr_mult=0.0)
    p.peak = 103.9
    assert tm.update_profit_lock(p) is False and not p.lock_active and p.stop == 98.5


def test_old_positions_load_without_plan_fields():
    d = _pos(mode="pine").to_dict()
    for k in ("partial_tp", "partial_frac", "partial_done", "trail_atr_mult",
              "trail_active", "max_hold_bars", "trigger_source", "plan_note"):
        d.pop(k)
    p = tm.Position.from_dict(d)
    assert p.mode == "pine" and p.partial_tp == 0 and p.max_hold_bars == 0


# ------------------------------------------------------------------ engine
def _plan_decision() -> Decision:
    return parse_decision(PLAN_REPLY, price=100.0)


def test_engine_opens_on_the_llm_plan(monkeypatch):
    from test_llm_gate import _engine_with
    monkeypatch.setattr(S, "llm_mode", "decide")
    eng, st = _engine_with(_plan_decision(), monkeypatch)
    asyncio.run(eng._try_enter(st, -1, 0.5, "ut", "SELL"))     # model reverses it to BUY
    pos = eng.positions[st.pair]
    assert pos.mode == "llm" and pos.side == 1 and pos.trigger_source == "ut"
    f = pos.entry
    assert f - 1.75 < pos.stop <= f - 1.5 + 0.1     # model stop, fee floor may widen it
    assert pos.tp1 == pytest.approx(f + 4.0, abs=0.11)
    assert pos.partial_tp == pytest.approx(f + 2.0, abs=0.11) and pos.partial_frac == pytest.approx(0.4)
    assert pos.be_trigger == pytest.approx(f + 1.0, abs=0.11)
    assert pos.trail_atr_mult == 1.5 and pos.max_hold_bars == 12
    assert any("LLM PLAN" in l["msg"] for l in eng.logs)
    eng.store.close()


def test_engine_partial_then_breakeven_then_target(monkeypatch):
    from test_llm_gate import _engine_with
    monkeypatch.setattr(S, "llm_mode", "decide")
    monkeypatch.setattr(S, "latency_sim_ms", 0, raising=False)
    eng, st = _engine_with(_plan_decision(), monkeypatch)
    asyncio.run(eng._try_enter(st, 1, 0.5, "pine", "BUY"))
    pos = eng.positions[st.pair]
    q0 = pos.qty

    asyncio.run(eng._handle_exit(pos, "breakeven"))
    assert pos.be_done and pos.stop > pos.entry and pos.trail_active

    asyncio.run(eng._handle_exit(pos, "tp1"))
    assert st.pair in eng.positions and pos.partial_done
    assert pos.qty == pytest.approx(q0 * 0.6, rel=0.02)

    asyncio.run(eng._handle_exit(pos, "target"))
    assert st.pair not in eng.positions
    assert eng.store.trades(5)[0]["reason"] == "target"
    eng.store.close()


def test_engine_plan_off_keeps_the_old_behaviour(monkeypatch):
    from test_llm_gate import _engine_with
    monkeypatch.setattr(S, "llm_mode", "decide")
    monkeypatch.setattr(S, "llm_trade_plan", False)
    eng, st = _engine_with(_plan_decision(), monkeypatch)
    asyncio.run(eng._try_enter(st, 1, 0.5, "pine", "BUY"))
    pos = eng.positions[st.pair]
    assert pos.mode == "pine" and pos.partial_tp == 0 and pos.trail_atr_mult == 0
    eng.store.close()


def test_engine_plan_ignored_in_local_levels_mode(monkeypatch):
    from test_llm_gate import _engine_with
    monkeypatch.setattr(S, "llm_mode", "decide")
    monkeypatch.setattr(S, "llm_levels_mode", "local")
    eng, st = _engine_with(_plan_decision(), monkeypatch)
    asyncio.run(eng._try_enter(st, 1, 0.5, "pine", "BUY"))
    assert eng.positions[st.pair].mode == "pine"
    eng.store.close()
