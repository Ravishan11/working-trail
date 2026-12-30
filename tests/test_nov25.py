"""Astra_Nov25 - daily-count reset, breakeven step, ChatGPT sizing.

The breakeven tests replay the real Nov24 SOL short that peaked at +$0.088 (just
under the lock's +$0.092 arming point) and then rode to the -$0.30 dollar stop.
"""
from __future__ import annotations

import os
import sqlite3
import sys
import tempfile
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, os.path.dirname(__file__))

from config import settings as S  # noqa: E402
import account_guard as ag  # noqa: E402
import llm_gate  # noqa: E402
import risk_manager as rm  # noqa: E402
import trade_manager as tm  # noqa: E402
from conftest import CAL_1000  # noqa: E402

FEE = 0.05 / 100 * 1.18
CAL_100 = {attr: v / 10 for attr, (_env, v) in CAL_1000.items()}


@pytest.fixture
def wallet100(monkeypatch):
    """The shipped $100 calibration (the suite default is the $1,000 one)."""
    for attr, v in CAL_100.items():
        monkeypatch.setattr(S, attr, v)
    monkeypatch.setattr(S, "llm_plan_protections", "lock")
    monkeypatch.setattr(S, "early_loss_guard_enabled", False)


def sol_short(qty=0.94, size_mult=1.0, mode="llm"):
    """The Nov24 SOL short: entry 69.30, entry fee already paid."""
    entry = 69.30
    p = tm.Position(pair="B-SOL_USDT", side=-1, entry=entry, qty=qty, stop=70.40, tp1=67.0,
                    atr=0.4, leverage=5, margin_inr=entry * qty / 5, liq_price=82.0,
                    risk_inr=1.0 * size_mult, rate_at_entry=1.0, fee_rate=FEE, mode=mode)
    p.initial_qty, p.initial_stop, p.peak, p.size_mult = qty, 70.40, entry, size_mult
    p.realized_inr = -entry * qty * FEE
    p.opened_at = time.time() - 3600
    return p


def ride(p, prices):
    acts = []
    for px in prices:
        a = tm.check_tick(p, px, px)
        acts.append(a)
        if a and a != "lock_moved":
            break
    return acts


PEAK_088 = [69.25, 69.20, 69.15]                 # best net ~ +0.06: above $0.05, below lock arm
REVERSAL = [69.20, 69.25, 69.33, 69.45, 69.56, 69.70]


# ------------------------------------------------------------ 2. breakeven step
def test_off_still_hits_the_dollar_stop_when_disabled(wallet100, monkeypatch):
    """Reproduce the Nov24 near-miss only when the step is deliberately turned off."""
    monkeypatch.setattr(S, "breakeven_step_enabled", False)
    # Keep the old arming point so the near-miss still lands between +0.05 and lock-arm.
    monkeypatch.setattr(S, "profit_lock_min", 0.08)
    monkeypatch.setattr(S, "profit_lock_arm_buffer", 0.012)
    p = sol_short()
    acts = ride(p, PEAK_088 + REVERSAL)
    assert 0.05 < p.max_pnl < S.profit_lock_min + S.profit_lock_arm_buffer   # the near-miss
    assert acts[-1] == "stop_loss_net"


def test_on_the_same_trade_exits_near_breakeven(wallet100, monkeypatch):
    monkeypatch.setattr(S, "breakeven_step_enabled", True)
    p = sol_short()
    acts = ride(p, PEAK_088 + REVERSAL)
    assert "lock_moved" in acts                                     # armed -> saved
    assert p.net_be_active and not p.lock_active
    assert tm.net_profit_at(p, p.stop) == pytest.approx(0.0, abs=1e-6)
    assert acts[-1] == "breakeven_net_stop"
    exit_px = REVERSAL[len(acts) - len(PEAK_088) - 1]
    assert tm.net_profit_at(p, exit_px) > -0.05                     # vs -0.30 before


def test_does_not_arm_below_the_trigger(wallet100, monkeypatch):
    monkeypatch.setattr(S, "breakeven_step_enabled", True)
    p = sol_short()
    ride(p, [69.25, 69.22])                                         # best ~ +0.01
    assert not p.net_be_active
    assert p.stop == pytest.approx(tm.dollar_stop_price(p))         # only the -$0.30 dollar stop moved it


def test_profit_lock_takes_over_and_names_the_exit(wallet100, monkeypatch):
    monkeypatch.setattr(S, "breakeven_step_enabled", True)
    p = sol_short()
    acts = ride(p, [69.15, 69.05, 68.95, 69.10])
    assert p.lock_active and acts[-1] == "profit_lock_stop"
    assert tm.net_profit_at(p, p.stop) >= S.profit_lock_min - 1e-6


def test_stop_only_tightens(wallet100, monkeypatch):
    monkeypatch.setattr(S, "breakeven_step_enabled", True)
    p = sol_short()
    p.stop = 69.10                                                  # already better than breakeven
    ride(p, PEAK_088)
    assert p.stop == 69.10 and not p.net_be_active


def test_breakeven_is_part_of_lock_not_safety(wallet100, monkeypatch):
    monkeypatch.setattr(S, "breakeven_step_enabled", True)
    monkeypatch.setattr(S, "llm_plan_protections", "safety")
    p = sol_short()
    ride(p, PEAK_088)
    assert not p.net_be_active
    monkeypatch.setattr(S, "llm_plan_protections", "lock")
    assert tm.protection_on(sol_short(), "breakeven")


def test_breakeven_validation():
    from config import Settings
    s = Settings()
    s.breakeven_step_enabled = True
    s.breakeven_trigger_net, s.breakeven_lock_net = 0.05, 0.05
    with pytest.raises(ValueError, match="exit on the tick it arms"):
        s.validate()
    s.breakeven_lock_net, s.breakeven_trigger_net = 0.0, 0.0
    with pytest.raises(ValueError, match="BREAKEVEN_TRIGGER_NET"):
        s.validate()


# ------------------------------------------------------------ 3. size scaling
@pytest.mark.parametrize("be", [False, True])
@pytest.mark.parametrize("path", [PEAK_088 + REVERSAL, [69.15, 69.05, 68.95, 69.10],
                                  [69.40, 69.50, 69.60, 69.70]])
def test_a_2x_trade_exits_at_the_same_prices_as_a_1x_trade(wallet100, monkeypatch, be, path):
    monkeypatch.setattr(S, "breakeven_step_enabled", be)

    def trace(mult):
        p = sol_short(qty=0.94 * mult, size_mult=mult)
        out = []
        for px in path:
            a = tm.check_tick(p, px, px)
            out.append((a, round(p.stop, 9), p.lock_active, p.net_be_active))
            if a and a != "lock_moved":
                break
        return out, p

    one, p1 = trace(1.0)
    two, p2 = trace(2.0)
    assert one == two
    assert p2.realized_inr == pytest.approx(2 * p1.realized_inr)


def test_usd_defaults_to_one():
    p = sol_short()
    p.size_mult = 0
    assert tm.usd(p, 0.30) == 0.30
    p.size_mult = 1.5
    assert tm.usd(p, 0.30) == pytest.approx(0.45)


INST = {"taker_fee": 0.05, "max_leverage_long": 20, "max_leverage_short": 20,
        "price_increment": 0.01, "quantity_increment": 0.001, "min_quantity": 0.001}


def _size(**kw):
    base = dict(equity_inr=100.0, free_margin_inr=100.0, entry=69.3, atr_value=0.4, side=-1,
                inst=INST, rate=1.0, stop_dist=0.7)
    base.update(kw)
    return rm.size_position(**base)


def test_size_mult_scales_risk_and_is_clamped(wallet100):
    one, two = _size(), _size(size_mult=2.0)
    assert two.qty == pytest.approx(2 * one.qty, rel=0.01)
    assert _size(size_mult=9.0).qty == pytest.approx(two.qty, rel=0.01)      # clamped to 2.0
    assert _size(size_mult=0.1).qty == pytest.approx(0.5 * one.qty, rel=0.02)


def test_leverage_preference_is_capped(wallet100, monkeypatch):
    assert _size().leverage == S.leverage
    assert _size(leverage_pref=3).leverage == 3
    assert _size(leverage_pref=50).leverage <= S.llm_max_leverage
    # Even if LLM_MAX_LEVERAGE allowed 30x, a 3% stop keeps liquidation-safety in charge.
    monkeypatch.setattr(S, "llm_max_leverage", 30)
    wide = _size(leverage_pref=30, stop_dist=69.3 * 0.03)
    assert wide.ok and wide.leverage < 30
    assert wide.liq_price > wide.stop                              # short: liquidation beyond the stop


def test_margin_limits_a_big_size(wallet100):
    tight = _size(size_mult=2.0, free_margin_inr=10.0)
    assert tight.ok and tight.qty < _size(size_mult=2.0).qty


# ------------------------------------------------------------ ChatGPT reply + prompt
def test_reply_carries_size_and_leverage():
    d = llm_gate.parse_decision('{"action":"SELL","confidence":0.8,"stop_loss":70,"target":67,'
                                '"size_mult":1.6,"lev":8,"reason":"r"}', 69.3)
    assert (d.size_mult, d.leverage) == (1.6, 8.0)
    plan = d.plan(69.3)
    assert plan["size_mult"] == 1.6 and plan["leverage"] == 8.0 and plan["confidence"] == 0.8
    hold = llm_gate.parse_decision('{"action":"HOLD","confidence":0.3,"size_mult":2}', 69.3)
    assert hold.size_mult == 0.0


def test_prompt_asks_for_sizing_unless_off(monkeypatch):
    snap = {"price": 69.3, "atr": 0.4}
    for mode, present in (("record", True), ("apply", True), ("off", False)):
        monkeypatch.setattr(S, "llm_sizing", mode)
        text = llm_gate.build_decide_prompt("B-SOL_USDT", snap)
        assert ('"margin":number' in text) is present
        assert ("Position = margin x leverage" in text) is present


# ------------------------------------------------------------ engine sizing record
def _engine(tmp):
    from engine import Engine
    from storage import Store

    class Client:
        async def open(self): ...
        async def close(self): ...
    return Engine(client=Client(), store=Store(os.path.join(tmp, "t.db")))


def _kw():
    return dict(equity_inr=100.0, free_margin_inr=100.0, entry=69.3, atr_value=0.4, side=-1,
                inst=INST, rate=1.0, stop_dist=0.7, risk_scale=1.0)


def test_suggestion_is_clamped_and_noted(wallet100, monkeypatch):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        eng = _engine(tmp)
        s = eng._sizing_suggestion({"size_mult": 3.5, "leverage": 25})
        assert s["mult"] == 2.0 and s["lev"] == S.llm_max_leverage and len(s["notes"]) == 2
        assert eng._sizing_suggestion({"size_mult": 0, "leverage": 0}) is None
        assert eng._sizing_suggestion(None) is None
        monkeypatch.setattr(S, "llm_sizing", "off")
        assert eng._sizing_suggestion({"size_mult": 1.5}) is None
        eng.store.close()


def test_record_mode_trades_normal_size_and_remembers_chatgpts(wallet100, monkeypatch):
    monkeypatch.setattr(S, "llm_sizing", "record")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        eng = _engine(tmp)
        kw = _kw()
        sz = rm.size_position(**kw)
        sugg = eng._sizing_suggestion({"size_mult": 1.5, "leverage": 8})
        out = eng._sizing_record(kw, 0.0, sz, sugg)
        assert out["size_mult"] == 1.0
        rec = out["record"]
        assert rec["qty_normal"] == pytest.approx(sz.qty)
        assert rec["qty_llm"] == pytest.approx(1.5 * sz.qty, rel=0.02)
        assert "recorded only" in out["log"]
        eng.store.close()


def test_apply_mode_scales_the_position(wallet100, monkeypatch):
    monkeypatch.setattr(S, "llm_sizing", "apply")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        eng = _engine(tmp)
        sugg = eng._sizing_suggestion({"size_mult": 2.0, "leverage": 8})
        kw = {**_kw(), "size_mult": sugg["mult"], "leverage_pref": sugg["lev"]}
        sz = rm.size_position(**kw)
        out = eng._sizing_record(kw, 0.0, sz, sugg)
        assert out["size_mult"] == pytest.approx(2.0, rel=0.02)
        assert out["record"]["qty_llm"] == sz.qty and "applied" in out["log"]
        eng.store.close()


def test_close_record_reports_both_sizes():
    from engine import Engine
    p = sol_short()
    p.realized_inr, p.confidence = 0.09, 0.8
    p.llm_size = {"mult": 1.5, "lev": 8, "qty_normal": 0.94, "qty_llm": 1.41}
    out = Engine._sizing_outcome(p)
    assert out["pnl_normal_inr"] == pytest.approx(0.09)
    assert out["pnl_llm_inr"] == pytest.approx(0.135)
    assert out["confidence"] == 0.8 and out["llm_size_mult"] == 1.5
    p.llm_size = {}
    assert Engine._sizing_outcome(p)["pnl_llm_inr"] is None


def test_confidence_scorecard_buckets():
    from engine import Engine
    trades = [{"confidence": 0.5, "pnl_inr": -0.3, "pnl_normal_inr": -0.3, "pnl_llm_inr": -0.15},
              {"confidence": 0.8, "pnl_inr": 0.1, "pnl_normal_inr": 0.1, "pnl_llm_inr": 0.2},
              {"confidence": 0.82, "pnl_inr": 0.08, "pnl_normal_inr": 0.08, "pnl_llm_inr": None},
              {"confidence": None, "pnl_inr": 5.0}]
    c = Engine.confidence_record(trades)
    rows = {r["bucket"]: r for r in c["rows"]}
    assert rows["under 0.55"]["n"] == 1 and rows["0.70-0.85"]["n"] == 2
    assert rows["0.70-0.85"]["win_rate"] == 100
    assert rows["0.70-0.85"]["llm"] == pytest.approx(0.28)        # missing llm -> normal
    assert c["n"] == 3 and c["normal"] == pytest.approx(-0.12) and c["llm"] == pytest.approx(0.13)


# ------------------------------------------------------------ 1. daily count reset
def _closed(n, now):
    return [{"pair": f"B-P{i}_USDT", "side": "SHORT", "pnl_inr": 0.08, "closed_at": now - 60 * (i + 1),
             "reason": "profit_lock_stop"} for i in range(n)]


def test_daily_count_restarts_from_the_reset(monkeypatch):
    monkeypatch.setattr(S, "max_trades_per_day", 6)
    monkeypatch.setattr(S, "global_cooldown_min", 0)
    monkeypatch.setattr(S, "pair_cooldown_min", 0)
    now = time.time()
    trades = _closed(8, now)
    kv = {}
    get, put = (lambda k, d=None: kv.get(k, d)), (lambda k, v: kv.__setitem__(k, v))
    if any(time.localtime(t["closed_at"]).tm_yday != time.localtime(now).tm_yday for t in trades):
        pytest.skip("too close to midnight for a same-day fixture")
    assert ag.closes_today(trades, now, get) == 8
    assert "cap 6" in (ag.entry_blocker(trades, "B-X_USDT", -1, now, get, put) or "")
    kv["daily_count_reset_at"] = now - 1
    assert ag.closes_today(trades, now, get) == 0
    assert ag.entry_blocker(trades, "B-X_USDT", -1, now, get, put) is None
    later = [{**_closed(1, now + 120)[0], "closed_at": now + 30}] + trades
    assert ag.closes_today(later, now + 60, get) == 1


def test_engine_reset_variants(monkeypatch):
    monkeypatch.setattr(S, "account_guard_enabled", True)
    monkeypatch.setattr(S, "max_trades_per_day", 6)
    monkeypatch.setattr(S, "streak_pause_losses", 99)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        eng = _engine(tmp)
        now = time.time()
        if time.localtime(now - 600).tm_yday != time.localtime(now).tm_yday:
            pytest.skip("too close to midnight")
        for i, t in enumerate(_closed(8, now)):
            eng.store.add_trade({"position_id": f"x{i}", "pair": t["pair"], "side": "SHORT", "entry": 1,
                                 "exit": 1, "qty": 1, "pnl_inr": 0.08, "fees_inr": 0, "funding_inr": 0,
                                 "r_multiple": 0.08, "reason": "profit_lock_stop",
                                 "opened_at": t["closed_at"] - 60, "closed_at": t["closed_at"]})
        plain = eng.reset_cooldowns()
        assert "8 trades closed today" in plain["still_blocked"]
        both = eng.reset_cooldowns(include_daily=True)
        assert both["ok"] and both["still_blocked"] == ""
        assert eng.store.get("daily_count_reset_at") == both["reset_at"]
        eng.store.close()


def test_reset_all_endpoint_and_button():
    import json
    from pathlib import Path
    from dashboard.server import create_app
    from test_nov24 import _asgi_post

    class Eng:
        subscribers = set()
        called = []

        def reset_cooldowns(self, include_daily=False):
            self.called.append(include_daily)
            return {"ok": True, "still_blocked": ""}

    eng = Eng()
    app = create_app(eng)
    assert _asgi_post(app, "/api/cooldowns/reset_all", {}) == 403
    assert _asgi_post(app, "/api/cooldowns/reset_all", {"X-Astra-Dashboard": "1"}) == 200
    assert _asgi_post(app, "/api/cooldowns/reset", {"X-Astra-Dashboard": "1"}) == 200
    assert eng.called == [True, False]
    html = (Path(__file__).resolve().parent.parent / "dashboard" / "static" / "index.html").read_text(encoding="utf-8")
    assert "cdResetAllBtn" in html and "/api/cooldowns/reset_all" in html and "confHtml" in html
    json.dumps({})


# ------------------------------------------------------------ storage upgrade
def test_old_database_gets_the_new_columns():
    from storage import Store
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        path = os.path.join(tmp, "old.db")
        db = sqlite3.connect(path)
        db.execute("CREATE TABLE trades (id INTEGER PRIMARY KEY AUTOINCREMENT, position_id TEXT, pair TEXT,"
                   " side TEXT, entry REAL, exit REAL, qty REAL, pnl_inr REAL, fees_inr REAL, funding_inr REAL,"
                   " r_multiple REAL, reason TEXT, opened_at REAL, closed_at REAL)")
        db.commit()
        db.close()
        st = Store(path)
        st.add_trade({"position_id": "a", "pair": "B-SOL_USDT", "side": "SHORT", "pnl_inr": 0.09,
                      "closed_at": time.time(), "confidence": 0.8, "pnl_llm_inr": 0.135})
        row = st.all_trades()[0]
        assert row["confidence"] == 0.8 and row["pnl_llm_inr"] == 0.135
        st.close()


@pytest.mark.real_defaults
def test_shipped_nov25_defaults():
    from config import Settings
    s = Settings()
    s.validate()
    assert s.llm_sizing == "record" and s.breakeven_step_enabled is True
    assert (s.breakeven_trigger_net, s.breakeven_lock_net) == (0.05, 0.0)
    assert s.profit_lock_min == 0.06 and s.profit_lock_arm_buffer == 0.008
    assert (s.llm_size_min_mult, s.llm_size_max_mult, s.llm_max_leverage) == (0.5, 2.0, 10)


# ------------------------------------------------------------ wallet-scaled protections
def test_wallet_scale_is_equity_over_the_reference(monkeypatch):
    from engine import Engine
    monkeypatch.setattr(S, "protection_ref_wallet", 100.0)
    assert Engine._wallet_scale(100.0) == 1.0
    assert Engine._wallet_scale(250.0) == 2.5
    assert Engine._wallet_scale(63.0) == 0.63
    monkeypatch.setattr(S, "protection_ref_wallet", 0.0)
    assert Engine._wallet_scale(250.0) == 1.0                      # 0 = scaling off


def test_usd_combines_size_and_wallet():
    p = sol_short()
    p.size_mult, p.wallet_scale = 2.0, 2.5
    assert tm.usd(p, 0.30) == pytest.approx(1.50)


@pytest.mark.parametrize("wallet", [63.0, 100.0, 250.0])
@pytest.mark.parametrize("path", [PEAK_088 + REVERSAL, [69.15, 69.05, 68.95, 69.10]])
def test_any_real_wallet_makes_the_same_decisions_as_the_100_reference(wallet100, monkeypatch, wallet, path):
    """1R is 1% of the real wallet, so the position scales with it; the protections
    scale by the same factor, so every exit happens at the same price."""
    monkeypatch.setattr(S, "breakeven_step_enabled", True)
    scale = wallet / 100.0

    def trace(k):
        p = sol_short(qty=0.94 * k)
        p.wallet_scale = k
        out = []
        for px in path:
            a = tm.check_tick(p, px, px)
            out.append((a, round(p.stop, 9)))
            if a and a != "lock_moved":
                break
        return out

    assert trace(scale) == trace(1.0)


def test_unscaled_protections_would_misfire_on_a_bigger_wallet(wallet100):
    """Why scaling matters: a $250 wallet's normal trade is 2.5x bigger, and with the
    unscaled -$0.30 stop it is stopped out by a move a 1x trade shrugs off."""
    big = sol_short(qty=0.94 * 2.5)                 # wallet_scale left at 1.0 = no scaling
    one = sol_short()
    path = [69.33, 69.38, 69.40]
    assert ride(big, path)[-1] == "stop_loss_net"
    assert "stop_loss_net" not in ride(one, path)


# ------------------------------------------------------------ margin-terms sizing
def test_margin_and_leverage_convert_to_a_size_multiple(wallet100, monkeypatch):
    monkeypatch.setattr(S, "llm_sizing", "record")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        eng = _engine(tmp)
        # normal trade: 1.4 SOL at 69.30 = $97.02 position
        s = eng._sizing_suggestion({"margin": 10, "leverage": 8}, price=69.3, qty_normal=1.4)
        assert s["raw_mult"] == pytest.approx(80 / 97.02, rel=1e-3)   # $10 x 8 = $80
        assert s["mult"] == pytest.approx(80 / 97.02, rel=1e-3) and s["lev"] == 8
        assert "$10.00 margin x 8x = $80.00 position" in s["notes"][0].replace("₹", "$")
        big = eng._sizing_suggestion({"margin": 40, "leverage": 10}, price=69.3, qty_normal=1.4)
        assert big["mult"] == S.llm_size_max_mult                     # $400 position capped at 2x
        nolev = eng._sizing_suggestion({"margin": 20}, price=69.3, qty_normal=1.4)
        assert nolev["raw_mult"] == pytest.approx(20 * S.leverage / 97.02, rel=1e-3)
        eng.store.close()


def test_reply_and_prompt_use_margin_and_the_real_wallet(monkeypatch):
    monkeypatch.setattr(S, "llm_sizing", "record")
    d = llm_gate.parse_decision('{"action":"SELL","confidence":0.8,"stop_loss":70,"target":67,'
                                '"margin":10,"leverage":8,"reason":"r"}', 69.3)
    assert d.margin == 10 and d.plan(69.3)["margin"] == 10
    text = llm_gate.build_decide_prompt("B-SOL_USDT", {"price": 69.3, "atr": 0.4,
                                                       "wallet": {"equity": 97.5, "free_margin": 71.2}})
    assert "equity 97.50 USDT, free margin 71.20 USDT" in text
    assert "(0.97 USDT)" in text                                   # 1% of the real wallet


def test_position_card_shows_margin_times_leverage():
    from pathlib import Path
    html = (Path(__file__).resolve().parent.parent / "dashboard" / "static" / "index.html").read_text(encoding="utf-8")
    assert "p.notional" in html and "net_at_stop" in html and "wallet_scale" in html


@pytest.mark.real_defaults
def test_shipped_reference_wallet():
    from config import Settings
    assert Settings().protection_ref_wallet == 100.0


# ------------------------------------------------------------ Nov25_fix: monitor + dynamic levels
def test_structure_stop_tightens_only_in_favour(wallet100, monkeypatch):
    monkeypatch.setattr(S, "dynamic_structure_stop", True)
    monkeypatch.setattr(S, "dynamic_structure_min_r", 0.3)
    p = sol_short()
    # Price has moved in favour (peak below entry for a short)
    p.peak = 68.80
    old = p.stop
    # swing_hi below current stop -> candidate is tighter
    assert tm.apply_structure_stop(p, swing_hi=69.50, swing_lo=68.50, atr=0.4)
    assert p.stop < old and p.stop == 69.50 + 0.15 * 0.4


def test_structure_stop_refuses_to_loosen(wallet100, monkeypatch):
    monkeypatch.setattr(S, "dynamic_structure_stop", True)
    monkeypatch.setattr(S, "dynamic_structure_min_r", 0.0)
    p = sol_short()
    p.peak = 68.80
    p.stop = 69.10
    assert not tm.apply_structure_stop(p, swing_hi=69.80, swing_lo=68.50, atr=0.4)
    assert p.stop == 69.10


def test_monitor_tighten_stop_only_tighter(wallet100):
    p = sol_short()
    p.stop = 70.00
    act = tm.apply_monitor_adjustment(p, "TIGHTEN_STOP", new_stop=69.50, reason="structure broke")
    assert act == "lock_moved" and p.stop == 69.50
    # Looser stop is ignored
    act2 = tm.apply_monitor_adjustment(p, "TIGHTEN_STOP", new_stop=70.20)
    assert act2 is None and p.stop == 69.50


def test_monitor_move_target_only_further(wallet100):
    p = sol_short()
    p.tp1 = 67.0
    act = tm.apply_monitor_adjustment(p, "MOVE_TARGET", new_target=66.0)
    assert act == "lock_moved" and p.tp1 == 66.0
    act2 = tm.apply_monitor_adjustment(p, "MOVE_TARGET", new_target=67.5)  # closer - ignore
    assert act2 is None and p.tp1 == 66.0


def test_monitor_exit_and_partial(wallet100):
    p = sol_short()
    assert tm.apply_monitor_adjustment(p, "EXIT", reason="thesis broken") == "monitor_exit"
    p2 = sol_short()
    assert tm.apply_monitor_adjustment(p2, "PARTIAL", partial_pct=40) == "partial_monitor"
    assert abs(p2.partial_frac - 0.40) < 1e-9


def test_monitor_due_rate_limit_and_adverse(wallet100, monkeypatch):
    monkeypatch.setattr(S, "llm_monitor_enabled", True)
    monkeypatch.setattr(S, "llm_monitor_every_bars", 2)
    monkeypatch.setattr(S, "llm_monitor_min_sec", 60)
    monkeypatch.setattr(S, "llm_monitor_adverse_r", 0.4)
    p = sol_short()
    p.monitor_bars = 1
    assert not tm.monitor_due(p)                       # not on every-2 yet, no adverse
    p.monitor_bars = 2
    assert tm.monitor_due(p)                           # bar cadence
    p.monitor_last_at = time.time()
    assert not tm.monitor_due(p)                       # rate limited
    p.monitor_last_at = 0
    p.monitor_bars = 1
    assert tm.monitor_due(p, adverse_r_now=0.5)        # adverse trigger


def test_parse_monitor_decision_json():
    from llm_gate import parse_monitor_decision
    d = parse_monitor_decision('{"action":"TIGHTEN_STOP","confidence":0.8,'
                               '"new_stop":69.1,"reason":"new swing"}')
    assert d.action == "TIGHTEN_STOP" and d.new_stop == 69.1 and d.confidence == 0.8
    d2 = parse_monitor_decision("I think we should EXIT now")
    assert d2.action == "HOLD"                         # Fix3: prose never acts on a trade
