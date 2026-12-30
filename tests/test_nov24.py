"""Astra_Nov24 - the review fixes and the $100 wallet.

1. Profit lock now runs on LLM-planned trades (LLM_PLAN_PROTECTIONS=lock).
2. The dashboard's account-guard status honours the cooldown reset.
3. Pair-cooldown message quotes the minutes actually applied; the two-loss
   extension only counts losses within PAIR_2LOSS_WINDOW_HOURS.
4. Reset cooldowns reports a pause it did not clear.
5. Dashboard POSTs need the dashboard header.
6. $100 wallet: every dollar protection is 1/10 of the $1,000 calibration, and
   the two calibrations make identical decisions in R terms.
7. Profit-lock saves are no longer throttled to a hard-coded $0.25.
8. Pairs whose minimum order cannot fit 1R are dropped from the auto scan.
"""
from __future__ import annotations

import asyncio
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, os.path.dirname(__file__))

from config import settings as S  # noqa: E402
import account_guard as ag  # noqa: E402
import llm_gate  # noqa: E402
import trade_manager as tm  # noqa: E402
from conftest import CAL_1000  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FEE = 0.075 / 100 * 1.18


def _pos(mode="llm", side=1, qty=1.0, entry=100.0, stop=None):
    stop = stop if stop is not None else entry - side * 3.0
    p = tm.Position(pair="B-ETH_USDT", side=side, entry=entry, qty=qty, stop=stop,
                    tp1=entry + side * 6, atr=1.0, leverage=5, margin_inr=entry * qty / 5,
                    liq_price=entry * (1 - side * 0.19), risk_inr=3.0 * qty,
                    rate_at_entry=1.0, fee_rate=FEE, mode=mode)
    p.initial_qty, p.initial_stop, p.peak = qty, stop, entry
    return p


def _kv():
    store = {}
    return store, (lambda k, d=None: store.get(k, d)), (lambda k, v: store.__setitem__(k, v))


# ------------------------------------------------------------ 1. lock on LLM plans
def test_lock_is_the_default_plan_protection(monkeypatch):
    from config import Settings
    monkeypatch.delenv("LLM_PLAN_PROTECTIONS", raising=False)
    assert Settings().llm_plan_protections == "lock"


@pytest.mark.parametrize("side", [1, -1])
def test_profit_lock_arms_on_an_llm_plan_under_lock(monkeypatch, side):
    monkeypatch.setattr(S, "llm_plan_protections", "lock")
    p = _pos("llm", side)
    p.peak = 100.0 + side * 2.5                 # best NET ~ +2.3 on the $1,000 calibration
    assert tm.update_profit_lock(p) and p.lock_active
    assert (p.stop > 97.0) if side > 0 else (p.stop < 103.0)


def test_safety_still_means_no_lock_on_an_llm_plan(monkeypatch):
    monkeypatch.setattr(S, "llm_plan_protections", "safety")
    p = _pos("llm")
    p.peak = 102.5
    assert not tm.update_profit_lock(p) and p.stop == 97.0


def test_lock_keeps_loss_cap_and_early_cut_off(monkeypatch):
    """Those two would close the trade INSIDE the model's own stop; only the lock
    and the outer dollar stop are added."""
    monkeypatch.setattr(S, "llm_plan_protections", "lock")
    p = _pos("llm")
    assert tm.protection_on(p, "profit_lock") and tm.protection_on(p, "dollar_stop")
    assert not tm.protection_on(p, "loss_cap") and not tm.protection_on(p, "early_cut")


def test_lock_mode_check_tick_exits_as_profit_lock_stop(monkeypatch):
    monkeypatch.setattr(S, "llm_plan_protections", "lock")
    p = _pos("llm")
    for px in (101.0, 102.0, 102.6):
        assert tm.check_tick(p, px, px) in (None, "lock_moved")
    assert p.lock_active
    assert tm.check_tick(p, p.stop - 0.01, p.stop - 0.01) == "profit_lock_stop"


def test_prompt_tells_the_model_about_the_lock(monkeypatch):
    monkeypatch.setattr(S, "llm_plan_protections", "lock")
    assert "profit lock" in llm_gate._plan_extras_text()


def test_validator_accepts_lock_and_rejects_junk():
    from config import Settings
    s = Settings()
    s.llm_plan_protections = "lock"
    s.validate()
    s.llm_plan_protections = "sometimes"
    with pytest.raises(ValueError, match="lock, safety, all or none"):
        s.validate()


# ------------------------------------------------- 2./3. account-guard cooldowns
def _losses(pair, *ages_s, now):
    return [{"pair": pair, "side": "LONG", "pnl_inr": -3.0, "closed_at": now - a,
             "reason": "stop_loss_net"} for a in ages_s]


def test_dashboard_status_honours_the_cooldown_reset(monkeypatch):
    monkeypatch.setattr(S, "global_cooldown_min", 20.0)
    monkeypatch.setattr(S, "pair_cooldown_min", 120.0)
    now = time.time()
    trades = _losses("B-ETH_USDT", 600, now=now)
    store, get, put = _kv()
    before = ag.status_view(trades, now, get, put)
    assert before["global_cooldown_until"] > now and before["pair_cooldown_until"] > now
    store["cooldown_reset_at"] = now - 1
    after = ag.status_view(trades, now, get, put)
    assert after["global_cooldown_until"] == 0 and after["pair_cooldown_until"] == 0
    assert ag.entry_blocker(trades, "B-ETH_USDT", 1, now, get, put) is None


def test_pair_message_quotes_the_extended_cooldown(monkeypatch):
    monkeypatch.setattr(S, "global_cooldown_min", 0.0)
    monkeypatch.setattr(S, "pair_cooldown_min", 120.0)
    monkeypatch.setattr(S, "pair_cooldown_after_2loss_min", 180.0)
    monkeypatch.setattr(S, "pair_2loss_window_hours", 24.0)
    monkeypatch.setattr(S, "streak_pause_losses", 9)
    now = time.time()
    _s, get, put = _kv()
    msg = ag.entry_blocker(_losses("B-ETH_USDT", 600, 3600, now=now), "B-ETH_USDT", 1, now, get, put)
    assert "pair cooldown 180m" in msg and "170m left" in msg
    msg1 = ag.entry_blocker(_losses("B-ETH_USDT", 600, now=now), "B-ETH_USDT", 1, now, get, put)
    assert "pair cooldown 120m" in msg1


def test_two_losses_a_week_apart_get_the_normal_cooldown(monkeypatch):
    monkeypatch.setattr(S, "pair_cooldown_min", 120.0)
    monkeypatch.setattr(S, "pair_cooldown_after_2loss_min", 180.0)
    monkeypatch.setattr(S, "pair_2loss_window_hours", 24.0)
    now = time.time()
    old = _losses("B-SOL_USDT", 600, 7 * 86400, now=now)
    until, mins = ag.pair_cooldown_state(old, "B-SOL_USDT", now)
    assert mins == 120.0 and round((until - now) / 60) == 110
    near = _losses("B-SOL_USDT", 600, 5 * 3600, now=now)
    assert ag.pair_cooldown_state(near, "B-SOL_USDT", now)[1] == 180.0
    monkeypatch.setattr(S, "pair_2loss_window_hours", 0.0)          # 0 = no window
    assert ag.pair_cooldown_state(old, "B-SOL_USDT", now)[1] == 180.0


# --------------------------------------------------------- 4. reset reports pauses
def _engine(tmp):
    from engine import Engine
    from storage import Store

    class Client:
        async def open(self): ...
        async def close(self): ...
    return Engine(client=Client(), store=Store(os.path.join(tmp, "t.db")))


def _close_losses(eng, n, now):
    for i in range(n):
        eng.store.add_trade({"position_id": f"x{i}", "pair": f"B-P{i}_USDT", "side": "LONG",
                             "entry": 1, "exit": 1, "qty": 1, "pnl_inr": -1.0, "fees_inr": 0,
                             "funding_inr": 0, "r_multiple": -1, "reason": "stop_loss_net",
                             "opened_at": now - 900 - i, "closed_at": now - 300 - i,
                             "max_pnl": 0, "min_pnl": -1})


def test_reset_cooldowns_reports_a_streak_pause_it_did_not_clear(monkeypatch):
    monkeypatch.setattr(S, "account_guard_enabled", True)
    monkeypatch.setattr(S, "streak_pause_losses", 3)
    monkeypatch.setattr(S, "streak_pause_hours", 4.0)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        eng = _engine(tmp)
        if not hasattr(eng.store, "add_trade"):
            pytest.skip("store has no add_trade helper")
        _close_losses(eng, 3, time.time())
        out = eng.reset_cooldowns()
        assert out["ok"] and "consecutive losses" in out["still_blocked"]
        eng.store.close()


def test_reset_cooldowns_clean_account_reports_nothing(monkeypatch):
    monkeypatch.setattr(S, "account_guard_enabled", True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        eng = _engine(tmp)
        out = eng.reset_cooldowns()
        assert out["ok"] and out["still_blocked"] == ""
        assert eng.store.get("cooldown_reset_at") == out["reset_at"]
        eng.store.close()


# ------------------------------------------------------- 5. dashboard POST header
def _asgi_post(app, path: str, headers: dict) -> int:
    """POST straight into the ASGI app and return the status code. Avoids
    fastapi.testclient, which needs httpx - not a dependency of this bot."""
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
             "method": "POST", "scheme": "http", "path": path, "raw_path": path.encode(),
             "root_path": "", "query_string": b"",
             "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
             "server": ("127.0.0.1", 8000), "client": ("127.0.0.1", 50000)}
    sent = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(msg):
        sent.append(msg)

    asyncio.run(app(scope, receive, send))
    return next(m["status"] for m in sent if m["type"] == "http.response.start")


def test_dashboard_post_needs_the_dashboard_header():
    from dashboard.server import create_app

    class Eng:
        subscribers = set()
        paused = False

        def set_paused(self, v): self.paused = v

    eng = Eng()
    app = create_app(eng)
    assert _asgi_post(app, "/api/pause", {}) == 403 and eng.paused is False
    assert _asgi_post(app, "/api/pause", {"X-Astra-Dashboard": "1"}) == 200
    assert eng.paused is True


def test_dashboard_page_sends_the_header():
    html = (ROOT / "dashboard" / "static" / "index.html").read_text(encoding="utf-8")
    assert '"X-Astra-Dashboard":"1"' in html


# ---------------------------------------------------------------- 6. $100 wallet
@pytest.mark.real_defaults
def test_100_defaults_are_exactly_one_tenth_of_the_1000_calibration():
    from config import Settings
    s = Settings()
    s.validate()
    # Nov25_fix deliberately arms the lock earlier; everything else is still 1/10.
    changed = {"profit_lock_min": 0.06, "profit_lock_gap": 0.03, "profit_lock_arm_buffer": 0.008}
    for attr, (_env, v1000) in CAL_1000.items():
        assert getattr(s, attr) == pytest.approx(changed.get(attr, v1000 / 10)), attr


def _env_example() -> dict:
    out = {}
    for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        m = re.match(r"^([A-Z0-9_]+)=([^#\s]*)", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


@pytest.mark.real_defaults
def test_env_example_matches_the_shipped_defaults():
    from config import Settings
    s, env = Settings(), _env_example()
    for attr, (key, _v) in CAL_1000.items():
        assert float(env[key]) == pytest.approx(getattr(s, attr)), key
    assert env["LLM_PLAN_PROTECTIONS"] == s.llm_plan_protections == "lock"


@pytest.mark.parametrize("mode", ["llm", "ut"])
@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("path", [
    [100.5, 101.2, 102.4, 101.9, 101.0, 100.4],           # winner that gives back
    [99.8, 99.4, 99.1, 98.6, 98.0, 97.2, 96.8],          # loser to the dollar stop
    [100.3, 100.9, 100.2, 99.5, 98.9, 98.0],              # small pop, then fails
])
def test_100_and_1000_calibrations_decide_identically(monkeypatch, mode, side, path):
    """Same entry, same prices, position 10x smaller with settings 10x smaller:
    every exit decision and every stop price must match. This is the proof that
    the $100 wallet is the Nov23 behaviour, not a different strategy."""
    monkeypatch.setattr(S, "llm_plan_protections", "lock")
    monkeypatch.setattr(S, "early_loss_grace_sec", 0)
    monkeypatch.setattr(S, "early_loss_grace_bars", 0.0)
    prices = [100.0 + side * (px - 100.0) for px in path]

    def run(scale):
        for attr, (_env, v1000) in CAL_1000.items():
            monkeypatch.setattr(S, attr, v1000 * scale)
        p = _pos(mode, side, qty=1.0 * scale)
        p.opened_at = time.time() - 3600
        trace = []
        for px in prices:
            act = tm.check_tick(p, px, px)
            trace.append((act, round(p.stop, 9), p.lock_active))
            if act and act != "lock_moved":
                break
        return trace

    assert run(1.0) == run(0.1)


@pytest.mark.real_defaults
def test_dashboard_limits_accept_the_100_defaults():
    from config import Settings
    s = Settings()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        eng = _engine(tmp)
        lim = eng.LIVE_LIMITS
        for key in ("stop_loss_net", "profit_lock_min", "profit_lock_gap", "early_loss_cut_net"):
            lo, hi = lim[key]
            assert lo <= getattr(s, key) <= hi, key
        eng.store.close()


# --------------------------------------------------------- 7. lock save throttle
def test_first_lock_arming_is_saved_even_below_the_step(monkeypatch):
    for attr, (_env, v1000) in CAL_1000.items():
        monkeypatch.setattr(S, attr, v1000 / 10)          # the $100 calibration
    p = _pos("ut", qty=0.1)
    acts = [tm.check_tick(p, px, px) for px in (100.5, 101.2, 101.4)]
    assert "lock_moved" in acts, "the first arming must be persisted"
    assert p.locked_profit < 0.25                          # the old step would have hidden it


def test_lock_moves_are_throttled_to_the_configured_step(monkeypatch):
    """After the first save, a move smaller than LOCK_REPORT_STEP_NET is held in
    memory (still protecting) and only saved once the step is reached."""
    for attr, (_env, v1000) in CAL_1000.items():
        monkeypatch.setattr(S, attr, v1000 / 10)          # $100: step $0.025
    p = _pos("ut", qty=0.1)
    acts = [tm.check_tick(p, px, px) for px in (100.5, 101.2, 101.4)]
    assert "lock_moved" in acts
    p.locked_reported = p.locked_profit                   # engine saved it
    saved = p.locked_reported
    px = p.peak
    reported_at = None
    for _ in range(200):                                  # creep up in tiny steps
        px += 0.002
        if tm.check_tick(p, px, px) == "lock_moved":
            reported_at = p.locked_profit
            break
    assert reported_at is not None
    assert reported_at - saved >= S.lock_report_step_net - 1e-12
    assert reported_at - saved < S.lock_report_step_net + 0.01


# ---------------------------------------------------- 8. affordability pair filter
def _afford_engine(tmp, wallet):
    eng = _engine(tmp)

    class Client:
        async def instrument(self, pair, m="USDT"):
            return {"B-BTC_USDT": {"taker_fee": 0.05, "quantity_increment": 0.001,
                                   "min_quantity": 0.001, "max_leverage_long": 20,
                                   "max_leverage_short": 20, "price_increment": 0.1},
                    "B-DOGE_USDT": {"taker_fee": 0.05, "quantity_increment": 1,
                                    "min_quantity": 1, "max_leverage_long": 20,
                                    "max_leverage_short": 20, "price_increment": 0.00001},
                    }.get(pair, {})
    eng.client = Client()
    eng.rate, eng.wallet_inr = 1.0, wallet
    return eng


PRICES = {"B-BTC_USDT": {"ls": 90000.0}, "B-DOGE_USDT": {"ls": 0.15},
          "B-NEW_USDT": {"ls": 1.0}}


def test_btc_is_dropped_on_a_100_wallet_but_kept_on_1000(monkeypatch):
    monkeypatch.setattr(S, "affordability_filter_enabled", True)
    monkeypatch.setattr(S, "account_currency", "USDT")
    pairs = ["B-BTC_USDT", "B-DOGE_USDT", "B-NEW_USDT"]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        small = _afford_engine(tmp, 100.0)
        kept = asyncio.run(small._affordable_only(pairs, PRICES))
        # BTC cannot fit; DOGE can; unknown instrument is kept (unknown != bad)
        assert kept == ["B-DOGE_USDT", "B-NEW_USDT"]
        assert any("Wallet too small" in e["msg"] and "BTC_USDT" in e["msg"] for e in small.logs)
        small.store.close()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        big = _afford_engine(tmp, 1000.0)
        assert asyncio.run(big._affordable_only(pairs, PRICES)) == pairs
        big.store.close()


def test_affordability_filter_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(S, "affordability_filter_enabled", False)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        eng = _afford_engine(tmp, 100.0)
        assert asyncio.run(eng._affordable_only(["B-BTC_USDT"], PRICES)) == ["B-BTC_USDT"]
        eng.store.close()
