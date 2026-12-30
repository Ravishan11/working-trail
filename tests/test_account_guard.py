"""Account guard tests: python -m pytest tests/test_account_guard.py -q

The replay test at the bottom runs the guard over the REAL 12-trade export from
the Oct 20 + Oct 26 sessions (newest first, exactly what store.trades() returns)
and asserts it blocks precisely the two trades the review identified - the BNB
re-entry 49 minutes after the same pair stopped out, and the BTC entry six
minutes after the third consecutive loss - while leaving every winner and every
first-attempt entry untouched.
"""
import asyncio
import os
import sys
from datetime import datetime

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from config import settings as S  # noqa: E402

S.llm_enabled = False
S.sim_latency_ms = 0

import account_guard as ag  # noqa: E402
import risk_manager as rm  # noqa: E402


def ts(s: str) -> float:
    """'2026-10-20 12:08:52' -> epoch, in the server-local timezone the bot uses."""
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S").timestamp()


def t(pair, side, pnl, reason, closed, r=-0.1, max_pnl=0.0):
    return {"pair": pair, "side": side, "pnl_inr": pnl, "reason": reason,
            "closed_at": ts(closed), "r_multiple": r, "max_pnl": max_pnl}


SIDE = 1          # default proposed direction for guard calls; overridden where it matters


class FakeStore:
    """Just the kv surface the guard uses."""

    def __init__(self):
        self.kv = {}

    def get(self, k, default=None):
        return self.kv.get(k, default)

    def set(self, k, v):
        self.kv[k] = v


@pytest.fixture(autouse=True)
def guard_settings():
    """Sensible per-test defaults; a test can override any of these."""
    old = {name: getattr(S, name) for name in (
        "account_guard_enabled", "streak_pause_losses", "streak_pause_hours",
        "global_cooldown_min", "pair_cooldown_min", "max_trades_per_day",
        "health_window", "health_max_failcut_rate", "health_pause_hours",
        "ratchet_enabled", "ratchet_trigger_pct", "ratchet_risk_mult")}
    S.account_guard_enabled = True
    S.streak_pause_losses = 3
    S.streak_pause_hours = 4.0
    S.global_cooldown_min = 20.0
    S.pair_cooldown_min = 90.0
    S.max_trades_per_day = 6
    S.health_window = 10
    S.health_max_failcut_rate = 0.5
    S.health_pause_hours = 12.0
    S.ratchet_enabled = True
    S.ratchet_trigger_pct = 50.0
    S.ratchet_risk_mult = 0.5
    yield
    for name, v in old.items():
        setattr(S, name, v)


# ----------------------------------------------------------------- streak pause

def test_streak_counts_across_pairs_and_sides_and_resets_on_a_win():
    trades = [t("B-PAXG_USDT", "SHORT", -3.17, "stop_loss_net", "2026-10-20 13:19:06"),
              t("B-BNB_USDT", "LONG", -1.54, "failed_entry_cut", "2026-10-20 12:08:52"),
              t("B-SOL_USDT", "LONG", -1.55, "failed_entry_cut", "2026-10-20 10:30:46"),
              t("B-PAXG_USDT", "SHORT", 0.96, "profit_lock_stop", "2026-10-20 07:58:41")]
    assert ag.loss_streak(trades) == 3           # SOL long, BNB long, PAXG short: cross-pair, cross-side
    assert ag.loss_streak(trades[:2]) == 2
    assert ag.loss_streak([]) == 0


def test_streak_pause_blocks_until_served_then_allows():
    trades = [t("A", "LONG", -1, "failed_entry_cut", "2026-10-20 10:00:00"),
              t("B", "LONG", -1, "failed_entry_cut", "2026-10-20 09:00:00"),
              t("C", "SHORT", -1, "failed_entry_cut", "2026-10-20 08:00:00"),
              t("D", "LONG", 5, "target", "2026-10-20 07:00:00")]
    store = FakeStore()
    # 1h after the last loss: streak 3 >= 3, pause (4h from 10:00) still live.
    blocker = ag.entry_blocker(trades, "B-E_USDT", SIDE, ts("2026-10-20 11:00:00"),
                               store.get, store.set)
    assert blocker and "consecutive losses" in blocker
    # After 14:00 the 4h window is served - same trades, trading allowed again.
    assert ag.entry_blocker(trades, "B-E_USDT", SIDE, ts("2026-10-20 14:00:01"),
                            store.get, store.set) is None
    # A fresh loss re-arms it immediately: the trailing streak now includes it.
    trades.insert(0, t("F", "SHORT", -1, "failed_entry_cut", "2026-10-20 15:00:00"))
    assert ag.entry_blocker(trades, "B-E_USDT", SIDE, ts("2026-10-20 15:30:00"),
                            store.get, store.set)


def test_streak_never_holds_a_signal_for_later():
    """The reason must never match engine._holdable's capacity prefixes."""
    trades = [t("A", "LONG", -1, "failed_entry_cut", "2026-10-20 10:00:00")] * 3
    store = FakeStore()
    blocker = ag.entry_blocker(trades, "B-E_USDT", SIDE, ts("2026-10-20 10:30:00"),
                               store.get, store.set)
    assert blocker
    assert not blocker.startswith("max ")
    assert not blocker.startswith("portfolio risk cap")


# ------------------------------------------------------------------- cooldowns

def test_global_cooldown_after_any_loss_and_cleared_by_a_win():
    trades = [t("B-SOL_USDT", "SHORT", -2.25, "failed_entry_cut", "2026-10-26 11:30:31")]
    store = FakeStore()
    # The Oct 26 BTC entry: six minutes after the SOL loss -> blocked.
    assert ag.entry_blocker(trades, "B-BTC_USDT", -1, ts("2026-10-26 11:36:50"),
                            store.get, store.set)
    # 21 minutes later it clears.
    assert ag.entry_blocker(trades, "B-BTC_USDT", -1, ts("2026-10-26 11:51:00"),
                            store.get, store.set) is None
    # A newer WIN ends the cooldown early: the latest closed context is positive.
    trades.insert(0, t("B-BTC_USDT", "SHORT", 1.0, "profit_lock_stop", "2026-10-26 11:32:00"))
    assert ag.entry_blocker(trades, "B-ETH_USDT", -1, ts("2026-10-26 11:33:00"),
                            store.get, store.set) is None


def test_pair_cooldown_blocks_same_side_but_exempt_a_strategy_flip():
    trades = [t("B-BNB_USDT", "LONG", -1.50, "failed_entry_cut", "2026-10-20 11:20:18")]
    store = FakeStore()
    # The Oct 20 BNB re-entry: 48 minutes later, SAME side -> blocked...
    assert ag.entry_blocker(trades, "B-BNB_USDT", 1, ts("2026-10-20 12:08:52"),
                            store.get, store.set)
    # ...but the OPPOSITE side is the other half of a strategy reversal - the
    # freshest information the bot has, not a chase - so the SPACING rules
    # stand down for it while the systemic rules still apply.
    assert ag.entry_blocker(trades, "B-BNB_USDT", -1, ts("2026-10-20 12:08:52"),
                            store.get, store.set) is None
    # Other pairs are unaffected by BNB's cooldown either way.
    assert ag.entry_blocker(trades, "B-SOL_USDT", 1, ts("2026-10-20 12:08:52"),
                            store.get, store.set) is None
    # A flip does NOT bypass the systemic rules: with the streak pause live the
    # same opposite-side entry is still blocked.
    trades = [t("B-BNB_USDT", "LONG", -1.50, "failed_entry_cut", "2026-10-20 11:20:18"),
              t("B-X_USDT", "LONG", -1, "failed_entry_cut", "2026-10-20 10:20:18"),
              t("B-Y_USDT", "LONG", -1, "failed_entry_cut", "2026-10-20 09:20:18")]
    assert ag.entry_blocker(trades, "B-BNB_USDT", -1, ts("2026-10-20 12:08:52"),
                            store.get, store.set)


# ------------------------------------------------------------------ daily cap

def test_daily_trade_cap_counts_local_day_closes_only():
    today, yesterday = "2026-10-26", "2026-10-25"
    trades = [t(f"P{i}", "LONG", -1, "failed_entry_cut", f"{today} 0{i}:00:00") for i in range(6)]
    store = FakeStore()
    blocker = ag.entry_blocker(trades, "B-E_USDT", SIDE, ts(f"{today} 12:00:00"),
                               store.get, store.set)
    assert blocker and "cap 6" in blocker
    trades.append(t("P6", "LONG", 2, "target", f"{yesterday} 23:59:00"))
    assert ag.entry_blocker(trades, "B-E_USDT", SIDE, ts(f"{today} 12:00:00"),
                            store.get, store.set)
    trades = trades[1:]                                   # five today -> under the cap
    assert ag.entry_blocker(trades, "B-E_USDT", SIDE, ts(f"{today} 12:00:00"),
                            store.get, store.set) is None


# ------------------------------------------------------------- strategy health

def ten_trade_window(failcuts: int):
    """HEALTH_WINDOW trades, NEWEST first, `failcuts` of them failed_entry_cut."""
    out = []
    for i in range(9, -1, -1):                     # newest (09:00) first
        if i < failcuts:
            out.append(t(f"P{i}", "LONG", -1, "failed_entry_cut", f"2026-10-26 0{i}:00:00"))
        else:
            out.append(t(f"P{i}", "LONG", 1, "profit_lock_stop", f"2026-10-26 0{i}:00:00"))
    return out


def test_health_pause_fires_at_60pct_like_the_real_export():
    store = FakeStore()
    trades = ten_trade_window(failcuts=6)                 # the export's real 6/10
    rate, fails, n = ag.failcut_rate(trades)
    assert (rate, fails, n) == (0.6, 6, 10)
    now = ts("2026-10-26 12:00:00")
    blocker = ag.entry_blocker(trades, "B-E_USDT", SIDE, now, store.get, store.set)
    assert blocker and "entry quality broken" in blocker
    assert store.kv["account_guard_health_pause"] > now   # persisted, survives restarts
    # While paused, later checks stay blocked WITHOUT re-writing the kv each time.
    first = store.kv["account_guard_health_pause"]
    assert ag.entry_blocker(trades, "B-E_USDT", SIDE, now + 60, store.get, store.set)
    assert store.kv["account_guard_health_pause"] == first


def test_health_pause_rearms_while_hot_and_clears_when_the_window_heals():
    store = FakeStore()
    trades = ten_trade_window(failcuts=6)
    now = ts("2026-10-26 12:00:00")
    assert ag.entry_blocker(trades, "B-E_USDT", SIDE, now, store.get, store.set)
    # 12h pause served with the window UNCHANGED (a paused bot closes nothing):
    # still 6/10 hot -> re-armed for another window.
    served = ts("2026-10-27 00:00:01")
    blocker = ag.entry_blocker(trades, "B-E_USDT", SIDE, served, store.get, store.set)
    assert blocker and "entry quality broken" in blocker
    assert store.kv["account_guard_health_pause"] == pytest.approx(served + 12 * 3600)
    # One fresh win slides one fail-cut out: 5/10 is still at the limit -> blocked.
    trades.insert(0, t("NEW0", "LONG", 1, "profit_lock_stop", "2026-10-27 06:00:00"))
    assert ag.failcut_rate(trades)[0] == 0.5
    assert ag.entry_blocker(trades, "B-E_USDT", SIDE, ts("2026-10-27 12:00:00"),
                            store.get, store.set)
    # A second win pushes the rate under the limit -> trading resumes. The two
    # fresh closes stay under the daily cap, so the clear is the health rule's own.
    trades.insert(0, t("NEW1", "LONG", 1, "profit_lock_stop", "2026-10-27 07:00:00"))
    assert ag.failcut_rate(trades)[0] == 0.4
    assert ag.entry_blocker(trades, "B-E_USDT", SIDE, ts("2026-10-27 12:00:00"),
                            store.get, store.set) is None


def test_health_never_judges_a_partial_window():
    store = FakeStore()
    trades = [t("P", "LONG", -1, "failed_entry_cut", "2026-10-26 01:00:00")]
    assert ag.failcut_rate(trades)[0] == 0.0              # 1/1 would be 100%, but n < window
    assert ag.entry_blocker(trades, "B-E_USDT", SIDE, ts("2026-10-26 02:00:00"),
                            store.get, store.set) is None


# --------------------------------------------------------------------- ratchet

def test_ratchet_halves_risk_over_trigger_and_restores_below_it():
    store = FakeStore()
    ag.init_ratchet_base(store, 1000.0)
    assert store.kv["ratchet_base_equity"] == 1000.0
    assert ag.risk_multiplier(store, 1200.0) == 1.0       # +20%: under the +50% trigger
    assert ag.risk_multiplier(store, 1500.0) == 0.5       # +50%: armed
    assert ag.risk_multiplier(store, 1900.0) == 0.5
    assert ag.risk_multiplier(store, 1400.0) == 1.0       # fell back under: full risk again
    S.ratchet_enabled = False
    assert ag.risk_multiplier(store, 1900.0) == 1.0


def test_ratchet_baseline_never_rewrites_itself():
    store = FakeStore()
    ag.init_ratchet_base(store, 1000.0)
    ag.init_ratchet_base(store, 2000.0)                   # a later, higher start must not move it
    assert store.kv["ratchet_base_equity"] == 1000.0


def test_ratchet_scales_size_position_risk_down_only():
    INST = {"taker_fee": 0.075, "maker_fee": 0.025, "max_leverage_long": 20, "max_leverage_short": 20,
            "price_increment": 0.1, "quantity_increment": 0.001, "min_quantity": 0.001}
    kw = dict(equity_inr=100_000, free_margin_inr=100_000, entry=60_000, atr_value=300,
              side=1, inst=INST, rate=1.0)
    full = rm.size_position(**kw)
    half = rm.size_position(**kw, risk_scale=0.5)
    assert half.ok and full.ok
    assert half.risk_inr == pytest.approx(full.risk_inr / 2)
    assert half.qty < full.qty
    # The clamp: a bogus scale above 1 must never size UP.
    assert rm.size_position(**kw, risk_scale=5.0).risk_inr == pytest.approx(full.risk_inr)


# ------------------------------------------------------- the real 12-trade history

REAL_EXPORT = [  # newest first, exactly what store.trades(120) returns
    t("B-BTC_USDT", "SHORT", -1.008514138099971, "failed_entry_cut", "2026-10-26 11:36:50", r=-0.10499376958001719),
    t("B-SOL_USDT", "SHORT", -2.2542492555600186, "failed_entry_cut", "2026-10-26 11:30:31", r=-0.2271679269179533),
    t("B-CL_USDT", "SHORT", -0.9031777730401347, "failed_entry_cut", "2026-10-26 08:30:17", r=-0.09095992209964948),
    t("B-ETH_USDT", "SHORT", -0.37567028872001934, "reverse_signal", "2026-10-26 07:45:04", r=-0.03798833943574892),
    t("B-SOL_USDT", "SHORT", 0.9791843314799815, "profit_lock_stop", "2026-10-26 06:30:41", r=0.0987852783017696),
    t("B-PAXG_USDT", "SHORT", -3.167817914915953, "stop_loss_net", "2026-10-20 13:19:06", r=-0.3182243082612735),
    t("B-BNB_USDT", "LONG", -1.5424868050200233, "failed_entry_cut", "2026-10-20 12:08:52", r=-0.155482587159463),
    t("B-BNB_USDT", "LONG", -1.5019442886000025, "failed_entry_cut", "2026-10-20 11:20:18", r=-0.15104608563594613),
    t("B-SOL_USDT", "LONG", -1.5470465409599794, "failed_entry_cut", "2026-10-20 10:30:46", r=-0.15470472033313365),
    t("B-PAXG_USDT", "SHORT", 0.9603660827627174, "profit_lock_stop", "2026-10-20 07:58:41", r=0.09626562520692517),
    t("B-ZEC_USDT", "LONG", -1.83338099344603, "failed_entry_cut", "2026-10-20 07:00:20", r=-0.18318123348514098),
    t("B-XAU_USDT", "SHORT", 2.165331505211214, "profit_lock_stop", "2026-10-20 05:59:05", r=0.21737798300945715),
]


def test_replay_real_oct20_oct26_history():
    """Counterfactual replay: each real trade is decided at its close instant
    against ONLY the trades that closed before it and survived the guard. A
    blocked trade never opens, never closes, and never poisons the streak -
    which is exactly how the live engine would have experienced it."""
    store = FakeStore()
    history, blocked = [], []              # history kept NEWEST-first, like store.trades()
    for tr in reversed(REAL_EXPORT):       # oldest first
        side = 1 if tr["side"] == "LONG" else -1
        verdict = ag.entry_blocker(history, tr["pair"], side, tr["closed_at"],
                                   store.get, store.set)
        if verdict:
            blocked.append((tr["pair"], tr["closed_at"], verdict))
        else:
            history.insert(0, tr)

    blocked_keys = {(b[0], datetime.fromtimestamp(b[1]).strftime("%Y-%m-%d %H:%M:%S"))
                    for b in blocked}
    assert blocked_keys == {("B-BNB_USDT", "2026-10-20 12:08:52"),   # 49m after the stop
                            ("B-BTC_USDT", "2026-10-26 11:36:50")}   # 6m after loss #3

    reasons = {b[0]: b[2] for b in blocked}
    assert "pair cooldown" in reasons["B-BNB_USDT"]
    assert "consecutive losses" in reasons["B-BTC_USDT"]

    # Net effect on the account: the two chase trades the review identified.
    saved = sum(-tr["pnl_inr"] for tr in REAL_EXPORT if any(
        b[0] == tr["pair"] and b[1] == tr["closed_at"] for b in blocked))
    assert saved == pytest.approx(1.5424868050200233 + 1.008514138099971, abs=1e-9)

    # Status facts as the book actually stood after trade 12: a 4-loss streak
    # (BTC, SOL, CL, ETH) and a 6/10 fail-cut window - the next signal is
    # blocked, and the daily-cap first attempt on Oct 20 was never disturbed.
    assert ag.loss_streak(REAL_EXPORT) == 4
    rate, fails, n = ag.failcut_rate(REAL_EXPORT)
    assert (fails, n) == (6, 10) and rate == 0.6
    b = ag.entry_blocker(REAL_EXPORT, "B-BTC_USDT", -1, ts("2026-10-26 11:37:50"),
                         store.get, store.set)
    assert b and "consecutive losses" in b


# ------------------------------------------------------------------ master switch

def test_master_switch_disables_everything():
    trades = [t("A", "LONG", -1, "failed_entry_cut", "2026-10-20 10:00:00")] * 3
    store = FakeStore()
    S.account_guard_enabled = False
    assert ag.entry_blocker(trades, "B-E_USDT", SIDE, ts("2026-10-20 10:30:00"),
                            store.get, store.set) is None
    assert not store.kv                                   # nothing was persisted either
    S.ratchet_enabled = False
    assert ag.risk_multiplier(store, 10_000.0) == 1.0


def test_status_view_is_json_friendly():
    store = FakeStore()
    view = ag.status_view(REAL_EXPORT, ts("2026-10-26 11:37:50"), store.get, store.set)
    assert set(view) == {"streak", "streak_limit", "pause_until", "health_pause_until",
                         "failcut_rate", "failcut_fails", "failcut_n", "closes_today",
                         "daily_cap", "global_cooldown_until", "pair_cooldown_until"}
    assert all(isinstance(v, (int, float)) for v in view.values())
