"""Account-level circuit breakers: the layer between per-trade protection and
the 24h drawdown breaker.

trade_manager owns the trade (dollar stop, loss cap, profit lock, early cut).
risk_manager.breaker_tripped + engine._check_breaker own the portfolio (a -3%
rolling 24h P&L halts everything for a day). Nothing owned the ACCOUNT
CONTEXT, and the Oct 20 + Oct 26 sessions exploited exactly that hole: both
days ran the same script - one early winner, then four consecutive losses
across DIFFERENT pairs and DIFFERENT sides inside a few hours (10:30-13:19 and
07:45-11:36), with a BNB re-entry 49 minutes after the same pair had already
stopped out, a BTC entry six minutes after the third loss, and seven of the
last ten entries dying as failed_entry_cut.

No existing rule fires on that sequence:
  * the adaptive re-entry guard is same-pair SAME-SIDE, so a cross-pair,
    cross-side bleed never reaches it;
  * the direction health guard is per-side with a quality-based recovery, so a
    mixed-direction chop streak slips through it;
  * the 24h drawdown breaker needs -3%, and the streaks never got close.

This module derives all of its state from the closed-trades table (newest
first, exactly what store.trades() returns), so a restart reproduces the same
decisions with no extra persistence - the ledger IS the state. Every rule is
also a hard skip, never a hold: a signal blocked by account context is a
verdict on the moment, and a stale held signal re-rejected after its cooldown
expires is not a trade worth resurrecting (the hold TTL would expire first).

Calibration defaults live in config.Settings (ACCOUNT_GUARD_* / STREAK_* /
*_COOLDOWN_MIN / MAX_TRADES_PER_DAY / HEALTH_* / RATCHET_*); replayed against
the real 12-trade export they block exactly two trades - the BNB re-entry and
the BTC chase - and leave every winner untouched. See
tests/test_account_guard.py::test_replay_real_oct20_oct26_history.
"""
from __future__ import annotations

from datetime import datetime

from config import settings as S

FAILCUT_REASON = "failed_entry_cut"   # trade_manager's early-cut exit, verbatim


def _loss(t: dict) -> bool:
    """A losing trade, net of fees - the same number the dashboard shows."""
    return float(t.get("pnl_inr") or 0.0) < 0.0


def loss_streak(trades: list[dict]) -> int:
    """Consecutive losses at the tail of the history, any pair, any side.

    The Oct streaks bled SOL long -> BNB long -> BNB long -> PAXG short: a
    per-pair or per-side streak would have counted 1. The trailing walk stops
    at the first non-loss, so a single winner resets it - and so does the
    streak pause itself, because pausing IS the consequence and the pause
    window is what gets served.
    """
    streak = 0
    for t in trades:                       # newest first
        if not _loss(t):
            break
        streak += 1
    return streak


def streak_pause_until(trades: list[dict], now: float) -> float:
    """Epoch until which the streak pause holds, 0 when it does not.

    STREAK_PAUSE_LOSSES losses in a row (across everything) stop new entries
    for STREAK_PAUSE_HOURS measured from the LAST loss. Once the window is
    served the bot trades again even though the derived streak is still >= N -
    the pause is the reset. A further loss immediately re-arms it, because the
    trailing streak then includes the new loss.
    """
    if loss_streak(trades) < max(1, S.streak_pause_losses) or not trades:
        return 0.0
    until = float(trades[0]["closed_at"]) + max(0.0, S.streak_pause_hours) * 3600.0
    return until if now < until else 0.0


def _reset_at(get_kv) -> float:
    """The dashboard's cooldown_reset_at stamp, 0 when absent or unreadable."""
    if get_kv is None:
        return 0.0
    try:
        return float(get_kv("cooldown_reset_at", 0) or 0)
    except Exception:
        return 0.0


def global_cooldown_until(trades: list[dict], now: float, get_kv=None) -> float:
    """Epoch until which ANY entry is blocked after ANY losing close.

    Nov23: losses closed at or before cooldown_reset_at are ignored so the
    dashboard reset button can clear spacing without deleting history.
    """
    if S.global_cooldown_min <= 0:
        return 0.0
    reset_at = _reset_at(get_kv)
    for t in trades:                       # newest first: the first loss found is the latest
        closed = float(t.get("closed_at") or 0)
        if reset_at and closed <= reset_at:
            return 0.0
        if _loss(t):
            until = closed + S.global_cooldown_min * 60.0
            return until if now < until else 0.0
        return 0.0                         # newest trade won: no cooldown can be live
    return 0.0


def pair_cooldown_state(trades: list[dict], pair: str, now: float,
                        get_kv=None) -> tuple[float, float]:
    """(until, minutes) for THIS pair's cooldown after a loss on it, either side.

    Complements the adaptive re-entry guard (same side, quality-based): a pair
    that just stopped out long can also be a bad short in the same chop, so a
    time budget applies to the symbol as a whole.

    Nov23: after two consecutive losses on the same pair the cooldown is
    extended (PAIR_COOLDOWN_AFTER_2LOSS_MIN). Losses closed at or before the
    optional cooldown_reset_at kv timestamp are ignored (dashboard reset button).

    Nov24: the two losses must both fall inside PAIR_2LOSS_WINDOW_HOURS of the
    newest one. A loss today and another a week ago is not chop on this pair,
    and should get the normal cooldown, not the extended one. Also returns the
    minutes actually applied so the block message can quote the right number.
    """
    if S.pair_cooldown_min <= 0:
        return 0.0, 0.0
    reset_at = _reset_at(get_kv)
    window_s = max(0.0, float(getattr(S, "pair_2loss_window_hours", 24.0) or 0.0)) * 3600.0
    losses = 0
    last_loss_at = 0.0
    for t in trades:                       # newest first
        if t.get("pair") != pair:
            continue
        closed = float(t.get("closed_at") or 0)
        if reset_at and closed <= reset_at:
            break
        if not _loss(t):
            break                          # newest non-loss on this pair ends the walk
        if last_loss_at == 0.0:
            last_loss_at = closed
        elif window_s and last_loss_at - closed > window_s:
            break                          # too old to count as the same chop
        losses += 1
        if losses >= 2:
            break
    if losses == 0 or last_loss_at <= 0:
        return 0.0, 0.0
    mins = float(S.pair_cooldown_min)
    if losses >= 2:
        mins = max(mins, float(getattr(S, "pair_cooldown_after_2loss_min", mins) or mins))
    until = last_loss_at + mins * 60.0
    return (until, mins) if now < until else (0.0, mins)


def pair_cooldown_until(trades: list[dict], pair: str, now: float, get_kv=None) -> float:
    """Epoch until which THIS pair is blocked, 0 when clear. See pair_cooldown_state."""
    return pair_cooldown_state(trades, pair, now, get_kv=get_kv)[0]


def closes_today(trades: list[dict], now: float, get_kv=None) -> int:
    """Fully-closed trades whose close falls on today's server-local date.

    Nov25: trades closed at or before the dashboard's daily_count_reset_at stamp
    ("Reset cooldowns + today's count") are not counted. History is untouched;
    only the counter restarts from the moment of the reset."""
    day = datetime.fromtimestamp(now).date()
    since = 0.0
    if get_kv is not None:
        try:
            since = float(get_kv("daily_count_reset_at", 0) or 0)
        except Exception:
            since = 0.0
    return sum(1 for t in trades
               if datetime.fromtimestamp(float(t["closed_at"] or 0)).date() == day
               and float(t["closed_at"] or 0) > since)


def failcut_rate(trades: list[dict]) -> tuple[float, int, int]:
    """(rate, fails, n) over the last HEALTH_WINDOW closed trades.

    failed_entry_cut means the entry never proved itself at all. Seven of the
    twelve Oct trades died this way - the entry gates above (confirmation,
    AMD, entry quality, the chat gate) were all passing trades the market was
    about to reject. When HALF the recent window dies this way, the problem is
    upstream of every per-trade protection: stop sourcing signals and let the
    window slide toward health.
    """
    recent = trades[:max(2, S.health_window)]
    if len(recent) < max(2, S.health_window):
        return 0.0, 0, len(recent)         # need a full window before judging
    fails = sum(1 for t in recent if str(t.get("reason") or "") == FAILCUT_REASON)
    return fails / len(recent), fails, len(recent)


def health_pause_until(trades: list[dict], now: float, get_kv, set_kv) -> float:
    """Epoch until which the fail-cut health pause holds, 0 when clear.

    Unlike the derived rules this one is self-perpetuating: while entries are
    blocked, no new trades close, so a purely derived window would freeze on
    the same bad ten trades forever. The first signal that finds a hot window
    persists a HEALTH_PAUSE_HOURS lock in the kv store; at expiry the window is
    re-read - still hot means re-armed for another window, healthier means the
    bot trades again. A restart reads the same kv, so the pause survives it.

    The lock is also RELEASED EARLY the moment the window proves health: if
    closes that happened while paused (late exits, manual closes) slid the
    fail-cut rate under the limit, there is nothing left to wait for. What the
    rule must never do is keep serving a sentence on an account that has
    already recovered.
    """
    if S.health_pause_hours <= 0:
        return 0.0
    paused_until = float(get_kv("account_guard_health_pause", 0) or 0)
    rate, _f, _n = failcut_rate(trades)
    hot = rate >= S.health_max_failcut_rate
    if not hot:
        if paused_until:
            set_kv("account_guard_health_pause", 0)   # early release, evidence on record
        return 0.0
    if now >= paused_until:
        paused_until = now + S.health_pause_hours * 3600.0
        set_kv("account_guard_health_pause", paused_until)
    return paused_until if now < paused_until else 0.0


def _flip_in_progress(trades: list[dict], pair: str, side: int) -> bool:
    """True when the newest closed trade on `pair` is a loss on the OPPOSITE
    side - i.e. this entry is the other half of a strategy reversal.

    A pine/ut flip closes the losing leg and immediately asks for the other
    side. That is the strategy's own freshest opinion, not a revenge chase, so
    the two SPACING rules (global + pair cooldown) must not swallow it - or
    every reversal out of a small loss would hang for 20/90 minutes and the
    bot would re-enter the moved market exactly once the context aged out.
    The SYSTEMIC rules (streak pause, health pause, daily cap) still apply to
    flips: they speak about the account, not about this signal.
    """
    if side == 0:
        return False
    want = "LONG" if side > 0 else "SHORT"
    for tr in trades:                       # newest first
        if tr.get("pair") != pair:
            continue
        have = str(tr.get("side") or "").upper()
        return _loss(tr) and have != want   # the newest close on this pair decides
    return False


def entry_blocker(trades: list[dict], pair: str, side: int, now: float,
                  get_kv, set_kv) -> str | None:
    """None when the account context allows a new entry, else the reason.

    `side` is the proposed direction (+1 long / -1 short / 0 unknown) and only
    decides the flip exemption on the spacing rules. Ordered most-systemic
    first: a hot streak or a broken entry quality makes cooldown spacing
    irrelevant. Reasons deliberately never start with "max " or "portfolio
    risk cap" - those two prefixes are what engine._holdable treats as
    capacity holds, and an account-context verdict must bin the signal, not
    park it for later.
    """
    if not S.account_guard_enabled:
        return None
    until = streak_pause_until(trades, now)
    if until:
        n = loss_streak(trades)
        return (f"account guard: {n} consecutive losses, new entries paused "
                f"until {datetime.fromtimestamp(until):%d %b %H:%M}")
    until = health_pause_until(trades, now, get_kv, set_kv)
    if until:
        rate, fails, n = failcut_rate(trades)
        return (f"account guard: entry quality broken - {fails}/{n} recent entries "
                f"ended in {FAILCUT_REASON} ({rate:.0%}); paused until "
                f"{datetime.fromtimestamp(until):%d %b %H:%M}")
    done = closes_today(trades, now, get_kv=get_kv)
    if done >= max(1, S.max_trades_per_day):
        return (f"account guard: {done} trades closed today (cap {S.max_trades_per_day}) - "
                f"chop days cost fees faster than they pay")
    until = global_cooldown_until(trades, now, get_kv=get_kv)
    if until and not _flip_in_progress(trades, pair, side):
        return (f"account guard: global cooldown after a loss, "
                f"{(until - now) / 60:.0f}m left (of {S.global_cooldown_min:g}m)")
    until, mins = pair_cooldown_state(trades, pair, now, get_kv=get_kv)
    if until and not _flip_in_progress(trades, pair, side):
        return (f"account guard: {pair} stopped out recently, pair cooldown "
                f"{mins:g}m - {(until - now) / 60:.0f}m left")
    return None


def ratchet_gain_pct(store, equity: float) -> float:
    """Profit over the ratchet baseline in %, or 0 when no baseline exists."""
    base = float(store.get("ratchet_base_equity", 0) or 0)
    if base <= 0:
        return 0.0
    return (equity / base - 1.0) * 100.0


def risk_multiplier(store, equity: float) -> float:
    """Profit ratchet: once the account is RATCHET_TRIGGER_PCT over its
    baseline, risk per trade is scaled by RATCHET_RISK_MULT (<= 1, always).

    This is the 'protect the cushion' rule the Oct 26 review asked for: the
    hardest money to rebuild is profit already banked, so as the account climbs
    the bot quietly de-risks instead of compounding into the first serious
    drawdown. The multiplier only ever reduces risk - risk_manager clamps it,
    so a misconfig can never silently size UP.
    """
    if not S.ratchet_enabled:
        return 1.0
    return S.ratchet_risk_mult if ratchet_gain_pct(store, equity) >= S.ratchet_trigger_pct else 1.0


def init_ratchet_base(store, wallet: float) -> None:
    """Snapshot the baseline once, on the first start after this feature lands."""
    if S.ratchet_enabled and float(store.get("ratchet_base_equity", 0) or 0) <= 0 and wallet > 0:
        store.set("ratchet_base_equity", float(wallet))


def status_view(trades: list[dict], now: float, get_kv, set_kv=None) -> dict:
    """Everything the dashboard needs to show the guard's current mind."""
    streak_until = streak_pause_until(trades, now)
    rate, fails, n = failcut_rate(trades)
    health_until = health_pause_until(trades, now, get_kv,
                                      set_kv or (lambda k, v: None))
    return {
        "streak": loss_streak(trades), "streak_limit": S.streak_pause_losses,
        "pause_until": streak_until,
        "health_pause_until": health_until if now < health_until else 0,
        "failcut_rate": round(rate, 3), "failcut_fails": fails, "failcut_n": n,
        "closes_today": closes_today(trades, now, get_kv=get_kv), "daily_cap": S.max_trades_per_day,
        # Nov24: pass get_kv so a dashboard cooldown reset shows as cleared here
        # too, not only in entry_blocker.
        "global_cooldown_until": global_cooldown_until(trades, now, get_kv=get_kv),
        "pair_cooldown_until": (pair_cooldown_until(trades, trades[0]["pair"], now, get_kv=get_kv)
                                if trades else 0),
    }
