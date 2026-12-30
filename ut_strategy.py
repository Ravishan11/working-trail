"""Python port of the TradingView script "UT Bot Alerts" (Quantnomad / HPotter lineage).

Rules are identical to pine/ut_bot_alerts_v6.pine, evaluated on CLOSED bars:

  nLoss  = KEY_VALUE x ATR(ATR_PERIOD)
  trail  = ATR trailing stop, ratcheted in the direction of travel:
             src above trail and it was above last bar -> max(trail, src - nLoss)
             src below trail and it was below last bar -> min(trail, src + nLoss)
             otherwise                                 -> src -/+ nLoss  (a flip)
  BUY    = src crosses from at-or-below the trail to above it
  SELL   = src crosses from at-or-above the trail to below it

The original Pine writes ``buy = src > trail and crossover(ema(src,1), trail)``.
``ema(src, 1)`` is just ``src``, and ``crossover`` already requires ``src > trail``,
so the first half of that condition is redundant. This port keeps the behaviour and
drops the redundancy.

WHAT THIS SCRIPT DOES NOT GIVE YOU
----------------------------------
UT Bot is always-in: every signal is simultaneously an exit from the previous side
and an entry into the new one. It has no stop and no target of its own - the trailing
line is the only level it knows about.

So the signal supplies DIRECTION and TIMING only. Stop distance, target, position
size, the fee floor and the reward check all come from the same ``pine_strategy``
helpers the EMA20/50 system uses, so every guardrail that was tested against that
system applies here unchanged. ``trail`` is carried through to the dashboard for
display, but it is not used as the live stop: it can sit a long way from price after
a strong run, and sizing off it would make risk per trade wander.

ATR note: ``nLoss`` uses ATR(UT_ATR_PERIOD), default 10, matching the chart. Risk
geometry keeps using ATR(PINE_ATR_LEN), default 14, so stops stay comparable to the
tested build. Both are computed in enrich().
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import settings as S
from indicators import atr


def heikin_ashi(df: pd.DataFrame) -> pd.DataFrame:
    """Standard Heikin Ashi transform.

    The Pine offers this behind the "Signals from Heikin Ashi Candles" toggle. Be
    aware of what it does: HA close is a 4-bar-ish average, so it smooths away the
    exact noise that costs money live. Backtests flatter it badly. Off by default.
    """
    ha = pd.DataFrame(index=df.index)
    ha["close"] = (df["open"] + df["high"] + df["low"] + df["close"]) / 4
    opens = np.empty(len(df))
    if len(df):
        opens[0] = (df["open"].iloc[0] + df["close"].iloc[0]) / 2
        c = ha["close"].to_numpy()
        for i in range(1, len(df)):
            opens[i] = (opens[i - 1] + c[i - 1]) / 2
    ha["open"] = opens
    ha["high"] = pd.concat([df["high"], ha["open"], ha["close"]], axis=1).max(axis=1)
    ha["low"] = pd.concat([df["low"], ha["open"], ha["close"]], axis=1).min(axis=1)
    return ha


def _trail(src: np.ndarray, nloss: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The recursive ATR trailing stop and its direction state.

    Sequential by nature - each bar depends on the previous line - so this is a plain
    loop, not a vectorised expression. Returns (trail, state) where state is +1 while
    price is above the line and -1 while it is below.
    """
    n = len(src)
    trail = np.full(n, np.nan)
    state = np.zeros(n, dtype=int)
    prev = np.nan
    prev_state = 0
    for i in range(n):
        s, loss = src[i], nloss[i]
        if not np.isfinite(s) or not np.isfinite(loss):
            continue
        if not np.isfinite(prev):
            # First usable bar: seed the line on the side price is already on.
            prev = s - loss
            prev_state = 1
            trail[i], state[i] = prev, prev_state
            continue
        prev_src = src[i - 1] if i else s
        if s > prev and np.isfinite(prev_src) and prev_src > prev:
            cur = max(prev, s - loss)
        elif s < prev and np.isfinite(prev_src) and prev_src < prev:
            cur = min(prev, s + loss)
        elif s > prev:
            cur = s - loss
        else:
            cur = s + loss
        prev = cur
        prev_state = 1 if s > cur else -1
        trail[i], state[i] = cur, prev_state
    return trail, state


def enrich(df: pd.DataFrame) -> pd.DataFrame:
    """Add UT Bot columns. Mirrors pine_strategy.enrich()'s contract: the engine and
    the backtester both expect long_sig / short_sig / atr on the returned frame."""
    d = df.copy()
    src_df = heikin_ashi(d) if S.ut_use_ha else d
    d["ut_src"] = src_df["close"]
    # nLoss uses the chart's ATR period; risk sizing keeps the tested ATR length.
    d["ut_atr"] = atr(src_df["high"], src_df["low"], src_df["close"], S.ut_atr_period)
    d["atr"] = atr(d["high"], d["low"], d["close"], S.pine_atr_len)
    nloss = (S.ut_key_value * d["ut_atr"]).to_numpy()
    trail, state = _trail(d["ut_src"].to_numpy(), nloss)
    d["ut_trail"] = trail
    d["ut_state"] = state
    prev_src = d["ut_src"].shift(1)
    prev_trail = d["ut_trail"].shift(1)
    # crossover(src, trail) / crossover(trail, src), Pine semantics.
    cross_up = (d["ut_src"] > d["ut_trail"]) & (prev_src <= prev_trail)
    cross_dn = (d["ut_trail"] > d["ut_src"]) & (prev_trail <= prev_src)
    valid = d[["ut_src", "ut_trail", "ut_atr", "atr"]].notna().all(axis=1) & prev_trail.notna()
    d["long_sig"] = cross_up & valid
    d["short_sig"] = cross_dn & valid
    return d


def last_bar(d: pd.DataFrame) -> dict:
    """Signal + display payload for the newest closed bar.

    ``checks`` keeps the same three-slot shape the dashboard already renders for the
    Pine source, so the UI needs no special case: trend (which side of the line price
    sits on), cross (did it flip on this bar), and distance (how far the line is, as a
    share of the nLoss band - a flip that happens right on top of the line is the one
    most likely to flip straight back).
    """
    r = d.iloc[-1]
    src, trail = float(r["ut_src"]), float(r["ut_trail"])
    band = float(S.ut_key_value * r["ut_atr"]) or 1.0
    gap = abs(src - trail) / band
    long_c = {"trend": bool(r["ut_state"] == 1), "cross": bool(r["long_sig"]),
              "distance": bool(gap >= S.ut_min_gap_frac)}
    short_c = {"trend": bool(r["ut_state"] == -1), "cross": bool(r["short_sig"]),
               "distance": bool(gap >= S.ut_min_gap_frac)}
    shown, direction = ((long_c, "long") if sum(long_c.values()) >= sum(short_c.values())
                        else (short_c, "short"))
    return {
        "long": bool(r["long_sig"]), "short": bool(r["short_sig"]),
        "state": int(r["ut_state"]),
        "close": float(r["close"]), "src": src, "trail": trail, "gap": gap,
        "atr": float(r["atr"]), "ut_atr": float(r["ut_atr"]),
        "checks": {**shown, "_dir": direction},
    }


def simulate(d: pd.DataFrame) -> list[dict]:
    """Draw the chart's own always-in behaviour for the dashboard markers.

    Deliberately NOT the bot's behaviour: the bot applies stops, targets, the loss cap
    and every entry gate on top. Divergence between these arrows and the actual fill
    dots is expected and is the point of plotting both.
    """
    out: list[dict] = []
    pos = 0
    for ts, r in d.iterrows():
        t = int(ts.timestamp() * 1000)
        if r["long_sig"] and pos != 1:
            if pos == -1:
                out.append({"time": t, "kind": "EXIT", "side": pos, "reason": "ut_flip",
                            "price": float(r["close"])})
            pos = 1
            out.append({"time": t, "kind": "BUY", "side": 1, "price": float(r["close"]),
                        "trail": float(r["ut_trail"])})
        elif r["short_sig"] and pos != -1:
            if pos == 1:
                out.append({"time": t, "kind": "EXIT", "side": pos, "reason": "ut_flip",
                            "price": float(r["close"])})
            pos = -1
            out.append({"time": t, "kind": "SELL", "side": -1, "price": float(r["close"]),
                        "trail": float(r["ut_trail"])})
    return out
