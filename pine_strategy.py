"""Python port of the TradingView script "CoinDCX Intraday Signals v2 (long + short)".

Rules are identical to pine/coindcx_signals_v2.pine, evaluated on CLOSED bars:

  BUY  : (EMA20 crosses over EMA50  OR  EMA20 > EMA50 and close crosses over EMA20)
         and 45 <= RSI14 <= 65
  SELL : (EMA20 crosses under EMA50 OR  EMA20 < EMA50 and close crosses under EMA20)
         and 35 <= RSI14 <= 55
  Stop 1.5 x ATR14, target 3 x ATR14 (2R). At +1R the stop moves to entry +/- 0.2%.
  Exit on: stop, target, opposite signal (then reverse), EMA20/50 cross against the
  trade, or (after breakeven) a close back through EMA20.

Two guardrails are added on top of the chart (see levels()): the stop distance is
clamped between MIN_STOP_PCT and MAX_STOP_PCT of price, and a trade is skipped if
its target is not at least MIN_REWARD_FEE_MULT x the round-trip trading cost.
"""
from __future__ import annotations

import pandas as pd

import risk_manager as rm
from config import settings as S
from indicators import atr, ema, rsi


def enrich(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["fast"] = ema(d["close"], S.pine_ema_fast)
    d["slow"] = ema(d["close"], S.pine_ema_slow)
    d["rsi"] = rsi(d["close"], S.pine_rsi_len)
    d["atr"] = atr(d["high"], d["low"], d["close"], S.pine_atr_len)
    fp, sp, cp = d["fast"].shift(1), d["slow"].shift(1), d["close"].shift(1)
    # Pine: ta.crossover(a, b) == a > b and a[1] <= b[1]
    d["x_up_slow"] = (d["fast"] > d["slow"]) & (fp <= sp)
    d["x_dn_slow"] = (d["fast"] < d["slow"]) & (fp >= sp)
    d["x_up_fast"] = (d["close"] > d["fast"]) & (cp <= fp)
    d["x_dn_fast"] = (d["close"] < d["fast"]) & (cp >= fp)
    rsi_long = d["rsi"].between(S.pine_rsi_long_min, S.pine_rsi_long_max)
    rsi_short = d["rsi"].between(S.pine_rsi_short_min, S.pine_rsi_short_max)
    valid = d[["fast", "slow", "rsi", "atr"]].notna().all(axis=1) & fp.notna() & sp.notna()
    d["long_sig"] = (d["x_up_slow"] | ((d["fast"] > d["slow"]) & d["x_up_fast"])) & rsi_long & valid
    d["short_sig"] = (d["x_dn_slow"] | ((d["fast"] < d["slow"]) & d["x_dn_fast"])) & rsi_short & valid
    return d


def last_bar(d: pd.DataFrame) -> dict:
    r = d.iloc[-1]
    long_c = {"trend": bool(r["fast"] > r["slow"]), "cross": bool(r["x_up_slow"] or r["x_up_fast"]),
              "rsi": bool(S.pine_rsi_long_min <= r["rsi"] <= S.pine_rsi_long_max)}
    short_c = {"trend": bool(r["fast"] < r["slow"]), "cross": bool(r["x_dn_slow"] or r["x_dn_fast"]),
               "rsi": bool(S.pine_rsi_short_min <= r["rsi"] <= S.pine_rsi_short_max)}
    if r["x_up_slow"]:
        long_c["trend"] = True
    if r["x_dn_slow"]:
        short_c["trend"] = True
    shown, direction = (long_c, "long") if sum(long_c.values()) >= sum(short_c.values()) else (short_c, "short")
    return {
        "long": bool(r["long_sig"]), "short": bool(r["short_sig"]),
        "x_up_slow": bool(r["x_up_slow"]), "x_dn_slow": bool(r["x_dn_slow"]),
        "close": float(r["close"]), "fast": float(r["fast"]), "slow": float(r["slow"]),
        "rsi": float(r["rsi"]), "atr": float(r["atr"]),
        "checks": {**shown, "_dir": direction},
    }


def levels(entry: float, side: int, atr_value: float, fee_rate: float = 0.0) -> tuple[float, float, float]:
    """Returns (stop, target, stop_distance). Target keeps the chart's reward:risk
    (3 ATR / 1.5 ATR = 2R) even when the stop is clamped.

    Oct06 NullTradeFix: when ``fee_rate`` is supplied the stop is also widened so the
    round trip stays a small share of risk (see risk_manager.apply_fee_floor). The
    same distance is used for sizing and for the live stop, so the two cannot drift
    apart. The target scales with the widened stop, keeping the 2R geometry intact.
    """
    raw = S.pine_sl_atr * atr_value
    dist = min(max(raw, entry * S.min_stop_pct / 100), entry * S.max_stop_pct / 100)
    if fee_rate:
        dist = rm.apply_fee_floor(entry, dist, fee_rate)
    rr = S.pine_tp_atr / S.pine_sl_atr
    return entry - side * dist, entry + side * dist * rr, dist


def fee_share_ok(entry: float, stop_dist: float, fee_rate: float) -> tuple[bool, float]:
    """Re-exported for the engine: is the round trip a workable share of risk?"""
    return rm.fee_share_ok(entry, stop_dist, fee_rate)


def reward_ok(entry: float, target: float, fee_rate: float) -> tuple[bool, float]:
    """Target move must pay for fees several times over."""
    reward_pct = abs(target - entry) / entry * 100
    round_trip_pct = 2 * fee_rate * 100
    return reward_pct >= S.min_reward_fee_mult * round_trip_pct, reward_pct


def be_stop(entry: float, side: int) -> float:
    return entry * (1 + side * S.pine_be_fee_buf_pct / 100)


def simulate(d: pd.DataFrame, fee_rate: float = 0.075 / 100 * 1.18) -> list[dict]:
    """Run the chart's own position logic over history, exactly like TradingView
    draws it (bar-close evaluation). Used for chart markers and parity checks."""
    out: list[dict] = []
    pos, entry, sl, tp, dist, be = 0, 0.0, 0.0, 0.0, 0.0, False
    for ts, r in d.iterrows():
        t = int(ts.timestamp() * 1000)
        if pos != 0:
            hit_sl = r["low"] <= sl if pos == 1 else r["high"] >= sl
            hit_tp = r["high"] >= tp if pos == 1 else r["low"] <= tp
            opp = r["short_sig"] if pos == 1 else r["long_sig"]
            flip = r["x_dn_slow"] if pos == 1 else r["x_up_slow"]
            lock = be and (r["close"] < r["fast"] if pos == 1 else r["close"] > r["fast"])
            reason = ("stop" if hit_sl else "target" if hit_tp else "reverse" if opp else
                      "trend_flip" if flip else "profit_lock" if lock else None)
            if reason:
                out.append({"time": t, "kind": "EXIT", "side": pos, "reason": reason, "price": float(r["close"])})
                pos = 0
            elif not be:
                best = r["high"] - entry if pos == 1 else entry - r["low"]
                if best >= S.pine_be_at_r * dist:
                    sl, be = be_stop(entry, pos), True
        if pos == 0 and (r["long_sig"] or r["short_sig"]):
            side = 1 if r["long_sig"] else -1
            s_, t_, d_ = levels(float(r["close"]), side, float(r["atr"]))
            if not reward_ok(float(r["close"]), t_, fee_rate)[0]:
                continue
            pos, entry, sl, tp, dist = side, float(r["close"]), s_, t_, d_
            be = False
            out.append({"time": t, "kind": "BUY" if pos == 1 else "SELL", "side": pos, "price": entry,
                        "stop": sl, "target": tp})
    return out
