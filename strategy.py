"""Signal engine. Evaluated only on CLOSED bars, so signals never repaint.

Long setup (short is the mirror image):
  1. Trend:     EMA20 > EMA50 and EMA50 rising over the last 3 bars
  2. HTF trend: higher-timeframe close > HTF EMA50
  3. Pullback:  one of the last 2 bars dipped to within 0.25 ATR of EMA20
  4. Trigger:   last bar closed back above EMA20 as a bullish candle
  5. Momentum:  RSI14 between 45 and 65
  6. Volume:    last bar volume > 1.2 x SMA20 of the previous 20 bars
  7. Volatility: ATR14 between ATR_PCT_MIN% and ATR_PCT_MAX% of price
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from config import settings as S
from indicators import atr, ema, resample, rsi, sma


@dataclass
class Signal:
    side: str               # "BUY" | "SELL" | "NEUTRAL"
    price: float = 0.0
    atr: float = 0.0
    checks: dict = field(default_factory=dict)
    values: dict = field(default_factory=dict)


def enrich(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ema_f"] = ema(df["close"], S.ema_fast)
    df["ema_s"] = ema(df["close"], S.ema_slow)
    df["rsi"] = rsi(df["close"], S.rsi_len)
    df["atr"] = atr(df["high"], df["low"], df["close"], S.atr_len)
    df["vol_sma"] = sma(df["volume"], S.vol_sma_len).shift(1)
    return df


def htf_bias(df: pd.DataFrame) -> int:
    """+1 bullish, -1 bearish, 0 unknown, using completed higher-timeframe bars."""
    if S.htf_min == S.timeframe_min:
        h = df
    else:
        h = resample(df[["open", "high", "low", "close", "volume"]], S.htf_min)
    if len(h) < S.ema_slow + 1:
        return 0
    e = ema(h["close"], S.ema_slow)
    c, v = h["close"].iloc[-1], e.iloc[-1]
    return 1 if c > v else -1 if c < v else 0


def evaluate(df: pd.DataFrame) -> Signal:
    min_bars = max(S.ema_slow, S.vol_sma_len, S.atr_len) + 5
    if df is None or len(df) < min_bars:
        return Signal("NEUTRAL", checks={"warming_up": False})
    d = enrich(df)
    last, prev = d.iloc[-1], d.iloc[-2]
    a = float(last["atr"])
    price = float(last["close"])
    if pd.isna(a) or pd.isna(last["ema_s"]) or pd.isna(last["vol_sma"]):
        return Signal("NEUTRAL", checks={"warming_up": False})
    bias = htf_bias(df)
    atr_pct = a / price * 100
    slope = float(d["ema_s"].iloc[-1] - d["ema_s"].iloc[-4])
    tol = S.pullback_atr * a
    vol_ok = bool(last["volume"] > S.vol_mult * last["vol_sma"])
    atr_ok = S.atr_pct_min <= atr_pct <= S.atr_pct_max
    values = {"ema20": float(last["ema_f"]), "ema50": float(last["ema_s"]), "rsi": float(last["rsi"]),
              "atr": a, "atr_pct": atr_pct, "vol": float(last["volume"]), "vol_sma": float(last["vol_sma"]),
              "htf": bias}

    long_c = {
        "trend": bool(last["ema_f"] > last["ema_s"] and slope > 0),
        "htf": bias == 1,
        "pullback": bool(min(last["low"], prev["low"]) <= last["ema_f"] + tol),
        "trigger": bool(last["close"] > last["ema_f"] and last["close"] > last["open"]),
        "rsi": bool(S.rsi_long_min <= last["rsi"] <= S.rsi_long_max),
        "volume": vol_ok, "volatility": atr_ok,
    }
    short_c = {
        "trend": bool(last["ema_f"] < last["ema_s"] and slope < 0),
        "htf": bias == -1,
        "pullback": bool(max(last["high"], prev["high"]) >= last["ema_f"] - tol),
        "trigger": bool(last["close"] < last["ema_f"] and last["close"] < last["open"]),
        "rsi": bool(S.rsi_short_min <= last["rsi"] <= S.rsi_short_max),
        "volume": vol_ok, "volatility": atr_ok,
    }
    if all(long_c.values()):
        return Signal("BUY", price, a, long_c, values)
    if all(short_c.values()):
        return Signal("SELL", price, a, short_c, values)
    # show whichever direction is closer to triggering
    shown = long_c if sum(long_c.values()) >= sum(short_c.values()) else short_c
    shown = {**shown, "_dir": "long" if shown is long_c else "short"}
    return Signal("NEUTRAL", price, a, shown, values)



def directional_quality(df: pd.DataFrame, side: int) -> tuple[dict, dict]:
    """Return the built-in 7 quality checks for an explicitly requested side.

    This is used as an adaptive guard around Pine entries after a symbol has
    recently produced a failed same-side trade. It does not replace the Pine
    signal; it only asks for stronger market context before re-entry.
    """
    min_bars = max(S.ema_slow, S.vol_sma_len, S.atr_len) + 5
    if df is None or len(df) < min_bars:
        return {"warming_up": False}, {}
    d = enrich(df)
    last, prev = d.iloc[-1], d.iloc[-2]
    a = float(last["atr"])
    price = float(last["close"])
    if pd.isna(a) or pd.isna(last["ema_s"]) or pd.isna(last["vol_sma"]):
        return {"warming_up": False}, {}
    bias = htf_bias(df)
    atr_pct = a / price * 100
    slope = float(d["ema_s"].iloc[-1] - d["ema_s"].iloc[-4])
    tol = S.pullback_atr * a
    vol_ok = bool(last["volume"] > S.vol_mult * last["vol_sma"])
    atr_ok = S.atr_pct_min <= atr_pct <= S.atr_pct_max
    values = {"ema20": float(last["ema_f"]), "ema50": float(last["ema_s"]), "rsi": float(last["rsi"]),
              "atr": a, "atr_pct": atr_pct, "vol": float(last["volume"]), "vol_sma": float(last["vol_sma"]),
              "htf": bias}
    if side > 0:
        checks = {
            "trend": bool(last["ema_f"] > last["ema_s"] and slope > 0),
            "htf": bias == 1,
            "pullback": bool(min(last["low"], prev["low"]) <= last["ema_f"] + tol),
            "trigger": bool(last["close"] > last["ema_f"] and last["close"] > last["open"]),
            "rsi": bool(S.rsi_long_min <= last["rsi"] <= S.rsi_long_max),
            "volume": vol_ok, "volatility": atr_ok,
        }
    else:
        checks = {
            "trend": bool(last["ema_f"] < last["ema_s"] and slope < 0),
            "htf": bias == -1,
            "pullback": bool(max(last["high"], prev["high"]) >= last["ema_f"] - tol),
            "trigger": bool(last["close"] < last["ema_f"] and last["close"] < last["open"]),
            "rsi": bool(S.rsi_short_min <= last["rsi"] <= S.rsi_short_max),
            "volume": vol_ok, "volatility": atr_ok,
        }
    return checks, values

def structural_exit(df: pd.DataFrame, side: int) -> bool:
    """Trend reversal exit: a closed bar on the wrong side of EMA50."""
    if df is None or len(df) < S.ema_slow + 2:
        return False
    e = ema(df["close"], S.ema_slow).iloc[-1]
    c = df["close"].iloc[-1]
    return bool(c < e) if side > 0 else bool(c > e)


def current_atr(df: pd.DataFrame) -> float:
    if df is None or len(df) < S.atr_len + 2:
        return 0.0
    v = atr(df["high"], df["low"], df["close"], S.atr_len).iloc[-1]
    return 0.0 if pd.isna(v) else float(v)
