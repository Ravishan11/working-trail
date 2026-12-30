"""AMD + Volume market-structure context for entries.

This is deliberately a context brain, not a standalone signal generator. It looks
for consolidation (Accumulation), liquidity sweeps/reclaims (Manipulation), and
volume-backed expansion (Distribution). "Volume delta" here is a transparent
OHLCV proxy based on where each candle closes in its range; it is NOT exchange
aggressor-side/order-flow delta.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import math
import pandas as pd

from config import settings as S
from indicators import atr


@dataclass
class StructureContext:
    state: str
    bias: int
    score: int
    max_score: int
    supportive: bool
    strong_opposite: bool
    reasons: list[str]
    values: dict

    def to_dict(self) -> dict:
        return asdict(self)


def _finite(x, default=0.0):
    try:
        x = float(x)
        return x if math.isfinite(x) else default
    except Exception:
        return default


def evaluate(df: pd.DataFrame, side: int) -> StructureContext:
    if not S.amd_enabled or side == 0 or df is None:
        return StructureContext("OFF", 0, 0, 4, False, False, [], {})
    need = max(S.amd_range_bars + S.amd_sweep_lookback + 2,
               S.amd_volume_sma_len + 2, S.amd_atr_len + 3)
    if len(df) < need:
        return StructureContext("WARMING", 0, 0, 4, False, False,
                                [f"need {need} closed bars"], {})

    d = df.copy()
    a = atr(d["high"], d["low"], d["close"], S.amd_atr_len)
    atr_now = _finite(a.iloc[-1])
    last = d.iloc[-1]
    close = _finite(last["close"])

    # Reference range ends before the recent manipulation/expansion window.
    end = len(d) - S.amd_sweep_lookback
    start = max(0, end - S.amd_range_bars)
    base = d.iloc[start:end]
    recent = d.iloc[end:]
    hi, lo = _finite(base["high"].max()), _finite(base["low"].min())
    width = max(0.0, hi - lo)
    range_atr = width / atr_now if atr_now > 0 else 999.0
    consolidation = bool(atr_now > 0 and range_atr <= S.amd_max_range_atr)

    vol_hist = d["volume"].iloc[-(S.amd_volume_sma_len + 1):-1]
    vol_avg = _finite(vol_hist.mean())
    rvol = _finite(last["volume"]) / vol_avg if vol_avg > 0 else 0.0

    # Signed volume proxy: + when close is near high, - when close is near low.
    delta_slice = d.iloc[-S.amd_delta_lookback:]
    rng = (delta_slice["high"] - delta_slice["low"]).clip(lower=max(abs(close), 1.0) * 1e-12)
    pressure = (2.0 * ((delta_slice["close"] - delta_slice["low"]) / rng) - 1.0).clip(-1, 1)
    signed = pressure * delta_slice["volume"]
    total = _finite(delta_slice["volume"].sum())
    delta_ratio = _finite(signed.sum()) / total if total > 0 else 0.0

    sweep_buf = atr_now * S.amd_sweep_buffer_atr
    break_buf = atr_now * S.amd_breakout_buffer_atr
    swept_low = bool((recent["low"] < lo - sweep_buf).any())
    swept_high = bool((recent["high"] > hi + sweep_buf).any())
    reclaim_long = swept_low and close > lo
    reclaim_short = swept_high and close < hi
    breakout_long = close > hi + break_buf
    breakout_short = close < lo - break_buf
    volume_hot = rvol >= S.amd_min_rvol
    delta_long = delta_ratio >= S.amd_min_delta_ratio
    delta_short = delta_ratio <= -S.amd_min_delta_ratio

    want_long = side > 0
    reclaim_ok = reclaim_long if want_long else reclaim_short
    breakout_ok = breakout_long if want_long else breakout_short
    delta_ok = delta_long if want_long else delta_short
    opposite_reclaim = reclaim_short if want_long else reclaim_long
    opposite_breakout = breakout_short if want_long else breakout_long
    opposite_delta = delta_short if want_long else delta_long

    score = int(consolidation) + int(reclaim_ok or breakout_ok) + int(volume_hot) + int(delta_ok)
    supportive = score >= 2 and (reclaim_ok or breakout_ok or delta_ok)
    # Avoid recreating the old over-strict blocker: only veto when actual structure
    # has broken/reclaimed the other way AND both volume and delta agree with it.
    strong_opposite = bool(S.amd_block_strong_opposite and
                           (opposite_reclaim or opposite_breakout) and volume_hot and opposite_delta)

    if strong_opposite:
        state = "OPPOSITE_DISTRIBUTION"
        bias = -side
    elif breakout_ok and volume_hot:
        state = "DISTRIBUTION"
        bias = side
    elif reclaim_ok:
        state = "MANIPULATION_RECLAIM"
        bias = side
    elif consolidation:
        state = "ACCUMULATION"
        bias = side if delta_ok else (-side if opposite_delta else 0)
    else:
        state = "NEUTRAL"
        bias = side if delta_ok else (-side if opposite_delta else 0)

    reasons = []
    if consolidation: reasons.append(f"consolidation {range_atr:.2f} ATR")
    if reclaim_ok: reasons.append("liquidity sweep + reclaim supports signal")
    if breakout_ok: reasons.append("range expansion supports signal")
    if volume_hot: reasons.append(f"RVOL {rvol:.2f}x")
    if delta_ok: reasons.append(f"volume-delta proxy {delta_ratio:+.2f}")
    if strong_opposite: reasons.append("strong opposite AMD/volume structure")
    if not reasons: reasons.append("no clear AMD structure")

    return StructureContext(state, bias, score, 4, supportive, strong_opposite, reasons, {
        "range_high": hi, "range_low": lo, "range_atr": range_atr, "atr": atr_now,
        "rvol": rvol, "delta_ratio": delta_ratio, "swept_low": swept_low,
        "swept_high": swept_high, "reclaim_long": reclaim_long, "reclaim_short": reclaim_short,
        "breakout_long": breakout_long, "breakout_short": breakout_short,
        "volume_hot": volume_hot,
    })
