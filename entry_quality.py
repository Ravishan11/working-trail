"""Entry-quality gate focused on reducing NULL_ENTRY trades.

A NULL_ENTRY is a trade that fires but never achieves positive NET excursion before
being cut. The gate does not add another indicator. It combines evidence already
computed by ASTRA at the signal bar:

  1) directional candle body has enough expansion versus ATR,
  2) closed-bar candle pressure supports the signal,
  3) relative volume is healthy,
  4) fresh live depth supports the signal when available,
  5) AMD/volume structure shows directional intent.

The score is intentionally adaptive: stale depth reduces the available maximum and
is not treated as a failure. Entries in the middle of an accumulation/range need
stronger confirmation because those were a common source of zero-excursion trades.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import math
import pandas as pd

from config import settings as S


@dataclass
class EntryQuality:
    allow: bool
    score: int
    max_score: int
    required: int
    midrange: bool
    intent_count: int
    reasons: list[str]
    values: dict

    def to_dict(self) -> dict:
        return asdict(self)


def _f(v, default=0.0):
    try:
        x = float(v)
        return x if math.isfinite(x) else default
    except Exception:
        return default


def evaluate(df: pd.DataFrame, side: int, conf=None, amd=None) -> EntryQuality:
    if not S.entry_quality_enabled or side == 0:
        return EntryQuality(True, 0, 0, 0, False, 0, ["gate off"], {})
    if df is None or len(df) < 2:
        return EntryQuality(False, 0, 0, S.entry_quality_min_score, False, 0,
                            ["quality context warming up"], {})

    last = df.iloc[-1]
    close = _f(last.get("close"))
    open_ = _f(last.get("open"))
    atr_now = _f(getattr(amd, "values", {}).get("atr") if amd else 0.0)
    if atr_now <= 0 and len(df) >= 15:
        # Lightweight ATR fallback, only if AMD context is unavailable.
        tr = pd.concat([
            (df["high"] - df["low"]).abs(),
            (df["high"] - df["close"].shift(1)).abs(),
            (df["low"] - df["close"].shift(1)).abs(),
        ], axis=1).max(axis=1)
        atr_now = _f(tr.rolling(14).mean().iloc[-1])

    direction = 1 if side > 0 else -1
    body_dir = (close - open_) * direction
    body_atr = body_dir / atr_now if atr_now > 0 else 0.0
    body_ok = body_dir > 0 and body_atr >= S.entry_quality_min_body_atr

    cv = getattr(conf, "values", {}) or {}
    rel = _f(cv.get("relative_volume"))
    press = _f(cv.get("directional_pressure"))
    depth_fresh = bool(cv.get("depth_fresh"))
    depth_dir = cv.get("directional_depth")
    depth_dir = _f(depth_dir) if depth_dir is not None else None

    volume_ok = bool(cv.get("available") and rel >= S.confirm_min_relative_volume)
    pressure_ok = bool(cv.get("available") and press >= S.confirm_min_pressure)
    depth_ok = bool(depth_fresh and depth_dir is not None and depth_dir >= S.confirm_min_depth_imbalance)

    av = getattr(amd, "values", {}) or {}
    amd_supportive = bool(getattr(amd, "supportive", False))
    if side > 0:
        structure_event = bool(av.get("breakout_long") or av.get("reclaim_long"))
        delta_ok = _f(av.get("delta_ratio")) >= S.amd_min_delta_ratio
    else:
        structure_event = bool(av.get("breakout_short") or av.get("reclaim_short"))
        delta_ok = _f(av.get("delta_ratio")) <= -S.amd_min_delta_ratio
    amd_intent = bool(amd_supportive or structure_event or delta_ok)

    state = str(getattr(amd, "state", "") or "")
    midrange = bool(state in ("ACCUMULATION", "NEUTRAL") and not structure_event)

    # Five possible evidence families. Missing/stale depth is removed from max score
    # rather than counted as a negative signal.
    score = int(body_ok) + int(pressure_ok) + int(volume_ok) + int(amd_intent)
    max_score = 4
    if depth_fresh:
        score += int(depth_ok)
        max_score += 1

    required = min(max_score, S.entry_quality_midrange_min_score if midrange else S.entry_quality_min_score)
    intent_count = int(body_ok) + int(pressure_ok) + int(depth_ok) + int(structure_event)

    reasons: list[str] = []
    if body_ok:
        reasons.append(f"body expansion {body_atr:.2f} ATR")
    else:
        reasons.append(f"weak body expansion {body_atr:.2f} ATR")
    if pressure_ok:
        reasons.append(f"candle pressure {press:+.2f}")
    if volume_ok:
        reasons.append(f"RVOL {rel:.2f}x")
    if depth_fresh:
        reasons.append(f"depth {'supports' if depth_ok else 'does not support'} {depth_dir:+.2f}")
    else:
        reasons.append("depth stale/unavailable")
    if amd_intent:
        reasons.append(f"AMD intent {state or 'context'}")
    elif midrange:
        reasons.append("mid-range/no AMD expansion")

    strong_opposite = bool(getattr(amd, "strong_opposite", False))
    enough_score = score >= required
    enough_intent = (intent_count >= 1) if S.entry_quality_require_intent else True
    allow = bool(not strong_opposite and enough_score and enough_intent)

    if strong_opposite:
        reasons.append("strong opposite structure")
    if not enough_score:
        reasons.append(f"entry quality {score}/{max_score}, need {required}")
    if not enough_intent:
        reasons.append("no immediate directional intent")

    return EntryQuality(allow, score, max_score, required, midrange, intent_count, reasons, {
        "body_atr": body_atr,
        "body_ok": body_ok,
        "relative_volume": rel,
        "pressure": press,
        "depth_fresh": depth_fresh,
        "directional_depth": depth_dir,
        "volume_ok": volume_ok,
        "pressure_ok": pressure_ok,
        "depth_ok": depth_ok,
        "amd_intent": amd_intent,
        "structure_event": structure_event,
        "amd_state": state,
    })
