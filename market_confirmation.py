"""Volume + live order-book confirmation for entry selection.

This module deliberately treats candle-derived buy/sell pressure as a proxy, not
true aggressor-side volume. Live CoinDCX depth is used only as confirmation: it
can strengthen or veto a setup when fresh, but stale/missing depth never invents
values and can fail open according to configuration.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import pandas as pd

from config import settings as S
from market_data import OrderBook


@dataclass
class Confirmation:
    allow: bool
    score: int
    max_score: int
    reasons: list[str]
    values: dict

    def to_dict(self) -> dict:
        return asdict(self)


def _volume_stats(df: pd.DataFrame, side: int) -> dict:
    if df is None or len(df) < S.confirm_volume_sma_len + 2:
        return {"available": False}
    last = df.iloc[-1]
    hist = df["volume"].iloc[-(S.confirm_volume_sma_len + 1):-1]
    avg = float(hist.mean()) if len(hist) else 0.0
    vol = float(last["volume"])
    rel = vol / avg if avg > 0 else 0.0
    hi, lo, close = float(last["high"]), float(last["low"]), float(last["close"])
    rng = max(hi - lo, max(abs(close), 1.0) * 1e-12)
    # -1 = close at candle low, +1 = close at candle high.
    pressure = max(-1.0, min(1.0, 2.0 * ((close - lo) / rng) - 1.0))
    directional = pressure * (1 if side > 0 else -1)
    return {
        "available": True,
        "volume": vol,
        "volume_sma": avg,
        "relative_volume": rel,
        "candle_pressure": pressure,
        "directional_pressure": directional,
    }


def evaluate(df: pd.DataFrame, book: OrderBook, side: int) -> Confirmation:
    """Score a valid strategy signal with volume/pressure/depth evidence.

    Score components (0..3):
      1) relative closed-bar volume is healthy,
      2) candle close-location pressure supports the direction,
      3) fresh top-book depth imbalance supports the direction.

    This is not an independent strategy. The caller should invoke it only after
    the existing strategy has produced BUY/SELL.
    """
    v = _volume_stats(df, side)
    depth = book.depth_metrics(S.confirm_depth_levels)
    depth_fresh = bool(depth.get("available") and book.age() <= S.stale_book_sec)

    score = 0
    max_score = 2 + (1 if depth_fresh else 0)
    reasons: list[str] = []

    rel_ok = bool(v.get("available") and v["relative_volume"] >= S.confirm_min_relative_volume)
    press_ok = bool(v.get("available") and v["directional_pressure"] >= S.confirm_min_pressure)
    if rel_ok:
        score += 1
        reasons.append(f"relative volume {v['relative_volume']:.2f}x")
    if press_ok:
        score += 1
        reasons.append(f"directional candle pressure {v['directional_pressure']:+.2f}")

    depth_dir = None
    depth_ok = False
    depth_notional = 0.0
    if depth_fresh:
        depth_dir = float(depth["imbalance"]) * (1 if side > 0 else -1)
        # Nov25_fix: entry depth floor uses the stricter of the original confirm
        # threshold and ENTRY_MIN_DEPTH_IMBALANCE (when set > 0).
        need_imb = max(float(S.confirm_min_depth_imbalance),
                       float(getattr(S, "entry_min_depth_imbalance", 0) or 0))
        depth_ok = depth_dir >= need_imb
        if depth_ok:
            score += 1
            reasons.append(f"depth imbalance {depth_dir:+.2f}")
        depth_notional = float(depth.get("bid_notional") or 0) + float(depth.get("ask_notional") or 0)
    else:
        reasons.append("depth unavailable/stale")

    strong_adverse_volume = bool(
        v.get("available")
        and v["relative_volume"] >= S.confirm_adverse_relative_volume
        and v["directional_pressure"] <= -abs(S.confirm_adverse_pressure)
    )
    strong_adverse_depth = bool(
        depth_fresh and depth_dir is not None
        and depth_dir <= -abs(S.confirm_adverse_depth_imbalance)
    )

    # A hard veto needs agreement from both independent evidence families.
    # One noisy/spoofable order-book snapshot is never enough by itself.
    adverse_veto = S.confirm_block_strong_adverse and strong_adverse_volume and strong_adverse_depth

    # Nov25_fix: hard reject when fresh book is thinner than ENTRY_MIN_BOOK_DEPTH_USDT
    # or directional imbalance is against the trade beyond the entry floor.
    thin_book = False
    min_depth = float(getattr(S, "entry_min_book_depth_usdt", 0) or 0)
    if depth_fresh and min_depth > 0 and depth_notional < min_depth:
        thin_book = True
        reasons.append(f"thin book ${depth_notional:,.0f} < ${min_depth:,.0f}")
    weak_depth = False
    entry_imb = float(getattr(S, "entry_min_depth_imbalance", 0) or 0)
    if depth_fresh and entry_imb > 0 and depth_dir is not None and depth_dir < entry_imb:
        weak_depth = True
        reasons.append(f"depth imbalance {depth_dir:+.2f} < entry floor {entry_imb:+.2f}")

    required = max(0, S.confirm_min_score)
    insufficient = score < required
    if not depth_fresh and S.confirm_fail_open_stale_depth:
        # Missing depth should not turn a previously working bot off. Closed-bar
        # volume/pressure can still satisfy the normal minimum score.
        pass

    allow = not adverse_veto and not insufficient and not thin_book and not weak_depth
    if adverse_veto:
        reasons.append("strong volume + depth disagreement")
    elif insufficient:
        reasons.append(f"confirmation score {score}/{max_score}, need {required}")

    values = {
        **v,
        "depth_fresh": depth_fresh,
        "depth_age_sec": round(book.age(), 3),
        "depth_imbalance": depth.get("imbalance"),
        "directional_depth": depth_dir,
        "bid_notional": depth.get("bid_notional"),
        "ask_notional": depth.get("ask_notional"),
        "spread_pct": depth.get("spread_pct"),
        "strong_adverse_volume": strong_adverse_volume,
        "strong_adverse_depth": strong_adverse_depth,
    }
    return Confirmation(allow=allow, score=score, max_score=max_score, reasons=reasons, values=values)
