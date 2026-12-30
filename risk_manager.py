"""Position sizing and portfolio-level risk rules."""
from __future__ import annotations

import math
from dataclasses import dataclass

from config import settings as S


@dataclass
class SizeResult:
    ok: bool
    qty: float = 0.0
    leverage: int = 0
    stop: float = 0.0
    risk_inr: float = 0.0
    margin_inr: float = 0.0
    liq_price: float = 0.0
    reason: str = ""


def effective_fee(inst: dict) -> float:
    """Taker fee as a fraction, including GST on the fee."""
    pct = S.taker_fee_pct_override or float(inst.get("taker_fee") or 0.075)
    return pct / 100 * (1 + S.gst_pct / 100)


# ----------------------------------------------------------------- Oct06 NullTradeFix
# Round-trip cost per unit of the instrument. Risk per unit is (stop_dist + this), so
# the fee share of 1R is independent of position size - it is purely a function of how
# tight the stop is relative to the fee. These helpers let the stop be widened until
# the trade is actually survivable.

def round_trip_cost_per_unit(entry: float, fee_rate: float, slippage_pct: float = 0.0) -> float:
    """Entry + exit fee (and both slippage legs) for one unit, in quote currency."""
    return 2 * entry * fee_rate + 2 * entry * (slippage_pct / 100.0)


def fee_share_pct(entry: float, stop_dist: float, fee_rate: float, slippage_pct: float = 0.0) -> float:
    """Round-trip cost as a percentage of planned risk (stop distance + cost)."""
    cost = round_trip_cost_per_unit(entry, fee_rate, slippage_pct)
    denom = stop_dist + cost
    return (cost / denom * 100.0) if denom > 0 else 100.0


def fee_floor_stop_dist(entry: float, fee_rate: float, slippage_pct: float = 0.0) -> float:
    """Smallest stop distance that keeps the round trip within the configured share.

    Solving  cost / (dist + cost) <= f  for dist gives  dist >= cost * (1 - f) / f.
    """
    f = max(1e-9, min(0.99, S.max_fee_share_of_risk_pct / 100.0))
    cost = round_trip_cost_per_unit(entry, fee_rate, slippage_pct)
    return cost * (1.0 - f) / f


def apply_fee_floor(entry: float, stop_dist: float, fee_rate: float, slippage_pct: float = 0.0) -> float:
    """Widen a stop distance so fees are a sane fraction of risk, capped by MAX_STOP_PCT.

    Widening the stop shrinks the position (risk per trade is fixed), so the absolute
    fee paid falls with it. Nothing here increases the money at risk.
    """
    if not S.fee_aware_stop_enabled or entry <= 0 or fee_rate <= 0:
        return stop_dist
    widened = max(stop_dist, fee_floor_stop_dist(entry, fee_rate, slippage_pct))
    return min(widened, entry * S.max_stop_pct / 100.0)


def fee_share_ok(entry: float, stop_dist: float, fee_rate: float,
                 slippage_pct: float = 0.0) -> tuple[bool, float]:
    """False when even a MAX_STOP_PCT stop cannot get fees down to a workable share."""
    share = fee_share_pct(entry, stop_dist, fee_rate, slippage_pct)
    if not S.fee_aware_stop_enabled:
        return True, share
    return share <= S.max_fee_share_of_risk_pct + 1e-9, share


def round_step(value: float, step: float) -> float:
    if not step or step <= 0:
        return value
    return math.floor(value / step + 1e-9) * step


def round_price(value: float, inst: dict) -> float:
    inc = float(inst.get("price_increment") or 0)
    if inc <= 0:
        return value
    decimals = max(0, -int(math.floor(math.log10(inc)))) if inc < 1 else 0
    return round(round(value / inc) * inc, decimals)


def liquidation_price(entry: float, side: int, leverage: float) -> float:
    """Approximate isolated-margin liquidation price (ignores fees/funding)."""
    mmr = S.maint_margin_pct / 100
    return entry * (1 - 1 / leverage + mmr) if side > 0 else entry * (1 + 1 / leverage - mmr)


def size_position(*, equity_inr: float, free_margin_inr: float, entry: float, atr_value: float,
                  side: int, inst: dict, rate: float, slippage_pct: float = 0.0,
                  stop_dist: float | None = None, risk_scale: float = 1.0,
                  size_mult: float = 1.0, leverage_pref: int | None = None) -> SizeResult:
    if atr_value <= 0 or entry <= 0 or rate <= 0:
        return SizeResult(False, reason="missing price/ATR/rate")

    fee = effective_fee(inst)
    stop_dist = stop_dist if stop_dist else S.sl_atr_mult * atr_value
    # Oct06 NullTradeFix: never size a trade whose stop is so tight that the round
    # trip eats most of 1R. Widen first, then refuse if even MAX_STOP_PCT is not enough.
    stop_dist = apply_fee_floor(entry, stop_dist, fee, slippage_pct)
    ok_fee, share = fee_share_ok(entry, stop_dist, fee, slippage_pct)
    if not ok_fee:
        return SizeResult(False, reason=(
            f"round-trip cost is {share:.1f}% of risk, above the "
            f"{S.max_fee_share_of_risk_pct:g}% limit even at a {S.max_stop_pct:g}% stop"))
    stop = round_price(entry - side * stop_dist, inst)
    stop_dist = abs(entry - stop)
    stop_pct = stop_dist / entry
    if stop_dist <= 0:
        return SizeResult(False, reason="stop distance rounded to zero at this price increment")

    # Leverage: highest allowed that keeps liquidation well beyond the stop.
    mmr = S.maint_margin_pct / 100
    max_inst = int(inst.get("max_leverage_long" if side > 0 else "max_leverage_short") or S.leverage)
    safe_cap = 1 / (S.liq_buffer_mult * stop_pct + mmr)
    # Nov25: leverage_pref (ChatGPT's suggestion) replaces DEFAULT_LEVERAGE as the
    # starting point, but LLM_MAX_LEVERAGE, the exchange and the liquidation-safety
    # cap all still apply - a suggestion can never move liquidation closer than the
    # safety rule allows.
    want = S.leverage if not leverage_pref else min(int(leverage_pref), S.llm_max_leverage)
    lev = int(min(want, max_inst, math.floor(safe_cap)))
    if lev < 1:
        return SizeResult(False, reason=f"stop too wide for safe leverage ({stop_pct*100:.2f}%)")

    # Loss per unit if stopped: distance + entry & exit fees + expected slippage (both legs)
    per_unit_usdt = stop_dist + entry * fee + stop * fee + entry * (slippage_pct / 100) * 2
    # Oct26V3 profit ratchet. risk_scale only ever REDUCES risk (clamped to [0, 1]),
    # so a misconfig can never silently size up. Margin math is untouched: the
    # ratchet de-risks the trade, it does not free more margin.
    risk_scale = max(0.0, min(1.0, risk_scale))
    # Nov25: size_mult is the separate, deliberate knob for confidence sizing,
    # clamped to [LLM_SIZE_MIN_MULT, LLM_SIZE_MAX_MULT]. It never bypasses the
    # ratchet (both multiply) or the margin cap below.
    size_mult = max(S.llm_size_min_mult, min(S.llm_size_max_mult, size_mult or 1.0))
    risk_inr = equity_inr * S.risk_per_trade_pct / 100 * risk_scale * size_mult
    qty = risk_inr / (per_unit_usdt * rate)

    # Margin cap (keep 5% free for fees/funding)
    max_qty_margin = (free_margin_inr * 0.95) * lev / (entry * rate)
    qty = min(qty, max_qty_margin)

    step = float(inst.get("quantity_increment") or 0)
    qty = round_step(qty, step)
    min_qty = float(inst.get("min_quantity") or inst.get("min_trade_size") or 0)
    if qty <= 0 or qty < min_qty:
        return SizeResult(False, reason=f"size {qty:g} below exchange minimum {min_qty:g}")
    max_qty = float(inst.get("max_quantity") or 0)
    if max_qty and qty > max_qty:
        qty = round_step(max_qty, step)
    min_notional = float(inst.get("min_notional") or 0)
    if min_notional and qty * entry < min_notional:
        return SizeResult(False, reason=f"notional below minimum {min_notional}")

    margin_inr = qty * entry / lev * rate
    actual_risk = qty * per_unit_usdt * rate
    return SizeResult(True, qty, lev, stop, actual_risk, margin_inr, liquidation_price(entry, side, lev))


def daily_drawdown_pct(realized_24h_inr: float, unrealized_inr: float, wallet_inr: float) -> float:
    """Rolling 24h P&L (realized + open) as % of the wallet at the window start."""
    ref = wallet_inr - realized_24h_inr
    if ref <= 0:
        return -100.0
    return (realized_24h_inr + unrealized_inr) / ref * 100


def breaker_tripped(dd_pct: float) -> bool:
    return dd_pct <= -abs(S.max_daily_drawdown_pct)
