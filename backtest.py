"""Historical backtest on real CoinDCX futures candles, using the same strategy,
sizing and exit rules as the live paper engine.

    python backtest.py --days 60
    python backtest.py --days 90 --pairs B-BTC_USDT,B-ETH_USDT

Fills are bar-based: entries at the next bar's open plus slippage; if a bar
touches both the stop and TP1, the stop is assumed to hit first (pessimistic).
Funding is not modelled here (it is in the live paper engine).
"""
from __future__ import annotations

import argparse
import asyncio
import time
from collections import defaultdict

import pandas as pd

import pine_strategy as pine
import ut_strategy as ut
import risk_manager as rm
import strategy
import trade_manager as tm
from coindcx_client import CoinDCXClient
from config import settings as S
from indicators import resample

WINDOW = 400


async def fetch(pairs: list[str], days: int):
    async with CoinDCXClient(timeout=30) as c:
        if S.account_currency == "USDT":
            rate, src = 1.0, "USDT account"
        else:
            rate, src = await c.usdt_inr_rate()
        if not pairs:
            inr = set(await c.active_instruments(S.margin_currency))
            prices = await c.current_prices()
            ranked = sorted(((float(d.get("v") or 0) * float(d.get("ls") or 0), p)
                             for p, d in prices.items() if p in inr), reverse=True)
            pairs = [p for _, p in ranked[:S.scan_top_n]]
        now = int(time.time())
        data, insts = {}, {}
        for p in pairs:
            print(f"  downloading {p} …", flush=True)
            raw = await c.candles_range(p, now - days * 86400 - WINDOW * S.timeframe_min * 60, now, "5")
            df = pd.DataFrame(raw)
            if df.empty:
                continue
            df.index = pd.to_datetime(df["time"], unit="ms", utc=True)
            data[p] = resample(df[["open", "high", "low", "close", "volume"]], S.timeframe_min)
            try:
                insts[p] = await c.instrument(p, S.margin_currency)
            except Exception:
                insts[p] = {}
        return data, insts, rate, src


def run(data: dict[str, pd.DataFrame], insts: dict, rate: float, slip_pct: float):
    equity = S.paper_starting_capital_inr
    positions: dict[str, tm.Position] = {}
    trades, curve, ledger = [], [], []
    halted_until = None
    timeline = sorted(set().union(*[set(df.index) for df in data.values()]))
    idx = {p: {t: i for i, t in enumerate(df.index)} for p, df in data.items()}

    def fill(price, side):  # side = direction of the order
        return price * (1 + side * slip_pct / 100)

    def close(p: tm.Position, qty, price, reason, t):
        nonlocal equity
        fee = price * qty * p.fee_rate * rate
        pnl = p.side * (price - p.entry) * qty * rate
        equity += pnl - fee
        p.realized_inr += pnl - fee
        p.fees_inr += fee
        p.exit_value_usdt += price * qty
        p.qty -= qty
        ledger.append((t, pnl - fee))
        if p.qty <= 1e-12:
            trades.append({"pair": p.pair, "side": p.side_str, "pnl": p.realized_inr, "r": p.r_multiple(),
                           "fees": p.fees_inr, "reason": reason, "opened": p.opened_at, "closed": t})
            positions.pop(p.pair, None)

    for t in timeline:
        for pair, df in data.items():
            i = idx[pair].get(t)
            if i is None or i < WINDOW:
                continue
            bar = df.iloc[i]
            p = positions.get(pair)
            if p:
                # --- manage open position within this bar
                if p.side > 0:
                    if bar.low <= p.stop:
                        close(p, p.qty, fill(min(p.stop, bar.open), -1), "stop", t)
                    elif not p.tp1_done and bar.high >= p.tp1:
                        q = rm.round_step(p.qty * S.tp1_fraction, float(insts[pair].get("quantity_increment") or 0))
                        if 0 < q < p.qty:
                            close(p, q, fill(p.tp1, -1), "tp1", t)
                            tm.on_tp1_filled(p)
                        else:
                            close(p, p.qty, fill(p.tp1, -1), "tp1_full", t)
                    if pair in positions:
                        p.peak = max(p.peak, bar.high)
                        tm.update_profit_lock(p)
                else:
                    if bar.high >= p.stop:
                        close(p, p.qty, fill(max(p.stop, bar.open), 1), "stop", t)
                    elif not p.tp1_done and bar.low <= p.tp1:
                        q = rm.round_step(p.qty * S.tp1_fraction, float(insts[pair].get("quantity_increment") or 0))
                        if 0 < q < p.qty:
                            close(p, q, fill(p.tp1, 1), "tp1", t)
                            tm.on_tp1_filled(p)
                        else:
                            close(p, p.qty, fill(p.tp1, 1), "tp1_full", t)
                    if pair in positions:
                        p.peak = min(p.peak, bar.low)
                        tm.update_profit_lock(p)
                if pair in positions:
                    window = df.iloc[i - WINDOW + 1:i + 1]
                    tm.update_trail(p, strategy.current_atr(window))
                    if strategy.structural_exit(window, p.side):
                        close(p, p.qty, fill(bar.close, -p.side), "trend_reversal", t)
                continue

            # --- entries (signal on this closed bar, fill at next bar open)
            if i + 1 >= len(df) or len(positions) >= S.max_open_positions:
                continue
            if halted_until is not None and t < halted_until:
                continue
            day_pnl = sum(v for ts, v in ledger if ts > t - pd.Timedelta(hours=24))
            if day_pnl <= -equity * S.max_daily_drawdown_pct / 100:
                halted_until = t + pd.Timedelta(hours=24)
                continue
            window = df.iloc[i - WINDOW + 1:i + 1]
            sig = strategy.evaluate(window)
            if sig.side == "NEUTRAL":
                continue
            side = 1 if sig.side == "BUY" else -1
            open_risk = sum(max(0, q.side * (q.entry - q.stop)) * q.qty * rate for q in positions.values())
            if open_risk + equity * S.risk_per_trade_pct / 100 > equity * S.max_total_risk_pct / 100:
                continue
            nxt = df.iloc[i + 1]
            entry = fill(nxt.open, side)
            inst = insts.get(pair, {})
            used = sum(q.margin_inr for q in positions.values())
            sz = rm.size_position(equity_inr=equity, free_margin_inr=equity - used, entry=entry,
                                  atr_value=sig.atr, side=side, inst=inst, rate=rate, slippage_pct=slip_pct)
            if not sz.ok:
                continue
            fee_rate = rm.effective_fee(inst)
            stop = rm.round_price(entry - side * S.sl_atr_mult * sig.atr, inst)
            pos = tm.Position(pair=pair, side=side, entry=entry, qty=sz.qty, stop=stop,
                              tp1=tm.tp1_price(entry, stop, side), atr=sig.atr, leverage=sz.leverage,
                              margin_inr=sz.qty * entry / sz.leverage * rate,
                              liq_price=rm.liquidation_price(entry, side, sz.leverage), risk_inr=sz.risk_inr,
                              rate_at_entry=rate, fee_rate=fee_rate, opened_at=df.index[i + 1].timestamp())
            fee = entry * sz.qty * fee_rate * rate
            equity -= fee
            pos.fees_inr += fee
            pos.realized_inr -= fee
            ledger.append((t, -fee))
            positions[pair] = pos
        unreal = sum(p.side * (data[p.pair]["close"].get(t, p.entry) - p.entry) * p.qty * rate
                     for p in positions.values())
        curve.append((t, equity + unreal))
    return trades, curve


def run_pine(data: dict[str, pd.DataFrame], insts: dict, rate: float, slip_pct: float,
             source: str = "pine"):
    """Chart-script rules. Signal on bar close -> fill at next bar's open (the live bot
    acts ~4s after close). Stops/targets intrabar; if one bar touches both, the stop wins.

    Runs either chart source. Both produce long_sig/short_sig/atr and both use the same
    ATR stop geometry, so only the enrich step and the bar-close exit test differ."""
    mod = ut if source == "ut" else pine
    warmup = (S.ut_atr_period if source == "ut" else S.pine_ema_slow) + 5
    equity = S.paper_starting_capital_inr
    positions: dict[str, tm.Position] = {}
    trades, curve, ledger = [], [], []
    halted_until = None
    enr = {p: mod.enrich(df) for p, df in data.items()}
    timeline = sorted(set().union(*[set(df.index) for df in enr.values()]))
    idx = {p: {t: i for i, t in enumerate(df.index)} for p, df in enr.items()}
    fill = lambda price, side: price * (1 + side * slip_pct / 100)  # noqa: E731
    pending: dict[str, tuple] = {}   # pair -> (side, atr) to open at next bar open

    def close(p, price, reason, t):
        nonlocal equity
        fee = price * p.qty * p.fee_rate * rate
        pnl = p.side * (price - p.entry) * p.qty * rate
        equity += pnl - fee
        p.realized_inr += pnl - fee
        p.fees_inr += fee
        ledger.append((t, pnl - fee))
        trades.append({"pair": p.pair, "side": p.side_str, "pnl": p.realized_inr, "r": p.r_multiple(),
                       "fees": p.fees_inr, "reason": reason, "opened": p.opened_at, "closed": t})
        positions.pop(p.pair, None)

    for t in timeline:
        for pair, d in enr.items():
            i = idx[pair].get(t)
            if i is None or i < warmup:
                continue
            bar = d.iloc[i]
            inst = insts.get(pair, {})
            # 1) open anything signalled on the previous bar, at this bar's open
            if pair in pending and pair not in positions:
                side, a = pending.pop(pair)
                entry = fill(bar.open, side)
                stop, target, dist = pine.levels(entry, side, a)
                fee_rate = rm.effective_fee(inst)
                used = sum(q.margin_inr for q in positions.values())
                sz = rm.size_position(equity_inr=equity, free_margin_inr=equity - used, entry=entry, atr_value=a,
                                      side=side, inst=inst, rate=rate, slippage_pct=slip_pct, stop_dist=dist)
                if sz.ok and pine.reward_ok(entry, target, fee_rate)[0]:
                    p = tm.Position(pair=pair, side=side, entry=entry, qty=sz.qty, stop=stop, tp1=target, atr=a,
                                    leverage=sz.leverage, margin_inr=sz.qty * entry / sz.leverage * rate,
                                    liq_price=rm.liquidation_price(entry, side, sz.leverage), risk_inr=sz.risk_inr,
                                    rate_at_entry=rate, fee_rate=fee_rate, mode=source,
                                    be_trigger=entry + side * S.pine_be_at_r * dist, opened_at=t.timestamp())
                    fee = entry * sz.qty * fee_rate * rate
                    equity -= fee
                    p.fees_inr += fee
                    p.realized_inr -= fee
                    ledger.append((t, -fee))
                    positions[pair] = p
            pending.pop(pair, None)
            # 2) manage the open position through this bar
            p = positions.get(pair)
            if p:
                lo, hi = bar.low, bar.high
                hit_sl = lo <= p.stop if p.side > 0 else hi >= p.stop
                hit_tp = hi >= p.tp1 if p.side > 0 else lo <= p.tp1
                if hit_sl:
                    px = min(p.stop, bar.open) if p.side > 0 else max(p.stop, bar.open)
                    close(p, fill(px, -p.side), "profit_lock_stop" if p.lock_active else
                          "breakeven_stop" if p.be_done else "stop_loss", t)
                elif hit_tp:
                    close(p, fill(p.tp1, -p.side), "target", t)
                else:
                    # the lock is applied from this bar's extreme, effective from the next bar (pessimistic)
                    p.peak = max(p.peak, hi) if p.side > 0 else min(p.peak, lo)
                    tm.update_profit_lock(p)
                    if not p.be_done and ((p.side > 0 and hi >= p.be_trigger) or (p.side < 0 and lo <= p.be_trigger)):
                        new = pine.be_stop(p.entry, p.side)
                        p.stop = max(p.stop, new) if p.side > 0 else min(p.stop, new)
                        p.be_done = True
                    opp = bar.short_sig if p.side > 0 else bar.long_sig
                    if source == "ut":
                        flip = bar.ut_state == -p.side and not opp
                        lock = False
                    else:
                        flip = bar.x_dn_slow if p.side > 0 else bar.x_up_slow
                        lock = p.be_done and (bar.close < bar.fast if p.side > 0 else bar.close > bar.fast)
                    if opp or flip or lock:
                        close(p, fill(bar.close, -p.side), "reverse_signal" if opp else "trend_flip" if flip
                              else "profit_lock", t)
            # 3) new signal on this closed bar -> queue for next open
            if pair not in positions and (bar.long_sig or bar.short_sig) and i + 1 < len(d):
                if halted_until is not None and t < halted_until:
                    continue
                day = sum(v for ts, v in ledger if ts > t - pd.Timedelta(hours=24))
                if day <= -equity * S.max_daily_drawdown_pct / 100:
                    halted_until = t + pd.Timedelta(hours=24)
                    continue
                if len(positions) >= S.max_open_positions:
                    continue
                open_risk = sum(max(0, q.side * (q.entry - q.stop)) * q.qty * rate for q in positions.values())
                if open_risk + equity * S.risk_per_trade_pct / 100 > equity * S.max_total_risk_pct / 100:
                    continue
                pending[pair] = (1 if bar.long_sig else -1, float(bar.atr))
        unreal = sum(q.side * (enr[q.pair]["close"].get(t, q.entry) - q.entry) * q.qty * rate
                     for q in positions.values())
        curve.append((t, equity + unreal))
    return trades, curve


def report(trades, curve, rate, src):
    start = S.paper_starting_capital_inr
    print("\n" + "=" * 64)
    rules = {"pine": "chart script (Pine v2)", "ut": "chart script (UT Bot)"}.get(
        S.signal_source, "built-in 7 rules")
    print(f" Backtest | {rules} | {S.timeframe_min}m bars | {S.account_currency} account")
    print("=" * 64)
    if not trades:
        print(" No trades. Try more --days or different pairs.")
        return
    eq = pd.Series([e for _, e in curve])
    mdd = ((eq - eq.cummax()) / eq.cummax()).min() * 100
    wins = [t for t in trades if t["pnl"] > 0]
    gw, gl = sum(t["pnl"] for t in wins), -sum(t["pnl"] for t in trades if t["pnl"] <= 0)
    net = eq.iloc[-1] - start
    print(f" Trades        {len(trades)}")
    print(f" Win rate      {len(wins) / len(trades) * 100:.1f}%")
    print(f" Start         {S.symbol}{start:,.2f}")
    print(f" Net P&L       {S.symbol}{net:,.2f} ({net / start * 100:+.2f}%)")
    print(f" Profit factor {gw / gl:.2f}" if gl else " Profit factor ∞")
    print(f" Avg R         {sum(t['r'] for t in trades) / len(trades):+.2f}")
    print(f" Fees paid     {S.symbol}{sum(t['fees'] for t in trades):,.2f}")
    print(f" Max drawdown  {mdd:.2f}%")
    by = defaultdict(list)
    for t in trades:
        by[t["pair"]].append(t)
    print(f"\n Pair              Trades   Win%      Net {S.symbol}")
    for p, ts in sorted(by.items(), key=lambda kv: -sum(t["pnl"] for t in kv[1])):
        w = sum(1 for t in ts if t["pnl"] > 0) / len(ts) * 100
        print(f" {p:<16} {len(ts):>6} {w:>6.1f} {sum(t['pnl'] for t in ts):>10,.2f}")
    reasons = defaultdict(int)
    for t in trades:
        reasons[t["reason"]] += 1
    print("\n Exit reasons: " + ", ".join(f"{k} {v}" for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])))
    print("\n Past results do not guarantee future results. Paper-trade before risking money.\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--pairs", type=str, default="")
    ap.add_argument("--slippage", type=float, default=0.03, help="per-fill slippage %% (default 0.03)")
    a = ap.parse_args()
    pairs = [p.strip().upper() for p in a.pairs.split(",") if p.strip()] or S.pairs
    print("Fetching CoinDCX futures history…")
    data, insts, rate, src = asyncio.run(fetch(pairs, a.days))
    if S.signal_source in ("pine", "ut"):
        trades, curve = run_pine(data, insts, rate, a.slippage, source=S.signal_source)
    else:
        trades, curve = run(data, insts, rate, a.slippage)
    report(trades, curve, rate, src)


if __name__ == "__main__":
    main()
