"""Astra Trend: every trading decision, with no network code. The backtest and the live
paper bot both use this file.

The 20 most-traded coins are chosen again each month. Once a day, when the UTC day closes (05:30 India time):
  SELL a held coin whose close is the lowest of the last 10 closes.
  BUY  a coin not held whose close is the highest of the last 20 closes.
Only buys, never borrows (total position value never above the wallet), sizes calmer coins
bigger, and keeps the size until the exit.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

ENTRY_DAYS, EXIT_DAYS, VOL_DAYS = 20, 10, 30
NEED_DAYS = VOL_DAYS + 1
RISK = 0.5            # each coin gets RISK / number of coins / its yearly volatility
STRETCH = 1.5         # a size below the exchange minimum may be raised to it by at most this much
SLIP = 0.0003         # assumed slippage per side
DEAD_DAYS = 3         # a held coin with no candles for this long is treated as delisted
NOT_COINS = {"USDC", "BUSD", "TUSD", "FDUSD", "USTC", "USDP", "BTCDOM", "DEFI", "FOOTBALL", "BLUEBIRD"}   # stablecoins, indexes


def yearly_vol(closes: list[float]) -> float:
    c = closes[-NEED_DAYS:]
    r = [b / a - 1 for a, b in zip(c, c[1:])]
    m = sum(r) / len(r)
    return math.sqrt(sum((x - m) ** 2 for x in r) / (len(r) - 1) * 365)


def pick_coins(history: dict, last_day: int, n: int = 20) -> list[str]:
    """The n most-traded coins over the last 30 closed days, with at least 60 days of history.
    history: coin -> [(epoch_day, close, traded_value)], oldest first, closed days only."""
    ok = {c: sum(x[2] for x in h[-30:]) / 30 for c, h in history.items() if len(h) >= 60 and h[-1][0] == last_day and c not in NOT_COINS}
    return sorted(ok, key=lambda c: (-ok[c], c))[:n]


def signal(closes: list[float], held: bool) -> str:
    """'buy' | 'sell' | '' for the newest close in the list (oldest first)."""
    if held:
        return "sell" if len(closes) >= EXIT_DAYS and closes[-1] <= min(closes[-EXIT_DAYS:]) else ""
    return "buy" if len(closes) >= NEED_DAYS and closes[-1] >= max(closes[-ENTRY_DAYS:]) else ""


def best_result(p: dict) -> float:
    """What the trade was worth at its highest price, after costs so far (before selling costs)."""
    return p["qty"] * (p.get("high", p["entry"]) - p["entry"]) - p["fees"] - p["funding"]


@dataclass
class Book:
    cash: float
    start: float = 0.0
    positions: dict = field(default_factory=dict)   # coin -> qty, entry, cost, fees, funding, opened, price
    trades: list = field(default_factory=list)
    last_day: int = 0                               # newest closed day already acted on (epoch day)

    def __post_init__(self):
        self.start = self.start or self.cash

    def invested(self) -> float:
        return sum(p["qty"] * p["price"] for p in self.positions.values())

    def equity(self) -> float:
        return self.cash + self.invested()

    def mark(self, prices: dict) -> None:
        for c, p in self.positions.items():
            if prices.get(c, 0) > 0:
                p["price"] = prices[c]
                p["high"] = max(p.get("high", p["entry"]), prices[c])        # display only; no rule uses it

    def funding(self, coin: str, rate: float) -> None:
        """Longs pay a positive rate and receive a negative one."""
        p = self.positions[coin]
        x = p["qty"] * p["price"] * rate
        self.cash -= x
        p["funding"] += x

    def size(self, price: float, vol: float, n_coins: int, rule: dict) -> tuple[float, str]:
        """(quantity, '') or (0, reason). rule: min_notional, step, min_qty, fee (percent, before GST)."""
        if vol <= 0 or price <= 0:
            return 0.0, "no price history"
        want = self.equity() * RISK / n_coins / vol
        step = rule.get("step") or 0
        floor = max(rule.get("min_notional") or 0, (rule.get("min_qty") or 0) * price)
        up = lambda v: math.ceil(v / price / step - 1e-9) * step if step else v / price      # noqa: E731
        down = lambda v: math.floor(v / price / step + 1e-9) * step if step else v / price   # noqa: E731
        qty = down(want)
        if qty * price < floor or qty <= 0:
            qty = up(floor) if floor else step
            if qty * price > want * STRETCH:
                return 0.0, f"exchange minimum ${qty * price:.2f} is too big for the planned ${want:.2f}"
        if qty * price * 1.002 > self.cash:
            return 0.0, "not enough free cash"
        return qty, ""

    def buy(self, coin: str, qty: float, price: float, fee_pct: float, ts: float) -> dict:
        px = price * (1 + SLIP)
        fee = qty * px * fee_pct / 100 * 1.18
        self.cash -= qty * px + fee
        self.positions[coin] = {"qty": qty, "entry": px, "fees": fee, "funding": 0.0, "opened": ts, "price": price, "high": px,
                                "checked": int(ts // 86400) - 1}      # newest closed day whose exit rule was applied
        return self.positions[coin]

    def sell(self, coin: str, price: float, fee_pct: float, ts: float, reason: str) -> dict:
        p = self.positions.pop(coin)
        px = price * (1 - SLIP)
        fee = p["qty"] * px * fee_pct / 100 * 1.18
        self.cash += p["qty"] * px - fee
        t = {"coin": coin, "qty": p["qty"], "entry": p["entry"], "exit": px, "opened": p["opened"], "closed": ts, "reason": reason,
             "fees": p["fees"] + fee, "funding": p["funding"], "high": p.get("high", p["entry"]), "best": best_result(p), "net": p["qty"] * (px - p["entry"]) - p["fees"] - fee - p["funding"]}
        self.trades.append(t)
        return t

    def on_day(self, day: int, history: dict, prices: dict, rules: dict, ts: float,
               allow_buy: bool = True, buyable: list | None = None) -> list[str]:
        """Act on the newest closed day. history: coin -> [(epoch_day, close)], oldest first, closed days
        only. buyable: this month's list (default: every coin in rules). Orders fill at `prices` (now). After downtime a missed exit is still taken; a missed entry is not."""
        if day <= self.last_day:
            return []
        self.mark(prices)
        log = []
        buyable = list(rules) if buyable is None else buyable
        ready = {c: h for c, h in history.items() if h and h[-1][0] == day and prices.get(c, 0) > 0 and c in rules}
        for c in list(self.positions):
            if c not in ready:
                if day - self.positions[c]["checked"] >= DEAD_DAYS:      # delisted: same rule as the test
                    t = self.sell(c, self.positions[c]["price"] * 0.95, rules.get(c, {}).get("fee", 0.059), ts, "no longer traded")
                    log.append(f"SELL {c}: no data for {DEAD_DAYS} days, booked at the last price less 5%, result ${t['net']:+.2f}")
                else:
                    log.append(f"{c}: no fresh data, exit not checked today")
                continue
            closes = [x for _, x in ready[c]]
            seen = self.positions[c]["checked"]
            missed = [i for i, (d, _) in enumerate(ready[c]) if seen < d <= day]
            self.positions[c]["checked"] = day
            if any(signal(closes[: i + 1], True) == "sell" for i in missed):
                t = self.sell(c, prices[c], rules[c]["fee"], ts, "10-day low")
                log.append(f"SELL {c} at {t['exit']:.6g}: close is a 10-day low, result ${t['net']:+.2f}")
        sold = {t["coin"] for t in self.trades if t["closed"] == ts}
        want = [c for c in ready if c in buyable and c not in self.positions and c not in sold and signal([x for _, x in ready[c]], False) == "buy"]
        vol = {c: yearly_vol([x for _, x in ready[c]]) for c in want}
        for c in sorted(want, key=lambda c: (vol[c], c)):             # calmest first if cash runs short
            if not allow_buy:
                log.append(f"SKIP {c}: 20-day high, but buying is paused or the close is hours old")
                continue
            qty, why = self.size(prices[c], vol[c], len(buyable), rules[c])
            if not qty:
                log.append(f"SKIP {c}: 20-day high, but {why}")
                continue
            p = self.buy(c, qty, prices[c], rules[c]["fee"], ts)
            log.append(f"BUY {c} {qty:g} at {p['entry']:.6g} (${qty * p['entry']:.2f}): close is a 20-day high")
        self.last_day = day
        return log

    def to_dict(self) -> dict:
        return asdict(self)
