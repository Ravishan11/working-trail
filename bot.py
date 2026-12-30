"""Astra Trend - live PAPER bot (the Bot class from the laptop version, unchanged). Public prices in, simulated trades out; no order code exists here."""
from __future__ import annotations

import asyncio, json, logging, os, time     # noqa: E401
from pathlib import Path

import trend_core as T
from coindcx_client import CoinDCXClient

HERE = Path(__file__).resolve().parent
STATE = HERE / "data/state.json"
WALLET, PORT = 1000.0, 8765
POLL = 10                    # seconds between price updates
SETTLE = 120                 # wait after the day closes so the final candle is in
MOST = 0.8                   # share of coins that must have data to act before the buying window ends
GIVE_UP = 1800               # after this, act on the coins that do have data
CANDIDATES = 60              # coins looked at for the monthly list, by today's traded value
BUY_WINDOW = 6 * 3600        # a 20-day high older than this is not bought
log = logging.getLogger("trend")


class Bot:
    def __init__(self, client, rules: dict, state: Path = STATE, clock=time.time):
        self.client, self.rules, self.path, self.clock = client, rules, state, clock
        self.coins, self.month = list(rules), ""      # this month's list; rules also covers held coins that left it
        self.prices, self.rates, self.history, self.events = {}, {}, {}, []
        self.price_at, self.error, self.paused, self.base, self.last_funding = 0.0, "", False, {}, 0
        self.book = T.Book(WALLET)
        self.started = clock(); self.retry_at = self.history_at = 0.0
        if state.exists():                       # a damaged file stops the bot rather than resetting the wallet
            d = json.loads(state.read_text(encoding="utf-8"))
            self.book = T.Book(**d["book"])
            for k in ("events", "paused", "base", "last_funding", "started", "coins", "month", "rules"):
                if k in d: setattr(self, k, d[k])

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"book": self.book.to_dict(), "events": self.events, "paused": self.paused, "base": self.base,
                                   "last_funding": self.last_funding, "started": self.started,
                                   "coins": self.coins, "month": self.month, "rules": self.rules}), encoding="utf-8")
        os.replace(tmp, self.path)

    def note(self, text: str):
        log.info(text)
        self.events = (self.events + [{"at": self.clock(), "text": text}])[-300:]

    async def update_prices(self):
        raw = await self.client.current_prices()
        got = {c: float((raw.get(f"B-{c}_USDT") or {}).get("ls") or 0) for c in self.rules}
        got = {c: p for c, p in got.items() if p > 0}
        if not got:
            raise RuntimeError("no prices from CoinDCX")
        gap, self.price_at = self.clock() - self.price_at, self.clock()
        self.prices = got
        self.rates = {c: float(raw[f"B-{c}_USDT"].get("fr") or 0) for c in got}
        self.book.mark(got)
        if gap > 120:                            # just started, or was asleep/offline: look up highs we missed
            await self.fill_highs()
        new = {c: p for c, p in got.items() if c not in self.base}
        if new:                                  # for the "just holding every coin" comparison
            self.base.update(new); self.save()

    async def fill_highs(self):
        now = int(self.clock())
        for c, p in list(self.book.positions.items()):
            res = "5" if now - p["opened"] < 3 * 86400 else "60"
            try:
                k = await self.client.candles_range(f"B-{c}_USDT", int(p["opened"]), now, res)
                p["high"] = max([p.get("high", p["entry"])] + [x["high"] for x in k if x["time"] / 1000 >= p["opened"]])
            except Exception as e:                               # noqa: BLE001 - display only
                log.warning("%s: highest price not refreshed: %r", c, e)

    async def funding_hours(self):
        """Coins pay funding every 1, 4 or 8 hours. Fill in the ones we have not looked up yet."""
        for c in [c for c, r in self.rules.items() if not r.get("fund_hours")]:
            i = await self.client.instrument(f"B-{c}_USDT", "USDT")
            self.rules[c]["fund_hours"] = int(i.get("funding_frequency") or 8)

    def charge_funding(self):
        """At each coin's own funding hours. Hours missed while off are charged at the current rate (approximate)."""
        hour = int(self.clock() // 3600)
        if 0 < self.last_funding < 100_000:      # saved by the first version, which counted 8-hour blocks
            self.last_funding *= 8
        if self.last_funding and hour > self.last_funding:
            for c, p in self.book.positions.items():
                every = self.rules.get(c, {}).get("fund_hours") or 8
                n = hour // every - max(self.last_funding, int(p["opened"] // 3600)) // every
                if n > 0:
                    self.book.funding(c, self.rates.get(c, 0.0) * n)
        if hour != self.last_funding:
            self.last_funding = hour; self.save()

    async def load_history(self) -> int:
        """Closed daily candles for every coin; returns how many coins have the newest closed day."""
        now = int(self.clock()); today = now // 86400
        gate = asyncio.Semaphore(4)

        async def one(c):
            async with gate:
                try:
                    k = await self.client.candles(f"B-{c}_USDT", now - 60 * 86400, now, "1D")
                    self.history[c] = [(x["time"] // 86400000, x["close"]) for x in k if x["time"] // 86400000 < today]
                except Exception as e:                           # noqa: BLE001 - one coin must not stop the rest
                    log.warning("%s: daily candles failed: %s", c, e)
        await asyncio.gather(*(one(c) for c in self.rules))
        return sum(bool(h) and h[-1][0] == today - 1 for h in self.history.values())

    async def refresh_coins(self):
        """New month: choose the 20 most-traded coins again. Any failure keeps the old list."""
        now = int(self.clock()); month = time.strftime("%Y-%m", time.gmtime(now)); today = now // 86400
        if month == self.month:
            return
        live = set(await self.client.active_instruments("USDT")); raw = await self.client.current_prices()
        day_value = {p[2:-5]: float(x.get("v") or 0) * float(x.get("ls") or 0) for p, x in raw.items() if p in live and p.startswith("B-") and p.endswith("_USDT")}
        top = sorted(day_value, key=day_value.get, reverse=True)[:CANDIDATES]
        gate = asyncio.Semaphore(4)

        async def one(c):
            async with gate:
                k = await self.client.candles(f"B-{c}_USDT", now - 75 * 86400, now, "1D")
                return c, [(x["time"] // 86400000, x["close"], x["close"] * x["volume"]) for x in k if x["time"] // 86400000 < today]
        coins = T.pick_coins(dict(await asyncio.gather(*(one(c) for c in top))), today - 1)
        if len(coins) < 20:
            raise RuntimeError(f"only {len(coins)} coins qualified for the monthly list")
        rules = {}
        for c in coins + [c for c in self.book.positions if c not in coins]:
            i = await self.client.instrument(f"B-{c}_USDT", "USDT") if f"B-{c}_USDT" in live else {}
            rules[c] = {"min_notional": float(i.get("min_notional") or 0), "step": float(i.get("quantity_increment") or 0),
                        "min_qty": float(i.get("min_quantity") or 0), "fee": float(i["taker_fee"]), "fund_hours": int(i.get("funding_frequency") or 8)} if i else self.rules[c]
        new, gone = [c for c in coins if c not in self.coins], [c for c in self.coins if c not in coins]
        self.coins, self.month, self.rules = coins, month, rules
        self.history = {c: h for c, h in self.history.items() if c in rules}
        self.note(f"Coin list for {month}: added {', '.join(new) or 'none'}; removed {', '.join(gone) or 'none'}")
        self.save()

    async def step(self):
        if self.clock() % 86400 >= SETTLE and self.month != time.strftime("%Y-%m", time.gmtime(self.clock())) and self.clock() >= self.retry_at:
            try:
                await self.refresh_coins()
            except Exception as e:                               # noqa: BLE001 - trade the old list, try again later
                self.retry_at = self.clock() + 900
                log.warning("monthly coin list not refreshed, keeping the old one: %r", e)
        await self.update_prices()
        try:
            await self.funding_hours()
        except Exception as e:                                   # noqa: BLE001 - 8 hours is assumed until it works
            log.warning("funding times not loaded: %r", e)
        self.charge_funding()
        now = self.clock(); day, age = int(now // 86400) - 1, now % 86400
        if day > self.book.last_day and age >= SETTLE or not self.history or any(c not in self.history for c in self.rules):
            if now < self.history_at + 60 and self.history:      # some coins had no data: ask again once a minute
                return
            self.history_at = now
            ready = await self.load_history(); total = len(self.rules)
            if age < SETTLE or day <= self.book.last_day or ready == 0:
                return
            # All coins, or after 30 minutes most of them. With less, keep trying while buying is still allowed.
            if ready < total and (age < GIVE_UP or (ready < MOST * total and age <= BUY_WINDOW)):
                return
            fresh = age <= BUY_WINDOW and not self.paused
            for line in self.book.on_day(day, self.history, self.prices, self.rules, now, allow_buy=fresh, buyable=self.coins):
                self.note(line)
            self.note(f"Daily check done for {time.strftime('%d %b', time.gmtime(day * 86400))}: {ready} of {len(self.rules)} coins, "
                      f"{len(self.book.positions)} held, wallet ${self.book.equity():,.2f}")
            self.save()

    async def run(self):
        while True:
            try:
                await self.step(); self.error = ""
            except Exception as e:                               # noqa: BLE001 - keep running through outages
                if not self.error: log.warning("update failed: %r", e)
                self.error = str(e) or repr(e)
            await asyncio.sleep(POLL)

    def snapshot(self) -> dict:
        b, now = self.book, self.clock(); coins = []
        for c in self.rules:
            h, p = [x for _, x in self.history.get(c, [])], self.prices.get(c, 0)
            coins.append({"coin": c, "price": p, "held": c in b.positions, "listed": c in self.coins, "high20": max(h[-T.ENTRY_DAYS + 1:]) if len(h) >= T.NEED_DAYS else None,
                          "low10": min(h[-T.EXIT_DAYS + 1:]) if len(h) >= T.EXIT_DAYS else None})
        hold = [self.prices[c] / v - 1 for c, v in self.base.items() if self.prices.get(c)]
        return {"now": now, "started": self.started, "price_age": now - self.price_at if self.price_at else None, "error": self.error, "paused": self.paused,
                "wallet": b.equity(), "start": b.start, "cash": b.cash, "invested": b.invested(), "hold": sum(hold) / len(hold) if hold else None,
                "next_check": (int(now // 86400) + 1) * 86400 + SETTLE, "coins": coins, "trades": b.trades[::-1][:100], "closed": len(b.trades),
                "wins": sum(t["net"] > 0 for t in b.trades), "events": self.events[::-1][:60],
                "positions": [{"coin": c, **p, "net": p["qty"] * (p["price"] - p["entry"]) - p["fees"] - p["funding"], "best": T.best_result(p)} for c, p in b.positions.items()]}
