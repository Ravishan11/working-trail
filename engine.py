"""Engine: wires live data -> strategy -> risk -> paper execution -> dashboard."""
from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from datetime import datetime, timezone

import pandas as pd

import pine_strategy as pine
import ut_strategy as ut
import market_confirmation as confirm
import market_structure as structure
import entry_quality as entryq
import account_guard as ag
import risk_manager as rm
import scan_desk
import strategy
import trade_manager as tm
import llm_gate
from coindcx_client import CoinDCXClient
from config import VERSION, settings as S
from indicators import ema, resample
from market_data import CandleBuilder, OrderBook, PairState
from market_stream import MarketStream, pair_from
from paper_broker import PaperBroker
from storage import Store

log = logging.getLogger("engine")
STABLES = {"USDC", "FDUSD", "TUSD", "DAI", "BUSD", "USDP", "USDE"}
SIGNAL_LABELS = {"pine": "chart script (Pine v2)", "ut": "chart script (UT Bot)",
                 "builtin": "built-in 7 rules"}

# The five SIGNAL gates the UT-mode switch bypasses. Every one of these decides
# whether a trade is OPENED. Nothing that protects an open trade is in this list,
# and nothing that protects an open trade may ever be added to it: the profit lock,
# early loss guard, hard loss cap, structural stop, target, liquidation check,
# slippage check and portfolio risk caps all stay live in both modes. That is the
# whole contract of the switch - it changes what gets in, never what happens after.
UT_BYPASS_GATES = ("confirm_enabled", "amd_enabled", "entry_quality_enabled",
                   "reentry_guard_enabled", "regime_guard_enabled")


class Engine:
    def __init__(self, client: CoinDCXClient | None = None, store: Store | None = None):
        self.client = client or CoinDCXClient()
        self.store = store or Store(S.db_path)
        self.broker = PaperBroker(self.client)
        self.stream = MarketStream(self.on_market_event)
        self.pairs: dict[str, PairState] = {}
        self.positions: dict[str, tm.Position] = {}
        self.wallet_inr = 0.0
        self.rate = 0.0
        self.rate_source = ""
        self.paused = False
        self.halted_until = 0.0
        self.halt_reason = ""
        self.started_at = time.time()
        self.logs: deque[dict] = deque(maxlen=300)
        self.subscribers: set[asyncio.Queue] = set()
        self.tasks: list[asyncio.Task] = []
        self._book_top: dict[str, tuple] = {}
        self._entry_lock = asyncio.Lock()
        # Every local signal is confirmed by a chat LLM in a real browser
        # before an order is placed. Direction/timing only - all risk is local.
        # on_update pushes the gate's live phase to the dashboard while it is
        # still waiting, so the panel shows "waiting 48s" rather than sitting
        # frozen on the previous answer for minutes.
        self.llm = llm_gate.LLMGate(
            S.browser_profile_dir,
            on_update=lambda: self.broadcast("llm", self.llm.view()))
        self.last_rest_prices = 0.0
        self._last_sweep = 0.0
        # Signals that passed every gate but arrived with no free slot. Held here,
        # one per pair, newest wins, and re-tried the moment a position closes.
        self.pending: dict[str, dict] = {}
        # A pair that has just closed a position in order to FLIP holds a claim on
        # the slot it vacated while its new side is checked. See _reserve_slot.
        self._slot_reservations: dict[str, float] = {}
        self._monitoring: set[str] = set()       # position ids being reviewed by the chat
        # Dec28 scan bots: pair -> bot number, this bar's nominations, last result.
        self.scan_owner: dict[str, int] = {}
        self._scan_locks: dict[int, asyncio.Lock] = {}
        self._nominations: dict[int, list[dict]] = {}
        self._desk_lock = asyncio.Lock()
        self._scan_last: dict[int, dict] = {}
        self._last_heartbeat_write = 0.0
        self._restored_offline_since = 0.0

    # ================================================================ lifecycle
    async def start(self):
        S.validate()
        await self.client.open()
        self.wallet_inr = float(self.store.get("wallet_inr", S.paper_starting_capital_inr))
        self.store.set("wallet_inr", self.wallet_inr)
        if self.store.get("starting_capital") is None:
            self.store.set("starting_capital", self.wallet_inr)
        ag.init_ratchet_base(self.store, self.wallet_inr)
        self.halted_until = float(self.store.get("halted_until", 0))
        saved = self.store.get("live_settings", {})
        if saved:
            # Older builds could persist/display EARLY_PROOF_NET with the wrong sign.
            # Proof is always a positive NET threshold. Repair it on restore.
            if "early_proof_net" in saved and saved["early_proof_net"] is not None:
                saved["early_proof_net"] = abs(float(saved["early_proof_net"]))
            self._apply_live_settings(saved)
            self.emit_log("info", f"Dashboard settings restored: {self._lock_text()}")
        self.paused = bool(self.store.get("paused", False))
        self._restored_offline_since = float(self.store.get("engine_heartbeat", 0) or 0)
        for d in self.store.load_positions():
            p = tm.Position.from_dict(d)
            p.closing = False
            self.positions[p.pair] = p
        await self.refresh_rate()
        universe = await self.select_universe()
        await self.add_pairs(universe)
        self._assign_scan_bots(universe)
        if self.positions and self._restored_offline_since > 0:
            await self._reconcile_restored_positions(self._restored_offline_since)
        elif self.positions:
            self.emit_log("warn", "Restored positions found but no prior heartbeat exists; restart reconciliation starts from live data.")
        self.store.set("engine_heartbeat", time.time())
        rate_txt = "" if S.account_currency == "USDT" else f" | USDT/INR {self.rate:.2f} ({self.rate_source})"
        self.emit_log("info", f"Bot version {VERSION}")
        self.emit_log("info", f"Paper account ready: {S.symbol}{self.wallet_inr:,.2f} ({S.account_currency}-margined) | "
                              f"{len(self.positions)} open position(s) restored | signals: "
                              f"{SIGNAL_LABELS.get(S.signal_source, S.signal_source)}{rate_txt}")
        if S.account_guard_enabled:
            gv = ag.status_view(self.store.trades(120), time.time(), self.store.get, self.store.set)
            self.emit_log("info", f"Account guard ON: streak {gv['streak']}/{gv['streak_limit']} | "
                                  f"closes today {gv['closes_today']}/{gv['daily_cap']} | "
                                  f"fail-cut {gv['failcut_fails']}/{gv['failcut_n']} "
                                  f"({gv['failcut_rate']:.0%}) | ratchet x{ag.risk_multiplier(self.store, self.wallet_inr):g}")
        if self.llm.enabled():
            if S.llm_mode == "decide":
                self.emit_log("info", f"LLM direction engine ON (decide): every "
                                      f"{SIGNAL_LABELS.get(S.signal_source, S.signal_source)} signal "
                                      f"is sent to {S.browser_base_url} as a NEUTRAL market snapshot "
                                      f"and the chat replies BUY / SELL / HOLD with its own "
                                      f"stop-loss and target (levels: {S.llm_levels_mode}). "
                                      f"{'Trades are managed by the LLM trade plan (protections: ' + S.llm_plan_protections + '). ' if S.llm_trade_plan and S.llm_levels_mode != 'local' else ''}"
                                      f"It may reverse the local signal. Failures -> "
                                      f"{'no trade' if S.llm_on_failure == 'skip' else 'local signal only'}.")
            else:
                self.emit_log("info", f"LLM entry gate ON ({S.llm_mode}): every "
                                      f"{SIGNAL_LABELS.get(S.signal_source, S.signal_source)} "
                                      f"signal is sent to {S.browser_base_url} and must come back "
                                      f"agreeing before an order is placed. Failures -> "
                                      f"{'no trade' if S.llm_on_failure == 'skip' else 'local signal only'}." )
            self.emit_log("info", f"LLM pre-veto checks: "
                                  f"{'ON - signals that fail the 5 numeric checks are skipped before the chat' if S.llm_local_preveto else 'OFF (default) - toggle in the dashboard LLM panel'}")
            if not S.browser_headless:
                self.emit_log("info", "A browser window will open on the first signal - "
                                      "log in there once; the profile is remembered afterwards.")
        else:
            self.emit_log("warn", "LLM entry gate OFF - trading on local signals alone "
                                  "(set LLM_ENABLED=true to re-enable).")
        self.tasks += [asyncio.create_task(self.stream.run(), name="stream"),
                       asyncio.create_task(self._clock(), name="clock"),
                       asyncio.create_task(self._rescan_loop(), name="rescan")]
        if self.llm.enabled() and S.llm_prewarm:
            # Deliberately a background task, not awaited: the price stream must not
            # wait on a browser. By the time the first bar closes the page is up.
            self.tasks.append(asyncio.create_task(self._prewarm_llm(), name="llm-prewarm"))

    async def _prewarm_llm(self) -> None:
        self.emit_log("info", "Opening the chat browser now so the first signal does not have "
                              "to wait for it (LLM_PREWARM=true)")
        ok = await self.llm.warmup()
        self.broadcast("llm", self.llm.view())
        if ok:
            self.emit_log("info", f"Chat browser ready at {S.browser_base_url} - signals will be "
                                  f"answered without a cold start")
        else:
            self.emit_log("warn", "Chat browser is not ready yet. If a window is open, log in "
                                  "there; the gate will retry on the first signal.")

    async def stop(self):
        self.store.set("engine_heartbeat", time.time())
        for t in self.tasks:
            t.cancel()
        await self.llm.close()
        await self.stream.stop()
        await self.client.close()
        self.store.close()

    # ================================================================ universe
    async def select_universe(self) -> list[str]:
        try:
            inr = set(await self.client.active_instruments(S.margin_currency))
        except Exception as e:
            self.emit_log("warn", f"Could not load INR instruments ({e}); using PAIRS or defaults.")
            inr = set()
        if S.pairs:
            chosen = [p for p in S.pairs if not inr or p in inr]
            missing = set(S.pairs) - set(chosen)
            if missing:
                self.emit_log("warn", f"Not available with INR margin, skipped: {', '.join(sorted(missing))}")
        else:
            try:
                prices = await self.client.current_prices()
            except Exception:
                prices = {}
            if not prices and self.pairs:
                raise RuntimeError("no prices from the exchange; keeping the current coins")
            ranked = []
            for pair, d in prices.items():
                if inr and pair not in inr:
                    continue
                base = pair.split("-")[-1].split("_")[0]
                if base in STABLES:
                    continue
                ranked.append((float(d.get("v") or 0) * float(d.get("ls") or 0), pair))
            ranked.sort(reverse=True)
            # Oct19V1. Ranking on 24h turnover alone let thin instruments in on
            # headline volume, and a thin instrument is not a cheaper trade - it is
            # a more expensive EXIT. Both of the stop-overshoot losses that prompted
            # this build came from one such pair. Screen a wider slice on live
            # spread and depth, then take the top N of what survives.
            # Dec28: with scan bots the whole tradable part of the top SCAN_UNIVERSE is kept.
            wide = S.scan_bots > 0
            shortlist = [p for _, p in ranked[:S.scan_universe if wide else S.scan_top_n * 3]]
            liquid = await self._liquid_only(shortlist)
            # Nov24. On a small wallet some pairs can never be traded: even at the
            # tightest allowed stop, 1R does not buy the exchange's minimum order.
            # Every signal on such a pair would still cost a chat prompt and then
            # be skipped at sizing, so drop it here and let the next pair in.
            chosen = await self._affordable_only(liquid, prices)
            chosen = chosen if wide else chosen[:S.scan_top_n]
            chosen = chosen or [p for _, p in ranked[:S.scan_top_n]] or \
                ["B-BTC_USDT", "B-ETH_USDT", "B-SOL_USDT"]
        for p in self.positions:  # never drop a pair with an open position
            if p not in chosen:
                chosen.append(p)
        return chosen

    async def _affordable_only(self, pairs: list[str], prices: dict) -> list[str]:
        """Keep only pairs whose minimum order fits this wallet's 1R.

        Sizing is tested at the best case the bot ever allows - MIN_STOP_PCT, still
        widened by the fee floor exactly as a live entry would be - so a pair is
        dropped only when NO allowed stop could produce a valid order. Unknown is
        not the same as bad: a pair whose price or instrument cannot be read is kept
        and the per-order size check still stands in front of it.
        """
        if not S.affordability_filter_enabled or not pairs or self.rate <= 0:
            return list(pairs)
        equity = self.equity()
        keep, rejected = [], []
        for pair in pairs:
            try:
                price = float((prices.get(pair) or {}).get("ls") or 0)
                inst = await self.client.instrument(pair, S.margin_currency) or {}
                if price <= 0 or not inst:
                    keep.append(pair)
                    continue
                res = rm.size_position(
                    equity_inr=equity, free_margin_inr=equity, entry=price,
                    atr_value=price * S.min_stop_pct / 100, side=1, inst=inst,
                    rate=self.rate, stop_dist=price * S.min_stop_pct / 100)
                if res.ok:
                    keep.append(pair)
                else:
                    rejected.append((pair, res.reason))
            except Exception as e:                       # noqa: BLE001
                log.debug("affordability probe failed for %s: %s", pair, e)
                keep.append(pair)
        if rejected:
            self.emit_log("info", f"Wallet too small for (minimum order > 1R of "
                          f"{S.symbol}{equity * S.risk_per_trade_pct / 100:,.2f}): "
                          + ", ".join(f"{p.replace('B-', '')} ({why})" for p, why in rejected[:8])
                          + (f" and {len(rejected) - 8} more" if len(rejected) > 8 else ""))
        return keep

    async def _liquid_only(self, pairs: list[str]) -> list[str]:
        """Keep only pairs this account can realistically get OUT of.

        Two tests, both on the live book: the spread, because it is paid twice and
        is the floor on exit cost; and the depth within a few levels, because that
        is what a market exit actually walks through. A pair that fails is not
        traded at all - the entry slippage screen already existed, but it runs per
        order and only guards the ENTRY, so a pair that is cheap to get into and
        expensive to leave sailed straight past it.
        """
        if not S.liquidity_filter_enabled or not pairs:
            return list(pairs)
        keep, rejected = [], []
        books = await self._gather_limited(pairs, lambda p: self.client.orderbook(p, 20))
        for pair, raw in zip(pairs, books):
            try:
                if isinstance(raw, Exception):
                    raise raw
                ob = OrderBook()
                ob.apply(raw, snapshot=True)
                bid, ask = ob.best_bid(), ob.best_ask()
                if not bid or not ask:
                    rejected.append((pair, "no book"))
                    continue
                spread = (ask - bid) / ((ask + bid) / 2) * 100
                m = ob.depth_metrics(S.confirm_depth_levels)
                depth = (float(m.get("bid_notional") or 0.0) + float(m.get("ask_notional") or 0.0))
                if spread > S.max_spread_pct:
                    rejected.append((pair, f"spread {spread:.3f}%"))
                    continue
                if depth < S.min_book_depth_usdt:
                    rejected.append((pair, f"depth ${depth:,.0f}"))
                    continue
                keep.append(pair)
            except Exception as e:                       # noqa: BLE001
                # Unknown is not the same as bad. A failed snapshot keeps the pair;
                # the per-order entry slippage check is still in front of it.
                log.debug("liquidity probe failed for %s: %s", pair, e)
                keep.append(pair)
        if rejected:
            self.emit_log("info", "Liquidity filter dropped: "
                          + ", ".join(f"{p.replace('B-', '')} ({why})" for p, why in rejected[:8])
                          + (f" and {len(rejected) - 8} more" if len(rejected) > 8 else "")
                          + f" | limits: spread <= {S.max_spread_pct:g}%, "
                            f"depth >= ${S.min_book_depth_usdt:,.0f}")
        return keep

    @staticmethod
    async def _gather_limited(items: list, fn, limit: int = 5) -> list:
        """Run fn over items, a few at a time, results in order (exceptions returned)."""
        sem = asyncio.Semaphore(limit)

        async def one(x):
            async with sem:
                return await fn(x)
        return await asyncio.gather(*(one(x) for x in items), return_exceptions=True)

    async def add_pairs(self, pairs: list[str]):
        async def prepare(pair: str) -> PairState:
            st = PairState(pair=pair, candles=CandleBuilder(S.timeframe_min))
            try:
                st.instrument = await self.client.instrument(pair, S.margin_currency) or {}
            except Exception as e:
                self.emit_log("warn", f"{pair}: instrument details unavailable ({e}); using defaults")
            try:
                await self._load_history(st)
                if S.signal_source == "pine" and len(st.candles.bars) > S.pine_ema_slow + 5:
                    sig = pine.last_bar(pine.enrich(st.candles.frame()))  # display only, never traded
                    st.signal_check = {"side": "NEUTRAL", "checks": sig["checks"], "source": "pine",
                                       "values": {"rsi": sig["rsi"], "atr_pct": sig["atr"] / sig["close"] * 100}}
                elif S.signal_source == "ut" and len(st.candles.bars) > S.ut_atr_period + 5:
                    sig = ut.last_bar(ut.enrich(st.candles.frame()))      # display only, never traded
                    st.signal_check = {"side": "NEUTRAL", "checks": sig["checks"], "source": "ut",
                                       "values": {"trail": sig["trail"], "gap": sig["gap"],
                                                  "atr_pct": sig["atr"] / sig["close"] * 100}}
            except Exception as e:
                self.emit_log("warn", f"{pair}: history load failed ({e})")
            return st

        new = [p for p in dict.fromkeys(pairs) if p not in self.pairs]
        for pair, st in zip(new, await self._gather_limited(new, prepare)):
            if isinstance(st, Exception):
                self.emit_log("warn", f"{pair}: could not be added ({st})")
                continue
            self.pairs[pair] = st
        await self.stream.subscribe(pairs)
        self.broadcast("universe", {"pairs": list(self.pairs)})

    async def remove_pairs(self, pairs: list[str]):
        drop = [p for p in pairs if p in self.pairs and p not in self.positions]
        await self.stream.unsubscribe(drop)
        for p in drop:
            self.pairs.pop(p, None)
        if drop:
            self.broadcast("universe", {"pairs": list(self.pairs)})

    async def _load_history(self, st: PairState):
        now = int(time.time())
        span = S.history_bars * S.timeframe_min * 60
        raw = await self.client.candles_range(st.pair, now - span, now, "5")
        bars = self._aggregate(raw)
        st.candles.load(bars)
        if bars:
            st.last_signal_bar = bars[-1]["time"]  # history is for indicators only, never traded
        if raw:
            st.ltp = st.ltp or raw[-1]["close"]

    def _aggregate(self, raw5: list[dict]) -> list[dict]:
        if not raw5:
            return []
        df = pd.DataFrame(raw5)
        df.index = pd.to_datetime(df["time"], unit="ms", utc=True)
        agg = resample(df[["open", "high", "low", "close", "volume"]], S.timeframe_min)
        now_bucket = (int(time.time() * 1000) // (S.timeframe_min * 60_000)) * S.timeframe_min * 60_000
        out = []
        for ts, r in agg.iterrows():
            t = int(ts.timestamp() * 1000)
            if t >= now_bucket:
                continue  # never treat the forming bar as closed
            out.append({"time": t, "open": float(r.open), "high": float(r.high), "low": float(r.low),
                        "close": float(r.close), "volume": float(r.volume)})
        return out

    async def _rescan_loop(self):
        if S.pairs:
            return
        while True:
            await asyncio.sleep(S.rescan_hours * 3600)
            try:
                new = await self.select_universe()
                await self.remove_pairs([p for p in self.pairs if p not in new])
                added = [p for p in new if p not in self.pairs]
                await self.add_pairs(added)
                self._assign_scan_bots(new)
                self.emit_log("info", f"Universe refreshed: {len(self.pairs)} coins, {len(added)} new"
                              if S.scan_bots else f"Universe refreshed: {', '.join(self.pairs)}")
            except Exception as e:
                self.emit_log("warn", f"Rescan failed: {e}")

    # ================================================================ scan bots (Dec28)
    def _assign_scan_bots(self, ranked: list[str]) -> None:
        """Give every coin exactly one bot. Coins with an open trade keep an owner for
        when the trade ends, but until then only the trade manager handles them."""
        hands = scan_desk.deal([p for p in ranked if p in self.pairs], S.scan_bots)
        self.scan_owner = {p: i + 1 for i, hand in enumerate(hands) for p in hand}
        if hands:
            self.emit_log("info", f"{S.scan_bots} scan bots share {len(self.scan_owner)} tradable coins: "
                          + ", ".join(f"bot {i + 1} has {len(h)}" for i, h in enumerate(hands)))
            self.broadcast("scan", self.scan_view())

    def scan_view(self) -> dict:
        out = []
        for i in range(1, S.scan_bots + 1):
            mine = [p for p, b in self.scan_owner.items() if b == i]
            out.append({"bot": i, "coins": len(mine),
                        "managed": sum(1 for p in mine if p in self.positions),
                        "last": self._scan_last.get(i)})
        return {"bots": out, "picks_per_bar": S.scan_picks_per_bar}

    async def _nominate(self, st: PairState, side: int, atr_value: float, mode: str, label: str,
                        signal_bar: int = 0) -> None:
        """A signal cleared every local gate. Collect it with the rest of this bar's so
        only the best ones cost a prompt. A flip that just gave up its slot goes
        straight through: its claim lasts only while its handler is running."""
        bot = self.scan_owner.get(st.pair, 0)
        if not bot or st.pair in self._slot_reservations:
            await self._try_enter(st, side, atr_value, mode, label, signal_bar=signal_bar)
            return
        cand = {"st": st, "side": side, "atr": atr_value, "mode": mode, "label": label,
                "bar": signal_bar, "bot": bot, "at": time.time(),
                "score": scan_desk.score(st.signal_check or {}),
                "turnover": st.volume_24h * st.price()}
        first = signal_bar not in self._nominations
        self._nominations.setdefault(signal_bar, []).append(cand)
        if first:
            asyncio.create_task(self._run_desk(signal_bar))

    async def _run_desk(self, bar: int) -> None:
        """Rank one bar's nominations and send the best to the LLM, one at a time."""
        try:
            await asyncio.sleep(S.scan_collect_sec)
            cands = self._nominations.pop(bar, [])
            # Drop what could never be entered before ranking, so it cannot use a pick.
            open_to = []
            for c in cands:
                why = self._entry_blocker(c["st"].pair, c["side"])
                if not why or self._holdable(why):
                    open_to.append(c)
            picks = scan_desk.shortlist(open_to, S.scan_picks_per_bar)
            for c in picks:
                self._scan_last[c["bot"]] = {"pair": c["st"].pair, "signal": c["label"],
                                             "score": round(c["score"], 2), "at": c["at"]}
            self.emit_log("info", f"Scan desk: {len(cands)} signal(s), {len(open_to)} enterable"
                          + (", sending " + ", ".join(
                              f"{c['st'].pair} {c['label']} (bot {c['bot']}, score {c['score']:.2f})"
                              for c in picks) if picks else ", nothing to send"))
            self.broadcast("scan", self.scan_view())
            async with self._desk_lock:
                for c in picks:
                    st, waited = c["st"], time.time() - c["at"]
                    if waited > S.scan_pick_max_age_sec:
                        self.emit_log("info", f"{st.pair} {c['label']} pick dropped: waited {waited:.0f}s "
                                              f"for the LLM (limit {S.scan_pick_max_age_sec:g}s)")
                    elif self.pairs.get(st.pair) is st:       # not removed by a rescan
                        await self._try_enter(st, c["side"], c["atr"], c["mode"], c["label"],
                                              signal_bar=c["bar"])
        except Exception as exc:                         # noqa: BLE001 - never break the engine
            log.exception("scan desk failed: %s", exc)

    async def _bar_candles(self, st: PairState, start: int, end: int) -> list[dict]:
        """Official candles for a closed bar. Every coin closes at the same second, so
        each bot fetches its own coins one after another; open trades skip the line."""
        bot = self.scan_owner.get(st.pair, 0)
        if not bot or st.pair in self.positions:
            return await self.client.candles(st.pair, start, end, "5")
        async with self._scan_locks.setdefault(bot, asyncio.Lock()):
            return await self.client.candles(st.pair, start, end, "5")

    # ================================================================ market events
    async def on_market_event(self, ev: str, channel: str, data: dict):
        if ev == "new-trade":
            pair = pair_from(channel, data)
            st = self.pairs.get(pair)
            if not st:
                return
            price, qty, ts = float(data.get("p") or 0), float(data.get("q") or 0), int(float(data.get("T") or 0))
            if price <= 0:
                return
            await self._on_price(st, price, ts or int(time.time() * 1000), qty, trade=True)
        elif ev == "price-change":
            pair = pair_from(channel, data)
            st = self.pairs.get(pair)
            if st and data.get("p"):
                ts = int(float(data.get("T") or 0))
                if ts >= st.ltp_ts:
                    await self._on_price(st, float(data["p"]), ts or int(time.time() * 1000), 0.0, trade=False)
        elif ev in ("depth-snapshot", "depth-update"):
            pair = pair_from(channel, data)
            st = self.pairs.get(pair)
            if st:
                st.book.apply(data, snapshot=(ev == "depth-snapshot"))
                top = (st.book.best_bid(), st.book.best_ask())
                if top != self._book_top.get(pair):
                    self._book_top[pair] = top
                    self.broadcast("book", {"pair": pair, "bid": top[0], "ask": top[1]})
        elif ev == "currentPrices@futures#update":
            await self._apply_prices(data.get("prices") or {}, from_stream=True)

    async def _apply_prices(self, prices: dict, from_stream: bool):
        """Ticker snapshot for every pair (mark, funding, 24h, last price).

        A thin pair - XAU, PAXG, CL - can go minutes between trade prints while the
        socket stays busy with BTC and ETH. This used to assign st.ltp straight from
        the ticker, so the dashboard number moved but tm.check_tick never ran on it:
        the stop, target, loss cap and profit lock for that pair were only evaluated
        on its own sparse trades and on bar closes. The REST fallback in _clock()
        would have covered it, but it is gated on the WHOLE stream being quiet, which
        it never is when a liquid pair is in the basket.

        The ticker price now goes through _on_price(trade=False), the same path the
        REST fallback uses, so protection is evaluated against every price the user
        can see. trade=False keeps it out of the candle builder: signals stay
        trade-driven and reconciled against the exchange's official candles.
        """
        changed, ticks = [], []
        now = time.time()
        for pair, d in prices.items():
            st = self.pairs.get(pair)
            if not st:
                continue
            if d.get("mp"):
                st.mark = float(d["mp"])
            if d.get("fr") is not None:
                st.funding_rate = float(d["fr"])
            if d.get("pc") is not None:
                st.change_24h = float(d["pc"])
            if d.get("v") is not None:
                st.volume_24h = float(d["v"])
            ls = float(d["ls"]) if d.get("ls") else 0.0
            # Only stand in while the pair's own TRADE stream is quiet; a live trade
            # feed is always the better price.
            if ls > 0 and now - st.trade_local > 5:
                ticks.append((st, ls, int(float(d.get("btST") or now * 1000))))
            elif self.positions.get(pair) and d.get("mp"):
                # Mark moved but the trade feed owns the last price. Liquidation is
                # keyed off mark, so still re-check with what we have.
                ticks.append((st, st.price(), int(now * 1000)))
            changed.append({"pair": pair, "mark": st.mark, "fr": st.funding_rate, "pc": st.change_24h,
                            "ltp": ls or st.ltp, "quiet": round(now - st.trade_local, 1)
                            if st.trade_local else None})
        if changed:
            self.broadcast("stats", {"items": changed})
        for st, price, ts in ticks:
            if price > 0:
                await self._on_price(st, price, ts or int(now * 1000), 0.0, trade=False)

    async def _on_price(self, st: PairState, price: float, ts_ms: int, qty: float, trade: bool):
        now = time.time()
        st.ltp, st.ltp_ts, st.ltp_local = price, ts_ms, now
        st.last_latency_ms = max(0.0, now * 1000 - ts_ms)
        closed = None
        if trade:
            st.trade_local = now
            st.recent_trades.append((ts_ms, price, qty))
            closed = st.candles.on_trade(price, qty, ts_ms)
        cur = st.candles.current
        self.broadcast("tick", {"pair": st.pair, "p": price, "q": qty, "t": ts_ms,
                                "lat": round(st.last_latency_ms), "bar": cur})
        if closed:
            asyncio.create_task(self._finalize_bar(st, closed["time"]))
        pos = self.positions.get(st.pair)
        if pos:
            action = tm.check_tick(pos, price, st.mark)
            if action == "lock_moved":
                # Reserve/report synchronously. The old code scheduled an async task here,
                # allowing several ticks to queue the same lock movement before the first
                # task updated locked_reported, which caused repeated identical log lines.
                self._report_profit_lock(pos)
            elif action:
                asyncio.create_task(self._handle_exit(pos, action))

    # ================================================================ bar close
    async def _finalize_bar(self, st: PairState, bar_time: int):
        await asyncio.sleep(4)  # let the exchange publish the official 5m candles
        try:
            end = int((bar_time + S.timeframe_min * 60_000) / 1000)
            raw = await self._bar_candles(st, end - 2 * S.timeframe_min * 60 - 300, end + 60)
            st.candles.replace_closed(self._aggregate(raw))
        except Exception as e:
            log.debug("reconcile failed %s: %s", st.pair, e)
        df = st.candles.frame()
        self.broadcast("bar_closed", {"pair": st.pair, "bar": st.candles.bars[-1] if st.candles.bars else None})
        pos = self.positions.get(st.pair)
        active = S.signal_source
        # A position is ALWAYS managed by the rules it was opened under, even if
        # SIGNAL_SOURCE has been changed since. Only the active source may open new
        # trades. That way flipping the controller mid-flight never orphans a live
        # position, and never hands it to a script that knows nothing about it.
        if pos and pos.mode == "builtin":
            await self._manage_on_bar(st, df)
        if pos and tm.llm_plan(pos.mode):
            # Astra_CNov10. Managed by the LLM's plan. The chart handlers below
            # still run for the active source (signals, dashboard), but their
            # `elif pos: return` keeps them off this trade and off new entries
            # on this pair.
            await self._llm_manage_on_bar(st, df)
        if active == "pine" or (pos and pos.mode == "pine"):
            await self._pine_on_bar(st, df, bar_time, allow_entry=(active == "pine"))
        if active == "ut" or (pos and pos.mode == "ut"):
            await self._ut_on_bar(st, df, bar_time, allow_entry=(active == "ut"))
        if active == "builtin" and not (pos and pos.mode != "builtin"):
            await self._maybe_enter(st, df)

    # ---------------------------------------------------------------- pine flow
    async def _pine_on_bar(self, st: PairState, df: pd.DataFrame, bar_time: int,
                           allow_entry: bool = True):
        """Release the flip's slot claim however this bar ends - see _reserve_slot."""
        try:
            await self._pine_on_bar_inner(st, df, bar_time, allow_entry)
        finally:
            self._release_slot(st.pair)

    async def _pine_on_bar_inner(self, st: PairState, df: pd.DataFrame, bar_time: int,
                                 allow_entry: bool = True):
        if df is None or len(df) < S.pine_ema_slow + 5 or not st.candles.bars:
            return
        newest = st.candles.bars[-1]["time"]
        # Freshness: only the bar that just closed, only once, only if we are on time.
        if bar_time != newest or newest <= st.seen_bar("pine"):
            return
        st.mark_bar("pine", newest)
        age = time.time() - (newest + S.timeframe_min * 60_000) / 1000
        d = pine.enrich(df)
        sig = pine.last_bar(d)
        side_txt = "BUY" if sig["long"] else "SELL" if sig["short"] else "NEUTRAL"
        side = 1 if sig["long"] else -1 if sig["short"] else 0
        conf = confirm.evaluate(df, st.book, side) if side and S.confirm_enabled else None
        amd = structure.evaluate(df, side) if side and S.amd_enabled else None
        eq = entryq.evaluate(df, side, conf, amd) if side and S.entry_quality_enabled else None
        st.signal_check = {"side": side_txt, "checks": sig["checks"], "at": newest, "source": "pine",
                           "values": {"rsi": sig["rsi"], "atr": sig["atr"], "atr_pct": sig["atr"] / sig["close"] * 100,
                                      "ema20": sig["fast"], "ema50": sig["slow"]},
                           "confirmation": conf.to_dict() if conf else None,
                           "market_structure": amd.to_dict() if amd else None,
                           "entry_quality": eq.to_dict() if eq else None}
        self.broadcast("signal", {"pair": st.pair, **st.signal_check})
        if age > S.signal_max_age_sec:
            if side_txt != "NEUTRAL":
                self.emit_log("warn", f"{st.pair} {side_txt} ignored: signal is {age:.0f}s old (limit {S.signal_max_age_sec:.0f}s)")
            return

        pos = self.positions.get(st.pair)
        if pos and pos.mode == "pine" and not pos.closing:
            opposite = sig["short"] if pos.side > 0 else sig["long"]
            flip = sig["x_dn_slow"] if pos.side > 0 else sig["x_up_slow"]
            lock = pos.be_done and (sig["close"] < sig["fast"] if pos.side > 0 else sig["close"] > sig["fast"])
            reason = ("reverse_signal" if opposite else "trend_flip" if flip else
                      "profit_lock" if lock else None)
            # Astra_Oct_30V1: only the REVERSAL reasons are gated. profit_lock is a
            # protective exit on a trade that is already past breakeven, not a
            # reversal, so it still fires with EXIT_ON_REVERSAL off.
            if reason in ("reverse_signal", "trend_flip") and not S.exit_on_reversal:
                self.emit_log("info", f"{st.pair} Pine {reason} against the open "
                                      f"{'LONG' if pos.side > 0 else 'SHORT'} ignored: "
                                      f"EXIT_ON_REVERSAL is off, holding to stop/target")
                return
            if not reason:
                return
            if reason in ("reverse_signal", "trend_flip"):
                self._reserve_slot(st.pair)      # see _reserve_slot
            await self._close(pos, pos.qty, reason)
        elif pos:
            return  # a built-in position is managed by its own rules

        if not side or not allow_entry or st.pair in self.positions:
            return
        if conf and not conf.allow:
            self.emit_log("info", f"{st.pair} {side_txt} signal skipped: volume/depth confirmation "
                         f"{conf.score}/{conf.max_score} | {'; '.join(conf.reasons)}")
            return
        if conf:
            self.emit_log("info", f"{st.pair} {side_txt} volume/depth confirm {conf.score}/{conf.max_score} | "
                         f"{' ; '.join(conf.reasons)}")
        if amd:
            self.emit_log("info", f"{st.pair} {side_txt} AMD/Volume {amd.state} {amd.score}/{amd.max_score} | "
                         f"{' ; '.join(amd.reasons)}")
            if amd.strong_opposite:
                self.emit_log("info", f"{st.pair} {side_txt} signal skipped: strong opposite AMD/volume structure")
                return
        if eq:
            self.emit_log("info", f"{st.pair} {side_txt} EntryQuality {eq.score}/{eq.max_score} "
                         f"(need {eq.required}) | {' ; '.join(eq.reasons)}")
            if not eq.allow:
                self.emit_log("info", f"{st.pair} {side_txt} signal skipped: NULL_ENTRY protection / entry quality gate")
                return
        guard = self._adaptive_reentry_blocker(st.pair, side, df)
        if guard:
            self.emit_log("info", f"{st.pair} {side_txt} signal skipped: {guard}")
            return
        regime = self._direction_health_blocker(side, df, conf)
        if regime:
            self.emit_log("info", f"{st.pair} {side_txt} signal skipped: {regime}")
            return
        await self._nominate(st, side, sig["atr"], "pine", side_txt, signal_bar=newest)

    # ------------------------------------------------------------------ UT Bot flow
    async def _ut_on_bar(self, st: PairState, df: pd.DataFrame, bar_time: int,
                         allow_entry: bool = True):
        """Release the flip's slot claim however this bar ends - see _reserve_slot.

        The body below has a dozen early returns (thin flip, confirmation, AMD,
        entry quality, re-entry guard, regime guard, and the gate itself), so the
        release lives here rather than being repeated at each one and eventually
        missed at one of them. A leaked claim would silently cost a slot until it
        timed out.
        """
        try:
            await self._ut_on_bar_inner(st, df, bar_time, allow_entry)
        finally:
            self._release_slot(st.pair)

    async def _ut_on_bar_inner(self, st: PairState, df: pd.DataFrame, bar_time: int,
                               allow_entry: bool = True):
        """UT Bot is always-in on the chart: every flip exits one side and enters the
        other. The bot deliberately is NOT always-in. A flip closes the open trade
        immediately, and the new side then has to pass the same entry gates as any
        other signal. If it fails them the bot sits flat rather than mounting a fresh
        trade into the chop that just stopped it out.
        """
        if df is None or len(df) < S.ut_atr_period + 5 or not st.candles.bars:
            return
        newest = st.candles.bars[-1]["time"]
        if bar_time != newest or newest <= st.seen_bar("ut"):
            return
        st.mark_bar("ut", newest)
        age = time.time() - (newest + S.timeframe_min * 60_000) / 1000
        d = ut.enrich(df)
        sig = ut.last_bar(d)
        side_txt = "BUY" if sig["long"] else "SELL" if sig["short"] else "NEUTRAL"
        side = 1 if sig["long"] else -1 if sig["short"] else 0
        # A flip printing right on top of the trailing line is the one most likely to
        # flip straight back. Optional, off by default (UT_MIN_GAP_FRAC=0).
        thin = bool(side) and sig["gap"] < S.ut_min_gap_frac
        conf = confirm.evaluate(df, st.book, side) if side and S.confirm_enabled else None
        amd = structure.evaluate(df, side) if side and S.amd_enabled else None
        eq = entryq.evaluate(df, side, conf, amd) if side and S.entry_quality_enabled else None
        st.signal_check = {"side": side_txt, "checks": sig["checks"], "at": newest, "source": "ut",
                           "values": {"trail": sig["trail"], "gap": sig["gap"], "atr": sig["atr"],
                                      "atr_pct": sig["atr"] / sig["close"] * 100,
                                      "ut_atr": sig["ut_atr"], "state": sig["state"]},
                           "confirmation": conf.to_dict() if conf else None,
                           "market_structure": amd.to_dict() if amd else None,
                           "entry_quality": eq.to_dict() if eq else None}
        self.broadcast("signal", {"pair": st.pair, **st.signal_check})
        if age > S.signal_max_age_sec:
            if side_txt != "NEUTRAL":
                self.emit_log("warn", f"{st.pair} {side_txt} ignored: signal is {age:.0f}s old "
                                      f"(limit {S.signal_max_age_sec:.0f}s)")
            return

        pos = self.positions.get(st.pair)
        if pos and pos.mode == "ut" and not pos.closing:
            opposite = sig["short"] if pos.side > 0 else sig["long"]
            # State backstop: if the trailing line flipped against the trade on an
            # earlier bar we never saw (restart, dropped feed), treat it as a flip now
            # rather than holding a trade the chart has already abandoned.
            stale_flip = sig["state"] == -pos.side and not opposite
            # Astra_Oct_30V1: EXIT_ON_REVERSAL=false holds the trade through the flip
            # and leaves the exit to the stop, target and protection ladder. The new
            # side is not entered either - the pair already has a position, and the
            # `st.pair in self.positions` guard below stops it.
            if not S.exit_on_reversal:
                if opposite or stale_flip:
                    self.emit_log("info", f"{st.pair} UT flip against the open "
                                          f"{'LONG' if pos.side > 0 else 'SHORT'} ignored: "
                                          f"EXIT_ON_REVERSAL is off, holding to stop/target")
                return
            if opposite or stale_flip:
                # Claim the slot BEFORE giving it up, so the flip is not outbid for
                # its own vacancy by an older held signal while it waits at the chat.
                self._reserve_slot(st.pair)
                await self._close(pos, pos.qty, "reverse_signal" if opposite else "trend_flip")
            else:
                return
        elif pos:
            return  # opened under another source; its own handler manages it

        if not side or not allow_entry or st.pair in self.positions:
            return
        if thin:
            self.emit_log("info", f"{st.pair} {side_txt} signal skipped: flip is only "
                                  f"{sig['gap']:.2f} of the ATR band clear of the trailing line "
                                  f"(need {S.ut_min_gap_frac:g})")
            return
        if conf and not conf.allow:
            self.emit_log("info", f"{st.pair} {side_txt} signal skipped: volume/depth confirmation "
                                  f"{conf.score}/{conf.max_score} | {'; '.join(conf.reasons)}")
            return
        if conf:
            self.emit_log("info", f"{st.pair} {side_txt} volume/depth confirm {conf.score}/{conf.max_score} | "
                                  f"{' ; '.join(conf.reasons)}")
        if amd:
            self.emit_log("info", f"{st.pair} {side_txt} AMD/Volume {amd.state} {amd.score}/{amd.max_score} | "
                                  f"{' ; '.join(amd.reasons)}")
            if amd.strong_opposite:
                self.emit_log("info", f"{st.pair} {side_txt} signal skipped: strong opposite AMD/volume structure")
                return
        if eq:
            self.emit_log("info", f"{st.pair} {side_txt} EntryQuality {eq.score}/{eq.max_score} "
                                  f"(need {eq.required}) | {' ; '.join(eq.reasons)}")
            if not eq.allow:
                self.emit_log("info", f"{st.pair} {side_txt} signal skipped: NULL_ENTRY protection / entry quality gate")
                return
        guard = self._adaptive_reentry_blocker(st.pair, side, df)
        if guard:
            self.emit_log("info", f"{st.pair} {side_txt} signal skipped: {guard}")
            return
        regime = self._direction_health_blocker(side, df, conf)
        if regime:
            self.emit_log("info", f"{st.pair} {side_txt} signal skipped: {regime}")
            return
        await self._nominate(st, side, sig["atr"], "ut", side_txt, signal_bar=newest)

    async def _manage_on_bar(self, st: PairState, df: pd.DataFrame):
        pos = self.positions.get(st.pair)
        if not pos or pos.closing:
            return
        a = strategy.current_atr(df)
        if tm.update_trail(pos, a):
            self.emit_log("info", f"{st.pair} trailing stop → {pos.stop:.6g}")
            self._persist(pos)
        # Astra_Oct_30V1: the built-in structural exit is a reversal exit too (a
        # closed bar beyond EMA50 against the trade), so EXIT_ON_REVERSAL gates it
        # as well. The trailing stop above is NOT gated - it only ever tightens.
        if S.exit_on_reversal and strategy.structural_exit(df, pos.side):
            await self._handle_exit(pos, "trend_reversal")

    async def _llm_manage_on_bar(self, st: PairState, df: pd.DataFrame):
        """Bar-close management for an LLM-planned trade (Astra_CNov10 + Nov25_fix).

        Order:
          1. ATR trail from the original plan
          2. Local structure ratchet (dynamic stop behind newest swing)
          3. LLM live monitor (ChatGPT reviews open position, may tighten /
             extend target / partial / exit) under hard safety guardrails
        Tick-level exits (dollar stop, profit lock, plan stop/target) stay in
        trade_manager.check_tick.
        """
        pos = self.positions.get(st.pair)
        if not pos or pos.closing or not tm.llm_plan(pos.mode):
            return
        atr = strategy.current_atr(df)
        # Fix3: PairState has no `.last`; reading it raised on every bar close, so
        # the monitor never ran and the moves below were never saved.
        ltp = float(st.price() or pos.entry)
        changed = False

        if tm.update_plan_trail(pos, atr):
            self.emit_log("info", f"{st.pair} LLM plan trail ({pos.trail_atr_mult:g} ATR) "
                                  f"→ stop {pos.stop:.6g}")
            changed = True

        # Local structure ratchet: tighten stop behind newest favourable swing.
        pos.monitor_bars = int(pos.monitor_bars or 0) + 1
        if S.dynamic_structure_stop and df is not None and len(df) >= 5:
            look = max(3, int(S.dynamic_structure_lookback))
            window = df.iloc[-look:]
            try:
                swing_hi = float(window["high"].max())
                swing_lo = float(window["low"].min())
            except Exception:                            # noqa: BLE001
                swing_hi = swing_lo = 0.0
            if tm.apply_structure_stop(pos, swing_hi, swing_lo, atr or pos.atr or 0.0, ltp=ltp):
                self.emit_log("info", f"{st.pair} structure stop → {pos.stop:.6g} "
                                      f"(swing lookback {look})")
                changed = True

        # Save before asking the chat: that wait can last minutes, and the trade may
        # be closed (and its row deleted) before it returns.
        if changed:
            self._persist(pos)
            self.broadcast("positions", {"items": self.positions_view()})

        # LLM live monitor: ChatGPT reviews the open trade.
        adverse = tm.adverse_r_from_peak(pos, ltp)
        if (S.llm_monitor_enabled and self.llm.enabled()
                and tm.monitor_due(pos, adverse_r_now=adverse)):
            await self._llm_monitor_position(st, pos, df, atr, ltp)

    def _still_open(self, pos: tm.Position) -> bool:
        """This exact trade is live. Check after any await: a stop can close it (and
        the pair can even be re-entered) meanwhile, and saving a closed position
        would bring it back as a zero-quantity ghost on the next restart."""
        return self.positions.get(pos.pair) is pos and pos.qty > 0 and not pos.closing

    def _check_givebacks(self) -> None:
        """Every second: ask about a trade that is giving back profit now, not at bar close."""
        if not self.llm.enabled():
            return
        for pos in list(self.positions.values()):
            st = self.pairs.get(pos.pair)
            if st is None or not tm.llm_plan(pos.mode) or pos.id in self._monitoring:
                continue
            ltp = st.price()
            if tm.giveback_due(pos, ltp):
                df = st.candles.frame()
                asyncio.create_task(self._llm_monitor_position(st, pos, df, strategy.current_atr(df), ltp))

    async def _llm_monitor_position(self, st: PairState, pos: tm.Position,
                                    df: pd.DataFrame, atr: float, ltp: float):
        """Ask ChatGPT about an open position and apply the safe subset of its reply."""
        if pos.id in self._monitoring:
            return
        self._monitoring.add(pos.id)
        pos.monitor_giveback_peak = pos.peak
        try:
            pos_snap = llm_gate.position_snapshot(pos, ltp, atr)
            # Reuse the entry snapshot builder for market context (direction-neutral).
            book = None
            try:
                m = st.book.depth_metrics(S.confirm_depth_levels)
                book = {"imbalance": m.get("imbalance"), "spread_pct": m.get("spread_pct"),
                        "bid_notional": m.get("bid_notional"), "ask_notional": m.get("ask_notional"),
                        "age_sec": round(st.book.age(), 2)}
            except Exception:                            # noqa: BLE001
                pass
            market = llm_gate.market_snapshot(
                st.pair, ltp, atr or pos.atr or 0.0, df, book,
                source=pos.trigger_source or "monitor", side=0)
            decision = await self.llm.monitor(st.pair, pos_snap, market)
            self.broadcast("llm", self.llm.view())
            if not self._still_open(pos):
                self.emit_log("info", f"{st.pair} LLM monitor {decision.action} ignored: "
                                      f"the trade closed while waiting for the reply")
                return
            if decision.error:
                return
            act = decision.action
            if act != "HOLD" and decision.confidence < S.llm_min_confidence:
                self.emit_log("info", f"{st.pair} LLM monitor {act} ignored: confidence "
                                      f"{decision.confidence:.2f} is below {S.llm_min_confidence:g}")
                act = "HOLD"
            # HOLD goes through too: it is what stamps the rate limit and counters.
            action = tm.apply_monitor_adjustment(
                pos, act,
                new_stop=decision.new_stop,
                new_target=decision.new_target,
                partial_pct=decision.partial_pct,
                reason=decision.reason,
                ltp=st.price())                          # the price now, not when asked
            self._persist(pos)
            self.broadcast("positions", {"items": self.positions_view()})
            if action == "monitor_exit":
                self.emit_log("info", f"{st.pair} LLM monitor EXIT: {decision.reason}")
                await self._handle_exit(pos, "monitor_exit")
            elif action == "partial_monitor":
                frac = pos.partial_frac if pos.partial_frac > 0 else 0.5
                qty = rm.round_step(pos.qty * frac, float(st.instrument.get("quantity_increment") or 0))
                if not 0 < qty < pos.qty:
                    pos.partial_done = True      # nothing resting: the request is spent
                    self._persist(pos)
                    self.emit_log("info", f"{st.pair} LLM monitor PARTIAL skipped: position too small to split")
                    return
                self.emit_log("info", f"{st.pair} LLM monitor PARTIAL {frac*100:.0f}%: "
                                      f"{decision.reason}")
                await self._close(pos, qty, "partial_monitor")
                if self._still_open(pos):
                    tm.on_partial_filled(pos)
                    self._persist(pos)
            elif action == "lock_moved":
                self.emit_log("info", f"{st.pair} LLM monitor {decision.action}: "
                                      f"stop={pos.stop:.6g} target={pos.tp1:.6g} | "
                                      f"{decision.reason}")
        except Exception as exc:                         # noqa: BLE001 - never break the engine
            log.exception("LLM monitor failed for %s: %s", st.pair, exc)
        finally:
            self._monitoring.discard(pos.id)

    async def _maybe_enter(self, st: PairState, df: pd.DataFrame):
        sig = strategy.evaluate(df)
        side = 1 if sig.side == "BUY" else -1 if sig.side == "SELL" else 0
        conf = confirm.evaluate(df, st.book, side) if side and S.confirm_enabled else None
        amd = structure.evaluate(df, side) if side and S.amd_enabled else None
        eq = entryq.evaluate(df, side, conf, amd) if side and S.entry_quality_enabled else None
        st.signal_check = {"side": sig.side, "checks": sig.checks, "values": sig.values,
                           "at": st.candles.bars[-1]["time"] if st.candles.bars else 0,
                           "confirmation": conf.to_dict() if conf else None,
                           "market_structure": amd.to_dict() if amd else None,
                           "entry_quality": eq.to_dict() if eq else None}
        self.broadcast("signal", {"pair": st.pair, **st.signal_check})
        if sig.side == "NEUTRAL":
            return
        if conf and not conf.allow:
            self.emit_log("info", f"{st.pair} {sig.side} signal skipped: volume/depth confirmation "
                         f"{conf.score}/{conf.max_score} | {'; '.join(conf.reasons)}")
            return
        if conf:
            self.emit_log("info", f"{st.pair} {sig.side} volume/depth confirm {conf.score}/{conf.max_score} | "
                         f"{' ; '.join(conf.reasons)}")
        if amd:
            self.emit_log("info", f"{st.pair} {sig.side} AMD/Volume {amd.state} {amd.score}/{amd.max_score} | "
                         f"{' ; '.join(amd.reasons)}")
            if amd.strong_opposite:
                self.emit_log("info", f"{st.pair} {sig.side} signal skipped: strong opposite AMD/volume structure")
                return
        if eq:
            self.emit_log("info", f"{st.pair} {sig.side} EntryQuality {eq.score}/{eq.max_score} "
                         f"(need {eq.required}) | {' ; '.join(eq.reasons)}")
            if not eq.allow:
                self.emit_log("info", f"{st.pair} {sig.side} signal skipped: NULL_ENTRY protection / entry quality gate")
                return
        guard = self._adaptive_reentry_blocker(st.pair, side, df)
        if guard:
            self.emit_log("info", f"{st.pair} {sig.side} signal skipped: {guard}")
            return
        regime = self._direction_health_blocker(side, df, conf)
        if regime:
            self.emit_log("info", f"{st.pair} {sig.side} signal skipped: {regime}")
            return
        await self._nominate(st, side, sig.atr, "builtin", sig.side,
                             signal_bar=st.candles.bars[-1]["time"] if st.candles.bars else 0)

    def _failed_same_side_streak(self, pair: str, side: int) -> int:
        """Count consecutive same-side trades that lost without ever becoming net-positive."""
        want = "LONG" if side > 0 else "SHORT"
        streak = 0
        for t in self.store.trades(80):
            if t.get("pair") != pair:
                continue
            if t.get("side") != want:
                break
            pnl = float(t.get("pnl_inr") or 0.0)
            best = float(t.get("max_pnl") or 0.0)
            reason = str(t.get("reason") or "").lower()
            failed = pnl < 0 and best <= 0 and ("stop" in reason or "liquid" in reason)
            if not failed:
                break
            streak += 1
        return streak

    def _adaptive_reentry_blocker(self, pair: str, side: int, df: pd.DataFrame) -> str | None:
        """After a failed same-symbol/same-side entry, demand stronger context.

        This is intentionally not a fixed time cooldown. A genuinely strong fresh
        setup can still enter immediately; repeated failures progressively raise the
        confirmation bar from 5/7 toward 7/7 quality checks.
        """
        if not S.reentry_guard_enabled:
            return None
        streak = self._failed_same_side_streak(pair, side)
        if streak <= 0:
            return None
        checks, _ = strategy.directional_quality(df, side)
        if "warming_up" in checks:
            return f"adaptive re-entry guard after {streak} failed trade(s): quality context still warming up"
        passed = sum(bool(v) for v in checks.values())
        required = min(S.reentry_guard_max_checks, S.reentry_guard_base_checks + streak - 1)
        missing_core = [k for k in ("htf", "volatility") if not checks.get(k)]
        if streak >= S.reentry_guard_require_volume_after and not checks.get("volume"):
            missing_core.append("volume")
        if passed < required or missing_core:
            extra = f"; missing {', '.join(missing_core)}" if missing_core else ""
            return f"adaptive re-entry guard after {streak} failed trade(s): quality {passed}/7, need {required}/7{extra}"
        self.emit_log("info", f"{pair} adaptive re-entry cleared after {streak} failed trade(s): quality {passed}/7")
        return None

    def _direction_health_blocker(self, side: int, df: pd.DataFrame, conf) -> str | None:
        """Portfolio-wide guard for a sudden same-direction failure cluster.

        A cluster is defined from recent *closed* trades, not open P&L. Only immediate
        failed entries (negative result, no meaningful positive excursion) count. The
        guard clears automatically when a new setup shows strong directional quality
        plus strong current volume/depth confirmation.
        """
        if not S.regime_guard_enabled:
            return None
        want = "LONG" if side > 0 else "SHORT"
        cutoff = time.time() - max(1, S.regime_guard_window_min) * 60
        recent = []
        for t in self.store.trades(120):
            if str(t.get("side") or "").upper() != want:
                continue
            if float(t.get("closed_at") or 0) < cutoff:
                continue
            recent.append(t)
            if len(recent) >= max(1, S.regime_guard_sample_size):
                break
        failures = []
        for t in recent:
            pnl = float(t.get("pnl_inr") or 0.0)
            reason = str(t.get("reason") or "").lower()
            # Oct06 NullTradeFix: a failed_entry_cut is by definition a trade that never
            # proved itself, so the extra max_pnl test was redundant - and wrong once
            # max_pnl is seeded from the first tick rather than pinned at 0.0.
            if pnl < 0 and reason == "failed_entry_cut":
                failures.append(t)
        if len(failures) < max(1, S.regime_guard_failures):
            return None

        checks, _ = strategy.directional_quality(df, side)
        passed = 0 if "warming_up" in checks else sum(bool(v) for v in checks.values())
        confirm_score = int(getattr(conf, "score", 0) or 0) if conf is not None else 0
        confirm_max = int(getattr(conf, "max_score", 0) or 0) if conf is not None else 0
        needed_confirm = min(max(0, S.regime_guard_recovery_confirm_score), confirm_max) if confirm_max else max(1, S.regime_guard_recovery_confirm_score)
        core_ok = bool(checks.get("htf") and checks.get("volatility") and checks.get("volume"))
        recovered = passed >= S.regime_guard_recovery_checks and core_ok and confirm_score >= needed_confirm
        if recovered:
            self.emit_log("info", f"Direction Health {want} recovered: quality {passed}/7, volume/depth {confirm_score}/{confirm_max}")
            return None

        symbols = ", ".join(str(t.get("pair") or "?").replace("B-", "") for t in failures[:4])
        return (f"Direction Health / Regime Guard: {len(failures)}/{len(recent)} recent {want} entries failed early "
                f"({symbols}); recovery needs quality {S.regime_guard_recovery_checks}/7 + "
                f"volume/depth {needed_confirm}/{confirm_max or 3}")

    @staticmethod
    def _correlation_group(pair: str) -> str | None:
        u = (pair or "").upper()
        if any(tok in u for tok in ("PAXG", "XAUT", "XAU_", "XAU-", "-XAU", "B-XAU")):
            return "GOLD"
        return None

    async def _try_enter(self, st: PairState, side: int, atr_value: float, mode: str, label: str,
                         signal_bar: int = 0):
        """All bars close at the same moment, so several pairs can signal together.
        Limits are checked INSIDE the lock, one entry at a time, after the previous
        entry has been added to positions, so the count can never overshoot.

        The LLM is asked BEFORE the lock is taken. A chat round trip can run a
        minute, and holding the entry lock for that long would queue every other
        pair behind this one. The local blockers are therefore checked twice:
        once up front, so a doomed entry never spends a prompt, and again inside
        the lock, where the answer still has to hold."""
        blocked = self._entry_blocker(st.pair, side)
        if blocked:
            # "No free slot" is the one blocker that is about the PORTFOLIO rather
            # than about this signal. The setup may still be perfectly good in two
            # minutes when a trade closes, so it is held rather than binned. Every
            # other blocker is a judgement on this entry and stays fatal.
            if self._holdable(blocked):
                self._hold_signal(st, side, atr_value, mode, label, signal_bar, blocked)
                return
            self.emit_log("info", f"{st.pair} {label} signal skipped: {blocked}")
            return

        # Oct_27V4. LLM_MODE=decide: the chat picks the side. The local signal
        # only got us here; the answer can be BUY, SELL or HOLD in either
        # direction of it, and it carries its own stop/target for _open to
        # guardrail. Every other mode keeps the Oct_26V3 confirmation flow.
        llm_levels = None
        if self.llm.enabled():
            if S.llm_mode == "decide":
                side, llm_levels = await self._llm_decide(st, side, label, atr_value, mode)
                if not side:
                    return
            else:
                ok = await self._llm_confirm(st, side, label, atr_value, mode)
                if not ok:
                    return

        async with self._entry_lock:
            blocked = self._entry_blocker(st.pair, side)
            if blocked:
                # A slot can fill while this signal was at the chat. Hold it again
                # rather than throwing away an answer we just waited a minute for.
                # In decide mode the held side is the CHAT's side, and the levels
                # it quoted go with it (see _hold_signal).
                if self._holdable(blocked):
                    self._hold_signal(st, side, atr_value, mode, label, signal_bar, blocked,
                                      llm_cleared=True, llm_levels=llm_levels)
                    return
                self.emit_log("info", f"{st.pair} {label} signal skipped: {blocked}")
                return
            self.pending.pop(st.pair, None)
            await self._open(st, side, atr_value, mode=mode, signal_bar=signal_bar,
                             llm_levels=llm_levels)

    async def _llm_confirm(self, st: PairState, side: int, label: str,
                           atr_value: float, mode: str) -> bool:
        """
        Signal -> prompt -> browser chat -> reply -> trade / no trade.

        Returns True when the order may be placed. Anything unclear returns
        False: the bot sits out rather than trading on a guess.
        """
        price_before = st.price()
        book = None
        try:
            book = {"bid": st.book.best_bid(), "ask": st.book.best_ask(), "mark": st.mark}
        except Exception:                                    # noqa: BLE001
            pass
        # Oct_20V2: the snapshot needs the side. Its extension / room-to-structure
        # metrics are direction-aware, so the model compares a number against a
        # threshold instead of working out which way "extended" cuts for a short.
        snap = llm_gate.market_snapshot(
            st.pair, price_before, atr_value, st.candles.frame(), book,
            checks=(st.signal_check or {}).get("checks"), source=mode, side=side)

        # Oct_26V2. The prompt promises that ANY of the five deterministic checks
        # answers HOLD - so a snapshot where one already fires does not need a
        # model to do the arithmetic, and asking for the answer costs a minute or
        # more of queue time during which the snapshot only gets staler. Enforce
        # the written contract locally instead: no prompt is spent, the signal is
        # skipped, and the model never gets the chance to misread 2.05 against a
        # 2.0 threshold. Missing metrics keep the check unfired, as in the prompt.
        # Advisory mode still asks - its contract is to observe the model, so the
        # flags are logged but not enforced. Set LLM_LOCAL_PREVETO=false for the
        # old always-ask behaviour.
        if S.llm_local_preveto:
            fired = llm_gate.local_vetoes(snap)
            if fired and S.llm_mode == "advisory":
                self.emit_log("info", f"{st.pair} {label}: local pre-veto flags "
                                      f"({'; '.join(fired.values())}) - advisory mode, "
                                      f"asking the chat anyway")
            elif fired:
                self.llm.note_local_veto(st.pair, label, fired)
                self.broadcast("llm", self.llm.view())
                self.emit_log("info", f"{st.pair} {label} signal skipped: local pre-veto "
                                      f"before the chat gate - {'; '.join(fired.values())}")
                return False

        self.emit_log("info", f"{st.pair} {label} signal -> asking {S.browser_base_url} "
                              f"to confirm ({S.llm_mode} mode)")
        decision = await self.llm.decide(st.pair, label, snap)
        self.broadcast("llm", self.llm.view())

        if decision.error:
            self.llm.note_outcome(False)
            if S.llm_on_failure == "trade":
                self.emit_log("warn", f"{st.pair} {label}: LLM gate unavailable "
                                      f"({decision.error}) - falling back to the local signal")
                return True
            self.emit_log("warn", f"{st.pair} {label} signal skipped: LLM gate unavailable "
                                  f"({decision.error})")
            return False

        agrees = decision.action == label
        opposes = decision.side == -side
        reason = decision.reason or "no reason given"

        if S.llm_mode == "advisory":
            verdict = "agrees" if agrees else ("opposes" if opposes else "says HOLD")
            self.emit_log("info", f"{st.pair} {label}: LLM {verdict} "
                                  f"({decision.confidence:.2f}) - advisory only, taking the trade")
            self.llm.note_outcome(True)
        elif S.llm_mode == "veto":
            if opposes:
                self.llm.note_outcome(False)
                self.emit_log("info", f"{st.pair} {label} signal skipped: LLM wants "
                                      f"{decision.action} ({decision.confidence:.2f}) - {reason}")
                return False
            self.llm.note_outcome(True)
        else:                                                # agree (default)
            if not agrees:
                self.llm.note_outcome(False)
                self.emit_log("info", f"{st.pair} {label} signal skipped: LLM said "
                                      f"{decision.action} ({decision.confidence:.2f}) - {reason}")
                return False
            # Nov23: LONGs need a higher confidence floor than shorts.
            min_conf = S.llm_min_confidence_long if decision.action == "BUY" else S.llm_min_confidence
            if decision.confidence < min_conf:
                self.llm.note_outcome(False)
                self.emit_log("info", f"{st.pair} {label} signal skipped: LLM agreed but only at "
                                      f"{decision.confidence:.2f}, below "
                                      f"{min_conf:g}"
                                      f"{' (LONG floor)' if decision.action == 'BUY' else ''} - {reason}")
                return False
            self.llm.note_outcome(True)

        # The market kept moving while the model was thinking.
        price_now = st.price()
        if price_before and price_now and S.llm_max_price_drift_pct > 0:
            drift = (price_now - price_before) / price_before * 100 * side
            if abs(drift) > S.llm_max_price_drift_pct:
                self.emit_log("info", f"{st.pair} {label} signal skipped: price moved "
                                      f"{drift:+.2f}% during the {decision.latency_s:.0f}s LLM wait "
                                      f"(limit {S.llm_max_price_drift_pct:g}%)")
                return False

        self.emit_log("trade", f"{st.pair} {label} confirmed by LLM "
                               f"({decision.confidence:.2f}) in {decision.latency_s:.0f}s - {reason}")
        return True

    async def _llm_decide(self, st: PairState, side: int, label: str,
                          atr_value: float, mode: str) -> tuple[int, dict | None]:
        """Oct_27V4. LLM_MODE=decide: signal -> prompt -> chat -> DIRECTION + levels.

        The local signal (``side``/``label``) is only the trigger that paid for
        the prompt. The snapshot goes out direction-neutral and the model
        replies BUY / SELL / HOLD with its own stop-loss and target. Returns
        (side, levels): side 0 means no trade, and levels is the model's raw
        {stop, target, ref} for _open to run through resolve_levels - the
        engine never trusts a chat model's numbers on their own.
        """
        price_before = st.price()
        book = None
        try:
            book = {"bid": st.book.best_bid(), "ask": st.book.best_ask(), "mark": st.mark}
        except Exception:                                    # noqa: BLE001
            pass
        # side=0: no direction-aware metric (extension, room-to-swing, HTF
        # alignment) is computed, so nothing in the snapshot hints at an answer.
        snap = llm_gate.market_snapshot(
            st.pair, price_before, atr_value, st.candles.frame(), book,
            checks=None, source=mode, side=0)
        if S.llm_sizing != "off":
            # Nov25: the real (here: paper) wallet, so ChatGPT sizes in margin terms
            # against what is actually there - the same number live trading will read.
            snap["wallet"] = {"equity": round(self.equity(), 2),
                              "free_margin": round(self.free_margin(), 2)}
        # Astra_CNov10. The rails resolve_plan will apply, as distances, so the
        # model quotes levels that survive them instead of being clamped after.
        if S.llm_levels_mode != "local":
            try:
                limits = llm_gate.plan_limits(price_before, rm.effective_fee(st.instrument))
            except Exception:                                # noqa: BLE001
                limits = {}
            if limits:
                snap["limits"] = limits

        # The five pre-veto checks stay available behind the dashboard switch.
        # They were tuned against the LOCAL signal's side, so when enabled they
        # judge the trigger, not the model: a snapshot that fails them was never
        # worth a prompt under Oct_26V2 logic and still is not. Default OFF.
        if S.llm_local_preveto:
            snap_side = llm_gate.market_snapshot(
                st.pair, price_before, atr_value, st.candles.frame(), None,
                checks=None, source=mode, side=side)
            fired = llm_gate.local_vetoes(snap_side)
            if fired:
                self.llm.note_local_veto(st.pair, label, fired)
                self.broadcast("llm", self.llm.view())
                self.emit_log("info", f"{st.pair} {label} signal skipped: local pre-veto "
                                      f"(dashboard switch ON) - {'; '.join(fired.values())}")
                return 0, None

        self.emit_log("info", f"{st.pair} {label} signal -> asking {S.browser_base_url} "
                              f"to decide the direction and quote levels")
        decision = await self.llm.decide(st.pair, label, snap)
        self.broadcast("llm", self.llm.view())

        if decision.error:
            self.llm.note_outcome(False)
            if S.llm_on_failure == "trade":
                self.emit_log("warn", f"{st.pair} {label}: LLM gate unavailable "
                                      f"({decision.error}) - falling back to the local signal")
                return side, None
            self.emit_log("warn", f"{st.pair} {label} signal skipped: LLM gate unavailable "
                                  f"({decision.error})")
            return 0, None

        reason = decision.reason or "no reason given"
        if decision.action == "HOLD":
            self.llm.note_outcome(False)
            self.emit_log("info", f"{st.pair} {label} signal skipped: LLM says HOLD "
                                  f"({decision.confidence:.2f}) - {reason}")
            return 0, None

        # Confidence floor. A low-confidence BUY/SELL is the model hedging; the
        # bot does not spend risk on a hedge.
        # Nov23: LONGs need a higher confidence floor than shorts.
        min_conf = S.llm_min_confidence_long if decision.action == "BUY" else S.llm_min_confidence
        if decision.confidence < min_conf:
            self.llm.note_outcome(False)
            self.emit_log("info", f"{st.pair} {label} signal skipped: LLM said "
                                  f"{decision.action} but only at {decision.confidence:.2f}, "
                                  f"below {min_conf:g}"
                                  f"{' (LONG floor)' if decision.action == 'BUY' else ''} - {reason}")
            return 0, None

        if decision.side == -side:
            self.emit_log("info", f"{st.pair} LLM REVERSES the {label} signal: taking "
                                  f"{decision.action} ({decision.confidence:.2f}) - {reason}")
        else:
            self.emit_log("info", f"{st.pair} LLM picks {decision.action} "
                                  f"({decision.confidence:.2f}) - {reason}")
        self.llm.note_outcome(True)

        # The market kept moving while the model was thinking. The drift budget
        # is applied against the direction the MODEL chose, which is the side
        # about to be traded.
        price_now = st.price()
        if price_before and price_now and S.llm_max_price_drift_pct > 0:
            drift = (price_now - price_before) / price_before * 100 * decision.side
            if abs(drift) > S.llm_max_price_drift_pct:
                self.llm.note_outcome(False)
                self.emit_log("info", f"{st.pair} signal skipped: price moved "
                                      f"{drift:+.2f}% during the {decision.latency_s:.0f}s LLM wait "
                                      f"(limit {S.llm_max_price_drift_pct:g}%)")
                return 0, None

        levels = None
        if decision.has_levels:
            # Astra_CNov10: the whole plan travels with the side - stop, target
            # and the optional partial / breakeven / trail / time-stop fields.
            levels = decision.plan(price_before or 0.0)
        elif S.llm_levels_mode != "local" and not S.llm_fallback_levels:
            # The model answered with a side but no usable levels, and the
            # config refuses local fallbacks: a side without geometry cannot
            # be sized, so the trade is dropped rather than invented.
            self.emit_log("info", f"{st.pair} signal skipped: LLM gave no stop/target "
                                  f"and LLM_FALLBACK_LEVELS=false")
            return 0, None
        elif S.llm_levels_mode != "local":
            self.emit_log("info", f"{st.pair} LLM gave no stop/target - "
                                  f"local ATR levels will be used")
        self.emit_log("trade", f"{st.pair} LLM decision {decision.action} "
                               f"({decision.confidence:.2f}) in {decision.latency_s:.0f}s - {reason}")
        return decision.side, levels

    # ---------------------------------------------------------- slot reservations
    def _reserve_slot(self, pair: str) -> None:
        """Claim the slot a reversing pair is about to vacate.

        A UT or Pine flip closes the open trade and then asks to enter the other
        side. Closing frees a slot and fires _release_pending, and the new side
        still has to clear the chat gate - a minute or more. Without a claim, a
        signal HELD from an earlier bar can take the slot during that wait, and a
        held signal that was already cleared by the chat goes straight to _open.

        So the pair that just gave up the slot could lose it to an older signal
        from another pair. That is backwards twice over: the reversal is the
        fresher signal, and it is the one that paid for the vacancy.

        The claim is only a claim. It expires on its own, it never blocks the pair
        that holds it, and every gate still applies when the entry arrives - a
        reversal is not entitled to a trade, only to first refusal on its own slot.
        """
        budget = S.llm_total_timeout_s if self.llm.enabled() else 30.0
        self._slot_reservations[pair] = time.time() + budget + 15.0

    def _release_slot(self, pair: str) -> None:
        self._slot_reservations.pop(pair, None)

    def _reserved_slots(self, exclude: str = "") -> int:
        now = time.time()
        for p in [k for k, t in self._slot_reservations.items() if t < now]:
            self._slot_reservations.pop(p, None)
        return sum(1 for p in self._slot_reservations
                   if p != exclude and p not in self.positions)

    # -------------------------------------------------------------- held signals
    @staticmethod
    def _holdable(blocker: str) -> bool:
        """Is this blocker a full portfolio, rather than a verdict on the signal?

        Only the position cap and the portfolio risk cap qualify. Both say "not
        right now"; everything else ("bot paused", "position already open",
        correlation guard, no FX rate) says "not this trade", and a held signal
        would just be re-rejected for the same reason on every release.
        """
        if not S.pending_signals_enabled or not blocker:
            return False
        return blocker.startswith("max ") or blocker.startswith("portfolio risk cap")

    def _pending_ttl_sec(self) -> float:
        return max(0.0, S.pending_signal_ttl_bars) * S.timeframe_min * 60.0

    def _hold_signal(self, st: PairState, side: int, atr_value: float, mode: str,
                     label: str, signal_bar: int, blocker: str,
                     llm_cleared: bool = False, llm_levels: dict | None = None) -> None:
        if S.pending_signals_max <= 0 or self._pending_ttl_sec() <= 0:
            self.emit_log("info", f"{st.pair} {label} signal skipped: {blocker}")
            return
        existing = self.pending.get(st.pair)
        if st.pair not in self.pending and len(self.pending) >= S.pending_signals_max:
            # Bin the oldest rather than refusing the newest: a fresher signal
            # describes a market closer to the one a freed slot will trade into.
            oldest = min(self.pending, key=lambda k: self.pending[k]["at"])
            self.pending.pop(oldest, None)
            self.emit_log("info", f"{oldest} held signal dropped: hold list full "
                                  f"({S.pending_signals_max}), making room for {st.pair}")
        self.pending[st.pair] = {
            "pair": st.pair, "side": side, "atr": atr_value, "mode": mode,
            "label": label, "signal_bar": signal_bar, "at": time.time(),
            # An answer already paid for is not thrown away: a signal held AFTER the
            # chat cleared it is released straight to the order, no second prompt.
            # One held BEFORE the gate still has to be asked when its slot frees.
            "llm_cleared": llm_cleared or (existing or {}).get("llm_cleared", False),
            # Oct_27V4: in decide mode the chat's side and its quoted levels are
            # part of the answer - they travel with the held signal and are
            # guardrailed by _open when the slot finally frees.
            "llm_levels": llm_levels or (existing or {}).get("llm_levels"),
            "price_at_signal": st.price()}
        self.emit_log("info", f"{st.pair} {label} signal HELD ({blocker}); it will be re-tried "
                              f"when a slot frees, for up to {S.pending_signal_ttl_bars:g} bar(s)")
        self.broadcast("pending", {"items": self.pending_view()})

    def pending_view(self) -> list[dict]:
        ttl = self._pending_ttl_sec()
        now = time.time()
        return [{"pair": q["pair"], "signal": q["label"], "mode": q["mode"],
                 "waited_s": round(now - q["at"], 1),
                 "expires_in_s": round(max(0.0, ttl - (now - q["at"])), 1),
                 "llm_cleared": q["llm_cleared"]}
                for q in sorted(self.pending.values(), key=lambda d: d["at"])]

    def _expire_pending(self) -> None:
        ttl = self._pending_ttl_sec()
        if ttl <= 0:
            return
        now = time.time()
        for pair in [k for k, q in self.pending.items() if now - q["at"] > ttl]:
            q = self.pending.pop(pair)
            self.emit_log("info", f"{pair} {q['label']} held signal expired after "
                                  f"{now - q['at']:.0f}s (limit {ttl:.0f}s) - its snapshot is "
                                  f"older than {S.pending_signal_ttl_bars:g} bar(s)")

    async def _release_pending(self) -> None:
        """A position closed: try the held signals, freshest first.

        Freshest first because a held signal is a photograph of a market that has
        since moved, and the newest photograph is the least wrong. Only as many as
        there are free slots are attempted, and each still has to clear every gate
        again - holding a signal buys it a second look, never a free pass.
        """
        self._expire_pending()
        if not self.pending:
            return
        for q in sorted(self.pending.values(), key=lambda d: d["at"], reverse=True):
            if self._entry_blocker(q["pair"], q["side"]):
                continue                       # still no room, or now ineligible
            st = self.pairs.get(q["pair"])
            if st is None:
                self.pending.pop(q["pair"], None)
                continue
            self.pending.pop(q["pair"], None)
            # Oct_26V2. An answer the chat already gave is reused to skip a second
            # prompt - but the price it cleared at can be up to PENDING_SIGNAL_TTL_BARS
            # old by the time a slot frees. The market does not honour old answers:
            # re-apply the same drift budget the live gate enforces, side-aware, so a
            # cleared LONG is not chased into a price 2% above the one that was judged.
            # The non-cleared path re-checks drift inside _llm_confirm anyway.
            if q["llm_cleared"]:
                price_at_signal = float(q.get("price_at_signal") or 0.0)
                price_now = st.price()
                if (price_at_signal > 0 and price_now
                        and S.llm_max_price_drift_pct > 0):
                    drift = (price_now - price_at_signal) / price_at_signal * 100 * q["side"]
                    if abs(drift) > S.llm_max_price_drift_pct:
                        self.emit_log("info", f"{q['pair']} {q['label']} held signal dropped: "
                                              f"price moved {drift:+.2f}% since the chat cleared it "
                                              f"(limit {S.llm_max_price_drift_pct:g}%)")
                        continue
            self.emit_log("info", f"{q['pair']} {q['label']} held signal released: a slot freed "
                                  f"after {time.time() - q['at']:.0f}s"
                                  + (" (already cleared by the chat)" if q["llm_cleared"] else ""))
            if q["llm_cleared"]:
                # Already confirmed; go straight to the lock. _try_enter would ask
                # a second time and pay another minute for an answer we hold.
                async with self._entry_lock:
                    if self._entry_blocker(q["pair"], q["side"]):
                        continue
                    await self._open(st, q["side"], q["atr"], mode=q["mode"],
                                     signal_bar=q["signal_bar"],
                                     llm_levels=q.get("llm_levels"))
            else:
                await self._try_enter(st, q["side"], q["atr"], q["mode"], q["label"],
                                      signal_bar=q["signal_bar"])
        self.broadcast("pending", {"items": self.pending_view()})

    def _entry_blocker(self, pair: str, side: int = 0) -> str | None:
        """`side` (+1/-1, 0 unknown) only decides the account guard's flip
        exemption: a same-pair opposite-side reversal is the strategy's own
        freshest opinion and is not treated as a chase."""
        if self.paused:
            return "bot paused"
        if time.time() < self.halted_until:
            return "daily drawdown halt active"
        if pair in self.positions:
            return "position already open"
        if S.correlation_guard_enabled:
            group = self._correlation_group(pair)
            if group:
                for open_pair in self.positions:
                    if open_pair != pair and self._correlation_group(open_pair) == group:
                        return f"correlation guard {group}: {open_pair} already has exposure"
        if len(self.positions) + self._reserved_slots(exclude=pair) >= S.max_open_positions:
            return f"max {S.max_open_positions} open positions"
        if self.rate <= 0:
            return "no USDT/INR rate"
        open_risk = sum(self._open_risk(p) for p in self.positions.values())
        if (open_risk + self.equity() * S.risk_per_trade_pct / 100) > self.equity() * S.max_total_risk_pct / 100:
            return f"portfolio risk cap {S.max_total_risk_pct}%"
        # Oct26V3 account guard, LAST so every capacity reason above keeps its
        # precedence (and its hold semantics - these reasons are never holdable:
        # an account-context verdict bins the signal, it does not park it).
        if S.account_guard_enabled:
            guard = ag.entry_blocker(self.store.trades(120), pair, side, time.time(),
                                     get_kv=self.store.get, set_kv=self.store.set)
            if guard:
                return guard
        return None

    @staticmethod
    def _wallet_scale(equity: float) -> float:
        """Nov25: equity at entry / PROTECTION_REF_WALLET (1.0 when scaling is off)."""
        if S.protection_ref_wallet <= 0 or equity <= 0:
            return 1.0
        return round(equity / S.protection_ref_wallet, 4)

    @staticmethod
    def _scale_log(pos: tm.Position, equity: float) -> str:
        if abs(pos.wallet_scale - 1.0) < 0.01:
            return ""
        return (f" | protections x{pos.wallet_scale:.2f} for a {S.symbol}{equity:,.2f} wallet "
                f"(stop -{S.symbol}{tm.usd(pos, S.stop_loss_net):,.2f}, "
                f"lock +{S.symbol}{tm.usd(pos, S.profit_lock_min):,.2f})")

    def _sizing_suggestion(self, llm_levels: dict | None, price: float = 0.0,
                           qty_normal: float = 0.0) -> dict | None:
        """ChatGPT's size/leverage suggestion, clamped to the limits; None if not given.

        Nov25: the model answers in CoinDCX terms - margin (USDT) and leverage. That is
        converted to a multiple of the normal size: position = margin x leverage, and
        size x = position / (normal qty x price). The limits then apply to that multiple,
        which is the same as capping the loss at the stop between LLM_SIZE_MIN_MULT and
        LLM_SIZE_MAX_MULT times 1R. size_mult is still accepted from older replies."""
        if S.llm_sizing == "off" or not llm_levels:
            return None
        raw_m = float(llm_levels.get("size_mult") or 0.0)
        raw_l = float(llm_levels.get("leverage") or 0.0)
        margin = float(llm_levels.get("margin") or 0.0)
        notes = []
        if margin > 0 and price > 0 and qty_normal > 0:
            lev_used = raw_l if raw_l > 0 else S.leverage
            position = margin * lev_used
            raw_m = position / (qty_normal * price)
            notes.append(f"{S.symbol}{margin:,.2f} margin x {lev_used:g}x = {S.symbol}{position:,.2f} "
                         f"position = x{raw_m:.2f} normal")
        if raw_m <= 0 and raw_l <= 0:
            return None
        m = max(S.llm_size_min_mult, min(S.llm_size_max_mult, raw_m)) if raw_m > 0 else 1.0
        lev = int(max(1, min(S.llm_max_leverage, round(raw_l)))) if raw_l > 0 else None
        if raw_m > 0 and m != raw_m:
            notes.append(f"size x{raw_m:g} clamped to x{m:g}")
        if raw_l > 0 and lev != round(raw_l):
            notes.append(f"leverage {raw_l:g} capped at {lev}")
        return {"mult": m, "lev": lev, "raw_mult": raw_m, "raw_lev": raw_l, "margin": margin,
                "notes": notes}

    def _sizing_record(self, kw: dict, slip: float, sz, sugg: dict | None) -> dict:
        """Work out the normal size and ChatGPT's size side by side.

        The position's size_mult is ACTUAL qty / NORMAL qty, so its dollar
        protections scale with what it really holds (a margin-capped 2x that only
        got 1.4x is protected as 1.4x). qty_normal and qty_llm are kept so the
        close can report what each size would have made: because the protections
        scale with size, a bigger trade exits at the same prices, so its P&L is
        the actual P&L times the quantity ratio."""
        base_kw = {k: v for k, v in kw.items() if k not in ("size_mult", "leverage_pref")}
        normal = rm.size_position(**base_kw, slippage_pct=slip)
        qty_normal = normal.qty if normal.ok and normal.qty > 0 else sz.qty
        out = {"size_mult": 1.0, "record": {}, "log": ""}
        if not sugg:
            return out
        if S.llm_sizing == "apply":
            qty_llm, lev_llm = sz.qty, sz.leverage
            out["size_mult"] = round(sz.qty / qty_normal, 4) if qty_normal > 0 else 1.0
        else:
            alt = rm.size_position(**base_kw, slippage_pct=slip, size_mult=sugg["mult"],
                                   leverage_pref=sugg["lev"])
            qty_llm = alt.qty if alt.ok else 0.0
            lev_llm = alt.leverage if alt.ok else 0
            if not alt.ok:
                sugg["notes"].append(f"ChatGPT size not possible: {alt.reason}")
        eff = qty_llm / qty_normal if qty_normal > 0 else 0.0
        if qty_llm and abs(eff - sugg["mult"]) > 0.05:
            sugg["notes"].append(f"margin allowed only x{eff:.2f}")
        out["record"] = {"mode": S.llm_sizing, "asked_mult": sugg["raw_mult"], "asked_lev": sugg["raw_lev"],
                         "asked_margin": sugg.get("margin", 0.0),
                         "mult": sugg["mult"], "lev": lev_llm, "qty_normal": qty_normal,
                         "qty_llm": qty_llm, "eff_mult": round(eff, 3), "notes": sugg["notes"]}
        tag = "applied" if S.llm_sizing == "apply" else "recorded only"
        extra = f" ({'; '.join(sugg['notes'])})" if sugg["notes"] else ""
        out["log"] = f" | ChatGPT size x{sugg['mult']:g} at {lev_llm}x - {tag}{extra}"
        return out

    def _open_risk(self, p: tm.Position) -> float:
        loss = max(0.0, p.side * (p.entry - p.stop)) * p.qty * self.rate
        return loss

    async def _open(self, st: PairState, side: int, atr_value: float, mode: str = "builtin",
                    signal_bar: int = 0, llm_levels: dict | None = None):
        price = st.book.best_ask() if side > 0 else st.book.best_bid()
        price = price or st.price()
        fee_rate = rm.effective_fee(st.instrument)
        stop_dist = None
        target_dist = None
        # Oct_27V4. The chat model's own stop/target, guardrailed. Distances come
        # back measured from the price the model quoted against; they are applied
        # to the live price here and to the fill price below, exactly like the
        # ATR geometry. "local" levels mode ignores them completely.
        levels_note = ""
        plan = None                       # Astra_CNov10: llm_gate.ResolvedPlan when used
        trigger_source = mode
        if llm_levels and S.llm_levels_mode != "local":
            status, plan, levels_note = llm_gate.resolve_plan(
                side, float(llm_levels.get("ref") or 0.0), price, llm_levels, fee_rate)
            if status == "ok":
                stop_dist, target_dist = plan.stop_dist, plan.target_dist
                if S.llm_trade_plan:
                    # The trade is managed by the model's plan from here on, not by
                    # the rules of the chart script that triggered the prompt.
                    mode = tm.LLM_PLAN_MODE
                else:
                    plan = None
            elif S.llm_fallback_levels:
                self.emit_log("info", f"{st.pair} LLM levels unusable ({levels_note}) - "
                                      f"using the local ATR levels instead")
            else:
                self.emit_log("info", f"{st.pair} signal skipped: LLM levels unusable "
                                      f"({levels_note}) and LLM_FALLBACK_LEVELS=false")
                return
        if stop_dist is None and tm.single_target(mode):
            _, target, stop_dist = pine.levels(price, side, atr_value, fee_rate)
            target_dist = abs(target - price)
            fee_ok, fee_share = rm.fee_share_ok(price, stop_dist, fee_rate)
            if not fee_ok:
                self.emit_log("info", f"{st.pair} signal skipped: NULL_ENTRY protection / round-trip cost is "
                                      f"{fee_share:.1f}% of risk, above the "
                                      f"{S.max_fee_share_of_risk_pct:g}% limit")
                return
            ok, reward_pct = pine.reward_ok(price, target, fee_rate)
            if not ok:
                self.emit_log("info", f"{st.pair} signal skipped: target only {reward_pct:.2f}% away, "
                                      f"less than {S.min_reward_fee_mult:g}x round-trip fees")
                return
        kw = dict(equity_inr=self.equity(), free_margin_inr=self.free_margin(), entry=price,
                  atr_value=atr_value, side=side, inst=st.instrument, rate=self.rate, stop_dist=stop_dist,
                  risk_scale=ag.risk_multiplier(self.store, self.equity()))
        if kw["risk_scale"] < 1.0:
            self.emit_log("info", f"{st.pair} profit ratchet: equity {ag.ratchet_gain_pct(self.store, self.equity()):+.0f}% "
                                  f"over baseline - risk per trade scaled x{kw['risk_scale']:g}")
        # Nov25 ChatGPT sizing. "apply" trades the model's size (clamped); "record"
        # trades normal size and only works out what the model's size would have been.
        sz = rm.size_position(**kw)
        if not sz.ok:
            self.emit_log("info", f"{st.pair} signal skipped: {sz.reason}")
            return
        sugg = self._sizing_suggestion(llm_levels, price=price, qty_normal=sz.qty)
        if sugg and S.llm_sizing == "apply":
            kw.update(size_mult=sugg["mult"], leverage_pref=sugg["lev"])
            sz = rm.size_position(**kw)
            if not sz.ok:
                self.emit_log("info", f"{st.pair} signal skipped at ChatGPT's size: {sz.reason}")
                return
        slip = st.book.slippage_pct("buy" if side > 0 else "sell", sz.qty)
        if slip is None and st.book.age() > S.stale_book_sec:
            slip = S.max_slippage_pct  # book unknown; assume worst allowed
        if slip is not None and slip > S.max_slippage_pct:
            self.emit_log("info", f"{st.pair} signal skipped: est. slippage {slip:.3f}% > {S.max_slippage_pct}%")
            return
        sz = rm.size_position(**kw, slippage_pct=slip or 0.0)
        if not sz.ok:
            return
        sizing = self._sizing_record(kw, slip or 0.0, sz, sugg)
        fill = await self.broker.market(st, "buy" if side > 0 else "sell", sz.qty)
        plan_kw: dict = {}
        if plan is not None:
            # Astra_CNov10. The LLM plan, applied to the actual fill. Every level is
            # a distance from the price the model quoted against, exactly like the
            # stop/target, so a fill a little away from the snapshot moves the whole
            # plan with it rather than distorting it.
            stop = rm.round_price(fill.price - side * plan.stop_dist, st.instrument)
            target = rm.round_price(fill.price + side * plan.target_dist, st.instrument)
            be_trigger = rm.round_price(fill.price + side * plan.be_dist, st.instrument) \
                if plan.be_dist > 0 else 0.0
            plan_kw = dict(
                partial_tp=rm.round_price(fill.price + side * plan.partial_dist, st.instrument)
                if plan.partial_dist > 0 else 0.0,
                partial_frac=plan.partial_frac if plan.partial_dist > 0 else 0.0,
                trail_atr_mult=plan.trail_atr, max_hold_bars=plan.max_hold_bars,
                trigger_source=trigger_source, plan_note=plan.note)
        elif stop_dist is not None and target_dist is not None:
            # ChatGPT's (guardrailed) geometry, or the single-target ATR levels
            # resolved above - both are stop_dist/target_dist pairs from here on.
            stop = rm.round_price(fill.price - side * stop_dist, st.instrument)
            target = rm.round_price(fill.price + side * target_dist, st.instrument)
            be_trigger = fill.price + side * S.pine_be_at_r * abs(fill.price - stop) \
                if tm.single_target(mode) else 0.0
        elif tm.single_target(mode):
            stop, target, dist = pine.levels(fill.price, side, atr_value, fee_rate)
            stop, target = rm.round_price(stop, st.instrument), rm.round_price(target, st.instrument)
            be_trigger = fill.price + side * S.pine_be_at_r * dist
        else:
            builtin_dist = rm.apply_fee_floor(fill.price, S.sl_atr_mult * atr_value, fee_rate)
            stop = rm.round_price(fill.price - side * builtin_dist, st.instrument)
            target = rm.round_price(tm.tp1_price(fill.price, stop, side), st.instrument)
            be_trigger = 0.0
        fee_inr = fill.fee_usdt * self.rate
        pos = tm.Position(
            pair=st.pair, side=side, entry=fill.price, qty=fill.qty, stop=stop, tp1=target, atr=atr_value,
            leverage=sz.leverage, margin_inr=fill.qty * fill.price / sz.leverage * self.rate,
            liq_price=rm.liquidation_price(fill.price, side, sz.leverage), risk_inr=sz.risk_inr,
            rate_at_entry=self.rate, fee_rate=fee_rate, mode=mode, be_trigger=be_trigger, signal_bar=signal_bar,
            **plan_kw)
        pos.size_mult = sizing["size_mult"]
        pos.wallet_scale = self._wallet_scale(kw["equity_inr"])
        pos.llm_size = sizing["record"]
        pos.confidence = float((llm_levels or {}).get("confidence") or 0.0)
        pos.fees_inr += fee_inr
        pos.realized_inr -= fee_inr
        self.wallet_inr -= fee_inr
        self.store.ledger("fee", st.pair, -fee_inr, "entry")
        self.positions[st.pair] = pos
        self._persist(pos)
        self._save_wallet()
        share = rm.fee_share_pct(fill.price, abs(fill.price - pos.stop), fee_rate)
        src_txt = f" | levels: {levels_note}" if levels_note else ""
        if tm.llm_plan(pos.mode):
            self.emit_log("trade", f"OPEN {pos.side_str} {st.pair} qty {fill.qty:g} @ {fill.price:.6g} "
                                   f"(slip {fill.slippage_pct:.3f}%, {fill.book_source} book) | LLM PLAN "
                                   f"{tm.plan_summary(pos)} | {sz.leverage}x | "
                                   f"risk {S.symbol}{sz.risk_inr:,.2f} | fees {share:.1f}% of risk"
                                   f" | protections: {S.llm_plan_protections}{src_txt}"
                                   f"{sizing['log']}{self._scale_log(pos, kw['equity_inr'])}")
            self.broadcast("positions", {"items": self.positions_view()})
            return
        self.emit_log("trade", f"OPEN {pos.side_str} {st.pair} qty {fill.qty:g} @ {fill.price:.6g} "
                               f"(slip {fill.slippage_pct:.3f}%, {fill.book_source} book) | SL {pos.stop:.6g} "
                               f"({abs(fill.price - pos.stop) / fill.price * 100:.2f}%) "
                               f"{'Target' if tm.single_target(mode) else 'TP1'} {pos.tp1:.6g} | {sz.leverage}x | "
                               f"risk {S.symbol}{sz.risk_inr:,.2f} | fees {share:.1f}% of risk{src_txt}")
        self.broadcast("positions", {"items": self.positions_view()})

    # ================================================================ exits
    def _report_profit_lock(self, pos: tm.Position):
        if pos.pair not in self.positions:
            return
        if pos.net_be_active and not pos.lock_active:
            # Nov25 breakeven step armed (the profit lock has not armed yet).
            self._persist(pos)
            self.emit_log("info", f"{pos.pair} breakeven step armed: stop {pos.stop:.6g} keeps about "
                                  f"{S.symbol}{tm.usd(pos, S.breakeven_lock_net):,.2f} net")
            self.broadcast("positions", {"items": self.positions_view()})
            return
        first = pos.locked_reported == 0
        pos.locked_reported = pos.locked_profit
        self._persist(pos)
        self.emit_log("info", f"{pos.pair} profit lock {'armed' if first else 'raised'}: "
                              f"stop {pos.stop:.6g} keeps about {S.symbol}{pos.locked_profit:,.2f} net")
        self.broadcast("positions", {"items": self.positions_view()})

    async def _handle_exit(self, pos: tm.Position, reason: str):
        if pos.closing or pos.pair not in self.positions:
            return
        if reason == "lock_moved":
            self._report_profit_lock(pos)
            return
        if reason == "breakeven":
            new = pine.be_stop(pos.entry, pos.side)
            pos.stop = max(pos.stop, new) if pos.side > 0 else min(pos.stop, new)
            pos.be_done = True
            if tm.llm_plan(pos.mode) and tm.trail_armed(pos):
                pos.trail_active = True
            self._persist(pos)
            if tm.llm_plan(pos.mode):
                self.emit_log("info", f"{pos.pair} reached the LLM plan's breakeven level "
                                      f"{pos.be_trigger:.6g}: stop moved to breakeven {pos.stop:.6g}")
            else:
                self.emit_log("info", f"{pos.pair} reached +{S.pine_be_at_r:g}R: stop moved to breakeven {pos.stop:.6g}")
            self.broadcast("positions", {"items": self.positions_view()})
            return
        if reason == "tp1" and tm.llm_plan(pos.mode):
            await self._llm_partial(pos)
            return
        if reason == "tp1":
            q = rm.round_step(pos.qty * S.tp1_fraction, float(self.pairs[pos.pair].instrument.get("quantity_increment") or 0))
            if 0 < q < pos.qty:
                await self._close(pos, q, "tp1")
                if pos.pair in self.positions:
                    tm.on_tp1_filled(pos)
                    self._persist(pos)
                    self.emit_log("info", f"{pos.pair} stop moved to breakeven {pos.stop:.6g}")
                return
            reason = "tp1_full"  # position too small to split
        await self._close(pos, pos.qty, reason)

    async def _llm_partial(self, pos: tm.Position, forced_price: float | None = None) -> None:
        """Astra_CNov10. The LLM plan's partial take-profit: close partial_frac of
        the ORIGINAL size. A position too small to split skips the partial and
        keeps running to the plan's final target - closing everything at the
        partial would be a different trade from the one the model planned."""
        st = self.pairs.get(pos.pair)
        inc = float((st.instrument if st else {}).get("quantity_increment") or 0)
        q = rm.round_step(min(pos.qty, pos.initial_qty * pos.partial_frac), inc)
        if 0 < q < pos.qty:
            kw = {"forced_price": forced_price} if forced_price else {}
            await self._close(pos, q, "partial_tp", **kw)
            if pos.pair in self.positions:
                tm.on_partial_filled(pos)
                self._persist(pos)
                self.emit_log("info", f"{pos.pair} LLM plan partial take-profit: closed "
                                      f"{pos.partial_frac * 100:.0f}% @ {pos.partial_tp:.6g}, "
                                      f"{pos.qty:g} left for target {pos.tp1:.6g}"
                                      f"{' - ATR trail armed' if pos.trail_active else ''}")
            return
        tm.on_partial_filled(pos)
        self._persist(pos)
        self.emit_log("info", f"{pos.pair} LLM plan partial skipped: position too small to split "
                              f"- running the full size to target {pos.tp1:.6g}")

    async def _close(self, pos: tm.Position, qty: float, reason: str, *, forced_price: float | None = None,
                     forced_source: str = "restart_reconcile"):
        st = self.pairs.get(pos.pair)
        pos.closing = True
        try:
            if reason == "liquidation":
                price, fee_usdt, slip, src = pos.liq_price, pos.liq_price * qty * pos.fee_rate, 0.0, "liquidation"
            elif forced_price is not None and forced_price > 0:
                price = float(forced_price)
                fee_usdt = price * qty * pos.fee_rate
                slip, src = 0.0, forced_source
            else:
                # The price the exit rule actually fired at, captured BEFORE the
                # simulated latency and the book walk. The gap between this and the
                # fill is the number that turned a -$3.00 dollar stop into a -$4.95
                # settled loss, and until Oct19V1 it was nowhere in the record.
                trigger = st.price() if st else 0.0
                fill = await self.broker.market(st, "sell" if pos.side > 0 else "buy", qty)
                price, fee_usdt, slip, src = fill.price, fill.fee_usdt, fill.slippage_pct, fill.book_source
                if trigger > 0:
                    pos.exit_trigger_price = trigger
                    # Signed so that POSITIVE always means "worse than the trigger",
                    # for a long and a short alike.
                    adverse = (trigger - price) if pos.side > 0 else (price - trigger)
                    pos.exit_slip_pct = adverse / trigger * 100
                    pos.exit_slip_cost_inr += max(0.0, adverse) * qty * self.rate
            pnl_inr = pos.side * (price - pos.entry) * qty * self.rate
            fee_inr = fee_usdt * self.rate
            frac = qty / pos.qty
            pos.margin_inr *= (1 - frac)
            pos.qty = round(pos.qty - qty, 12)
            pos.realized_inr += pnl_inr - fee_inr
            pos.fees_inr += fee_inr
            pos.exit_value_usdt += price * qty
            self.wallet_inr += pnl_inr - fee_inr
            self.store.ledger("pnl", pos.pair, pnl_inr, reason)
            self.store.ledger("fee", pos.pair, -fee_inr, reason)
            self._save_wallet()
            self.emit_log("trade", f"{reason.upper()} {pos.pair} {qty:g} @ {price:.6g} (slip {slip:.3f}%, {src}) "
                                   f"leg P&L {S.symbol}{pnl_inr - fee_inr:+,.2f}")
            if pos.qty <= 1e-12:
                exited = pos.initial_qty
                self.store.add_trade({
                    "position_id": pos.id, "pair": pos.pair, "side": pos.side_str, "entry": pos.entry,
                    "exit": pos.exit_value_usdt / exited if exited else price, "qty": exited,
                    "pnl_inr": pos.realized_inr, "fees_inr": pos.fees_inr, "funding_inr": pos.funding_inr,
                    "r_multiple": pos.r_multiple(), "reason": reason, "opened_at": pos.opened_at,
                    "closed_at": time.time(), "max_pnl": max(pos.max_pnl, pos.realized_inr),
                    "min_pnl": min(pos.min_pnl, pos.realized_inr),
                    "exit_slip_pct": pos.exit_slip_pct,
                    "trigger_price": pos.exit_trigger_price or None,
                    "slip_cost_inr": pos.exit_slip_cost_inr,
                    **self._sizing_outcome(pos)})
                self.emit_log("trade", f"CLOSED {pos.pair} {pos.side_str}: trade net {S.symbol}{pos.realized_inr:+,.2f} "
                                       f"(best {S.symbol}{max(pos.max_pnl, pos.realized_inr):+,.2f}, "
                                       f"worst {S.symbol}{min(pos.min_pnl, pos.realized_inr):+,.2f})")
                if pos.exit_slip_pct > S.max_slippage_pct and pos.exit_trigger_price:
                    self.emit_log("warn",
                                  f"{pos.pair} exit filled {pos.exit_slip_pct:.3f}% worse than the "
                                  f"{pos.exit_trigger_price:.6g} trigger "
                                  f"(cost {S.symbol}{pos.exit_slip_cost_inr:,.2f}) - entries are "
                                  f"screened at {S.max_slippage_pct:g}% but exits take what the "
                                  f"book offers; this pair may be too thin for this size")
                self.positions.pop(pos.pair, None)
                self.store.delete_position(pos.id)
                self.broadcast("trades", {"items": self.store.trades(100)})
                # A slot just freed. Anything held for want of one gets its chance
                # now, instead of waiting for some pair to happen to signal again.
                asyncio.create_task(self._release_pending())
            else:
                self._persist(pos)
        finally:
            pos.closing = False
            self.broadcast("positions", {"items": self.positions_view()})

    async def _reconcile_restored_positions(self, offline_since: float):
        """Replay the market gap after the last engine heartbeat before live ticks resume.

        A restored position is never allowed to wait for the next live market price if
        its persisted stop/target was already crossed while the process was offline.
        1-minute candles are used to reduce OHLC path ambiguity. If both sides of a
        candle could have triggered, risk protection is evaluated first.
        """
        now = time.time()
        gap = max(0.0, now - offline_since)
        if gap < 2:
            return
        self.emit_log("info", f"Restart reconciliation: checking {len(self.positions)} restored position(s) across {gap/60:.1f} offline min")
        for pair in list(self.positions):
            pos = self.positions.get(pair)
            if not pos:
                continue
            try:
                start = max(float(offline_since), float(pos.opened_at))
                bars = await self.client.candles_range(pair, int(start) - 60, int(now) + 60, "1")
                bars = [b for b in bars if int(b.get("time", 0)) >= int(start * 1000)]
            except Exception as e:
                self.emit_log("warn", f"{pair} restart reconciliation unavailable ({e}); live management will resume")
                continue
            for b in bars:
                if pair not in self.positions:
                    break
                pos = self.positions[pair]
                high, low = float(b["high"]), float(b["low"])
                # Track worst/best excursion for the stored trade history.
                for px in (low, high):
                    net = tm.net_profit_at(pos, px)
                    pos.max_pnl = max(pos.max_pnl, net)
                    pos.min_pnl = min(pos.min_pnl, net)

                # Conservative order: liquidation/stop before favorable targets if the
                # same 1-minute candle spans both levels.
                liq_hit = (pos.side > 0 and low <= pos.liq_price) or (pos.side < 0 and high >= pos.liq_price)
                if liq_hit:
                    await self._close(pos, pos.qty, "liquidation", forced_price=pos.liq_price)
                    self.emit_log("warn", f"{pair} restored position reconciled: liquidation crossed while bot was offline")
                    break
                # Re-apply the hard loss cap from the persisted max_pnl before testing the
                # stop, so a bot that was offline still honours the capped loss.
                tm.apply_loss_cap(pos)
                stop_hit = (pos.side > 0 and low <= pos.stop) or (pos.side < 0 and high >= pos.stop)
                if stop_hit:
                    reason = ("profit_lock_stop" if pos.lock_active else
                              "trailing_stop" if pos.trail_active else
                              "breakeven_stop" if pos.be_done or pos.tp1_done else
                              "loss_cap" if pos.loss_cap_active else "stop_loss")
                    await self._close(pos, pos.qty, reason, forced_price=pos.stop)
                    self.emit_log("warn", f"{pair} restored position reconciled at persisted stop {pos.stop:.6g} ({reason})")
                    break

                target_hit = (pos.side > 0 and high >= pos.tp1) or (pos.side < 0 and low <= pos.tp1)
                # Astra_CNov10. An LLM plan's partial sits before its target, so it is
                # replayed first; the target is then tested again on the next candle.
                if (tm.llm_plan(pos.mode) and not pos.partial_done and pos.partial_frac > 0
                        and pos.partial_tp > 0
                        and ((pos.side > 0 and high >= pos.partial_tp) or
                             (pos.side < 0 and low <= pos.partial_tp))):
                    await self._llm_partial(pos, forced_price=pos.partial_tp)
                    self.emit_log("info", f"{pair} restored position reconciled: LLM partial "
                                          f"at {pos.partial_tp:.6g}")
                    continue
                if target_hit:
                    if pos.mode == "builtin" and not pos.tp1_done:
                        q = rm.round_step(pos.qty * S.tp1_fraction, float(self.pairs[pair].instrument.get("quantity_increment") or 0))
                        if 0 < q < pos.qty:
                            await self._close(pos, q, "tp1", forced_price=pos.tp1)
                            if pair in self.positions:
                                tm.on_tp1_filled(pos)
                                self._persist(pos)
                            continue
                    await self._close(pos, pos.qty, "target" if (tm.single_target(pos.mode) or tm.llm_plan(pos.mode))
                                      else "tp1_full", forced_price=pos.tp1)
                    self.emit_log("info", f"{pair} restored position reconciled at target {pos.tp1:.6g}")
                    break

                # No hard exit in this candle. Carry forward protection that would
                # have armed from favorable movement; any retrace is evaluated from
                # the following 1-minute candle to avoid inventing intrabar ordering.
                favorable = high if pos.side > 0 else low
                if pos.side > 0:
                    pos.peak = max(pos.peak, favorable)
                else:
                    pos.peak = min(pos.peak, favorable)
                if tm.update_profit_lock(pos):
                    pos.locked_reported = pos.locked_profit
                    self._persist(pos)
                if (tm.single_target(pos.mode) or tm.llm_plan(pos.mode)) and not pos.be_done and pos.be_trigger and ((pos.side > 0 and high >= pos.be_trigger) or
                                                                                  (pos.side < 0 and low <= pos.be_trigger)):
                    new = pine.be_stop(pos.entry, pos.side)
                    pos.stop = max(pos.stop, new) if pos.side > 0 else min(pos.stop, new)
                    pos.be_done = True
                    if tm.llm_plan(pos.mode) and tm.trail_armed(pos):
                        pos.trail_active = True
                    self._persist(pos)
            if pair in self.positions:
                self._persist(self.positions[pair])
        self.broadcast("positions", {"items": self.positions_view()})

    async def close_pair(self, pair: str, reason: str = "manual"):
        pos = self.positions.get(pair)
        if pos:
            await self._close(pos, pos.qty, reason)

    async def flatten(self, reason: str = "manual_flatten"):
        await asyncio.gather(*(self._close(p, p.qty, reason) for p in list(self.positions.values())))

    # ================================================================ clock
    async def _clock(self):
        last_equity, last_rate = 0.0, time.time()
        while True:
            await asyncio.sleep(1)
            now = time.time()
            now_ms = int(now * 1000)
            if now - self._last_heartbeat_write >= 5:
                self.store.set("engine_heartbeat", now)
                self._last_heartbeat_write = now
            for st in list(self.pairs.values()):
                closed = st.candles.roll(now_ms)
                if closed:
                    asyncio.create_task(self._finalize_bar(st, closed["time"]))
            # REST fallback when the stream is down/quiet
            if (not self.stream.connected or now - self.stream.last_msg > 5) and now - self.last_rest_prices > 2:
                self.last_rest_prices = now
                try:
                    prices = await self.client.current_prices()
                    # _apply_prices now routes every ticker price through _on_price
                    # itself, so the separate replay loop that used to live here would
                    # double-tick each pair.
                    await self._apply_prices(prices, from_stream=False)
                except Exception:
                    pass
            self._sweep_positions(now)
            self._check_givebacks()
            self._expire_pending()
            self._apply_funding(now)
            self._check_breaker(now)
            if now - last_rate > 300:
                last_rate = now
                await self.refresh_rate()
            if now - last_equity >= 60:
                last_equity = now
                self.store.snapshot_equity(self.equity())
            self.broadcast("account", self.account_view())

    def _sweep_positions(self, now: float) -> None:
        """Re-check every open position on a timer, not only on its own trade prints.

        Oct19V1, and the reason the rest of the protection numbers can now be
        believed. ``tm.check_tick`` used to run ONLY from ``_on_price``, i.e. only
        when a trade printed for that pair. On a thin instrument the first print
        after the stop level has already blown past it, so the resting stop is
        honoured at whatever price happened to arrive rather than at the level it
        was set to. Two live CL trades settled at -$4.95 and -$4.63 against a
        -$3.00 dollar stop: the trigger price was right, the first tick the engine
        saw was 0.12% and 0.21% beyond it.

        A sweep cannot conjure liquidity that is not there, and it cannot fill at a
        price nobody is quoting - but it stops the bot WAITING for a trade print
        before it looks. When the trade feed has gone quiet it falls back to the
        book mid, which keeps moving even when nothing is being traded through it.

        Pairs that have ticked within the sweep interval are skipped: _on_price has
        already checked them with a better price than anything this could offer.
        """
        if S.exit_sweep_sec <= 0 or not self.positions:
            return
        if now - self._last_sweep < S.exit_sweep_sec:
            return
        self._last_sweep = now
        for pos in list(self.positions.values()):
            if pos.closing:
                continue
            st = self.pairs.get(pos.pair)
            if st is None:
                continue
            # Already checked by a live tick more recently than this sweep interval.
            if st.ltp_local and now - st.ltp_local < S.exit_sweep_sec:
                continue
            price = st.price()
            quiet = now - st.trade_local if st.trade_local else 1e9
            if quiet > S.exit_sweep_stale_sec:
                # The trade feed is quiet. The book is the better witness: it moves
                # on quotes, not on fills, so it sees the level coming.
                bid, ask = st.book.best_bid(), st.book.best_ask()
                if bid and ask and st.book.age() <= S.stale_book_sec:
                    # Use the side the position would EXIT into, not the mid: that is
                    # the price this trade can actually get out at.
                    price = bid if pos.side > 0 else ask
            if not price or price <= 0:
                continue
            action = tm.check_tick(pos, price, st.mark)
            if action == "lock_moved":
                self._report_profit_lock(pos)
            elif action:
                self.emit_log("warn", f"{pos.pair} {action} found by the position sweep, not by a "
                                      f"trade print - the pair's feed has been quiet for "
                                      f"{min(quiet, 9999):.0f}s")
                asyncio.create_task(self._handle_exit(pos, action))

    def _apply_funding(self, now: float):
        dt = datetime.fromtimestamp(now, tz=timezone.utc)
        if dt.hour not in S.funding_hours_utc or dt.minute != 0:
            return
        slot = int(now // 3600)
        for pos in self.positions.values():
            if pos.last_funding_slot == slot:
                continue
            st = self.pairs.get(pos.pair)
            if not st or st.funding_rate == 0:
                pos.last_funding_slot = slot
                continue
            mark = st.mark or st.ltp
            pay_inr = pos.side * pos.qty * mark * st.funding_rate * self.rate  # >0 means we pay
            pos.last_funding_slot = slot
            pos.funding_inr -= pay_inr
            pos.realized_inr -= pay_inr
            self.wallet_inr -= pay_inr
            self.store.ledger("funding", pos.pair, -pay_inr, f"rate {st.funding_rate:.6f}")
            self._persist(pos)
            self._save_wallet()
            self.emit_log("info", f"Funding {pos.pair}: {S.symbol}{-pay_inr:+,.2f} (rate {st.funding_rate*100:.4f}%)")

    def _check_breaker(self, now: float):
        dd = self.daily_dd()
        if now < self.halted_until or not rm.breaker_tripped(dd):
            return
        self.halted_until = now + 86400
        self.halt_reason = f"24h P&L {dd:.2f}% hit the -{S.max_daily_drawdown_pct}% limit"
        self.store.set("halted_until", self.halted_until)
        self.emit_log("halt", f"CIRCUIT BREAKER: {self.halt_reason}. New entries halted for 24h.")
        if S.halt_flatten and self.positions:
            asyncio.create_task(self.flatten("circuit_breaker"))

    async def refresh_rate(self):
        if S.account_currency == "USDT":
            self.rate, self.rate_source = 1.0, "USDT account"
            return
        try:
            self.rate, self.rate_source = await self.client.usdt_inr_rate()
        except Exception as e:
            if not self.rate:
                self.emit_log("warn", f"USDT/INR rate unavailable: {e}")

    # ================================================================ views
    def unrealized_inr(self) -> float:
        """GROSS open P&L: price move only, no fees.

        This is the exchange's own convention and the right input for equity, free
        margin and liquidation, because margin is held against the gross position and
        the exit fee has not been charged yet. It is NOT what the position cards show
        and NOT what any protection setting is measured against - see
        unrealized_net_inr().
        """
        total = 0.0
        for p in self.positions.values():
            st = self.pairs.get(p.pair)
            if st and st.price():
                total += p.unrealized_usdt(st.price()) * self.rate
        return total

    def unrealized_net_inr(self) -> float:
        """NET open P&L: what closing everything right now would actually bank.

        Gross, minus the entry fee already paid and the exit fee still to come. This
        is the same figure the position cards show and the same units the stop loss,
        profit lock, loss cap and early guard all work in, so it is what the header
        displays. Keeping the header on gross made it disagree with every other
        number on the screen by one round-trip fee per open trade.
        """
        total = 0.0
        for p in self.positions.values():
            st = self.pairs.get(p.pair)
            if st and st.price():
                total += tm.net_profit_at(p, st.price())
        return total

    def equity(self) -> float:
        return self.wallet_inr + self.unrealized_inr()

    def free_margin(self) -> float:
        return self.wallet_inr - sum(p.margin_inr for p in self.positions.values()) + min(0.0, self.unrealized_inr())

    def daily_dd(self) -> float:
        realized = self.store.realized_since(time.time() - 86400)
        return rm.daily_drawdown_pct(realized, self.unrealized_inr(), self.wallet_inr)

    def account_view(self) -> dict:
        start = float(self.store.get("starting_capital", S.paper_starting_capital_inr))
        return {
            "wallet": self.wallet_inr, "equity": self.equity(),
            "unrealized": self.unrealized_inr(),            # gross - equity/margin maths
            "unrealized_net": self.unrealized_net_inr(),    # net - what the header shows
            "free_margin": self.free_margin(), "start": start,
            "realized_24h": self.store.realized_since(time.time() - 86400),
            "dd_24h": self.daily_dd(), "dd_limit": S.max_daily_drawdown_pct,
            "halted_until": self.halted_until if time.time() < self.halted_until else 0,
            "halt_reason": self.halt_reason, "paused": self.paused, "rate": self.rate,
            "rate_source": self.rate_source, "ws": self.stream.connected,
            "account_guard": ag.status_view(self.store.trades(120), time.time(),
                                            self.store.get, self.store.set),
            "ws_age": round(time.time() - self.stream.last_msg, 1) if self.stream.last_msg else None,
            "server_time": int(time.time() * 1000),
        }

    def positions_view(self) -> list[dict]:
        out = []
        for p in self.positions.values():
            st = self.pairs.get(p.pair)
            px = st.price() if st else p.entry
            u = p.unrealized_usdt(px) * self.rate
            net_now = tm.net_profit_at(p, px)
            initial_stop_pct = abs(p.entry - p.initial_stop) / p.entry * 100 if p.entry else 0.0
            current_stop_pct = abs(px - p.stop) / px * 100 if px else 0.0
            out.append({**{k: v for k, v in p.to_dict().items() if k != "notes"}, "side_str": p.side_str,
                        "price": px, "unrealized_inr": u, "net_now": net_now,
                        "initial_stop_pct": initial_stop_pct, "current_stop_pct": current_stop_pct,
                        "protection_state": ("LOCKED" if p.lock_active else
                                             "PROVED" if p.max_pnl >= S.early_proof_net else "PROVING"),
                        "r_open": (p.realized_inr + u) / p.risk_inr if p.risk_inr else 0,
                        # Nov25 CoinDCX-style card: margin x leverage = position, and the
                        # whole-trade net if the current stop fills (negative = loss).
                        "notional": p.qty * p.entry * (p.rate_at_entry or 1.0),
                        "net_at_stop": tm.net_profit_at(p, p.stop)})
        return out

    def pairs_view(self) -> list[dict]:
        return [{"pair": s.pair, "ltp": s.ltp, "mark": s.mark, "fr": s.funding_rate, "pc": s.change_24h,
                 "bid": s.book.best_bid(), "ask": s.book.best_ask(), "lat": round(s.last_latency_ms),
                 "signal": s.signal_check, "inst": {k: s.instrument.get(k) for k in
                                                     ("taker_fee", "maker_fee", "max_leverage_long", "price_increment")}}
                for s in self.pairs.values()]

    @staticmethod
    def _sizing_outcome(pos: tm.Position) -> dict:
        """Nov25 close record: what normal size and ChatGPT's size each made."""
        rec = pos.llm_size or {}
        held = pos.initial_qty or 0.0
        out = {"confidence": round(pos.confidence, 3) if pos.confidence else None,
               "size_mult": round(pos.size_mult, 4), "llm_size_mult": rec.get("mult"),
               "llm_leverage": rec.get("lev"), "pnl_normal_inr": pos.realized_inr, "pnl_llm_inr": None}
        if held > 0 and rec:
            if rec.get("qty_normal"):
                out["pnl_normal_inr"] = pos.realized_inr * rec["qty_normal"] / held
            out["pnl_llm_inr"] = pos.realized_inr * (rec.get("qty_llm") or 0.0) / held
        return out

    @staticmethod
    def confidence_record(trades: list[dict]) -> dict:
        """Nov25 scorecard: does higher confidence actually win more, and would
        ChatGPT's sizes have made more than normal size?"""
        buckets = [("under 0.55", 0.0, 0.55), ("0.55-0.70", 0.55, 0.70),
                   ("0.70-0.85", 0.70, 0.85), ("0.85+", 0.85, 1.01)]
        rows = []
        for name, lo, hi in buckets:
            ts = [t for t in trades if t.get("confidence") is not None and lo <= t["confidence"] < hi]
            if not ts:
                rows.append({"bucket": name, "n": 0})
                continue
            wins = sum(1 for t in ts if (t["pnl_inr"] or 0) > 0)
            rows.append({"bucket": name, "n": len(ts), "win_rate": wins / len(ts) * 100,
                         "actual": sum(t["pnl_inr"] or 0 for t in ts),
                         "normal": sum((t.get("pnl_normal_inr") if t.get("pnl_normal_inr") is not None
                                        else t["pnl_inr"]) or 0 for t in ts),
                         "llm": sum((t.get("pnl_llm_inr") if t.get("pnl_llm_inr") is not None
                                     else (t.get("pnl_normal_inr") if t.get("pnl_normal_inr") is not None
                                           else t["pnl_inr"])) or 0 for t in ts)})
        tracked = [r for r in rows if r["n"]]
        return {"mode": S.llm_sizing, "rows": rows,
                "n": sum(r["n"] for r in tracked),
                "normal": sum(r["normal"] for r in tracked), "llm": sum(r["llm"] for r in tracked)}

    def stats(self) -> dict:
        trades = self.store.trades(10_000)
        n = len(trades)
        if not n:
            return {"n": 0}
        wins = [t for t in trades if t["pnl_inr"] > 0]
        gross_win = sum(t["pnl_inr"] for t in wins)
        gross_loss = -sum(t["pnl_inr"] for t in trades if t["pnl_inr"] <= 0)
        curve = [e for _, e in self.store.equity_curve(0)]
        peak, mdd = 0.0, 0.0
        for e in curve:
            peak = max(peak, e)
            if peak:
                mdd = min(mdd, (e - peak) / peak * 100)
        return {"n": n, "win_rate": len(wins) / n * 100, "net": sum(t["pnl_inr"] for t in trades),
                "profit_factor": gross_win / gross_loss if gross_loss else None,
                "avg_r": sum(t["r_multiple"] or 0 for t in trades) / n,
                "fees": sum(t["fees_inr"] or 0 for t in trades), "max_dd": mdd,
                "went_green": sum(1 for t in trades if t["pnl_inr"] <= 0 and (t.get("max_pnl") or 0) > 0),
                "avg_max_pnl": (sum(t.get("max_pnl") or 0 for t in trades) / n),
                "confidence": self.confidence_record(trades)}

    def snapshot(self) -> dict:
        return {"account": self.account_view(), "pairs": self.pairs_view(), "positions": self.positions_view(),
                "trades": self.store.trades(100), "logs": list(self.logs), "stats": self.stats(),
                "settings": self.live_settings(), "llm": self.llm.view(),
                "pending": {"items": self.pending_view()}, "scan": self.scan_view(),
                "config": {"version": VERSION, "currency": S.account_currency, "symbol": S.symbol, "signal_source": S.signal_source,
                           "timeframe": S.timeframe_min, "htf": S.htf_min, "risk": S.risk_per_trade_pct,
                           "dd_limit": S.max_daily_drawdown_pct, "leverage": S.leverage,
                           "max_positions": S.max_open_positions, "latency_ms": S.sim_latency_ms,
                           "confirmation": {"on": S.confirm_enabled, "min_score": S.confirm_min_score,
                                            "depth_levels": S.confirm_depth_levels},
                           "entry_quality": {"on": S.entry_quality_enabled,
                                             "min_score": S.entry_quality_min_score,
                                             "midrange_min_score": S.entry_quality_midrange_min_score,
                                             "min_body_atr": S.entry_quality_min_body_atr},
                           "lock": {"on": S.profit_lock_enabled, "min": S.profit_lock_min,
                                    "gap": S.profit_lock_gap, "arm": S.profit_lock_arm_buffer}}}

    def candles_view(self, pair: str) -> dict:
        st = self.pairs.get(pair)
        if not st:
            return {"bars": []}
        bars = list(st.candles.bars)[-300:]
        closes = pd.Series([b["close"] for b in bars], dtype=float)
        e20 = ema(closes, S.ema_fast).tolist() if len(bars) else []
        e50 = ema(closes, S.ema_slow).tolist() if len(bars) else []
        return {"pair": pair, "bars": bars, "current": st.candles.current, "ema20": e20, "ema50": e50,
                "tf": S.timeframe_min, "markers": self._markers(st, bars)}

    def _markers(self, st: PairState, bars: list[dict]) -> list[dict]:
        if not bars:
            return []
        tf = S.timeframe_min * 60_000
        first = bars[0]["time"]
        out = []
        if S.signal_source == "pine":
            df = st.candles.frame()
            if len(df) > S.pine_ema_slow + 5:
                out += [dict(m, src="chart") for m in pine.simulate(pine.enrich(df), rm.effective_fee(st.instrument)) if m["time"] >= first]
        elif S.signal_source == "ut":
            df = st.candles.frame()
            if len(df) > S.ut_atr_period + 5:
                out += [dict(m, src="chart") for m in ut.simulate(ut.enrich(df)) if m["time"] >= first]
        # the bot's actual paper fills, snapped to their bar
        for t in self.store.trades(500):
            if t["pair"] != st.pair:
                continue
            for ts, kind in ((t["opened_at"], "bot_in"), (t["closed_at"], "bot_out")):
                ms = int(ts * 1000)
                if ms >= first:
                    out.append({"time": ms - ms % tf, "kind": kind, "src": "bot", "reason": t["reason"]})
        p = self.positions.get(st.pair)
        if p:
            ms = int(p.opened_at * 1000)
            if ms >= first:
                out.append({"time": ms - ms % tf, "kind": "bot_in", "src": "bot"})
        return sorted(out, key=lambda m: m["time"])

    # ================================================================ plumbing
    def _persist(self, pos: tm.Position):
        self.store.save_position(pos.id, pos.to_dict())

    def _save_wallet(self):
        self.store.set("wallet_inr", self.wallet_inr)

    # ---------------------------------------------------------------- live settings
    @property
    def LIVE_LIMITS(self) -> dict:
        big = S.account_currency == "INR"
        # Nov24: USDT minimums lowered for the $100 wallet, whose defaults are
        # $0.30 stop / $0.04 gap / $0.15 early cut (the old floors rejected them).
        return {"stop_loss_net": (10.0 if big else 0.05, 5000.0 if big else 100.0),
                "profit_lock_min": (0.0, 5000.0 if big else 50.0),
                "profit_lock_gap": (10.0 if big else 0.01, 5000.0 if big else 50.0),
                "early_loss_cut_net": (10.0 if big else 0.05, 5000.0 if big else 50.0),
                "early_proof_net": (0.0, 2500.0 if big else 25.0)}

    def live_settings(self) -> dict:
        big = S.account_currency == "INR"
        return {"profit_lock_enabled": S.profit_lock_enabled, "profit_lock_min": S.profit_lock_min,
                "profit_lock_gap": S.profit_lock_gap,
                "early_loss_guard_enabled": S.early_loss_guard_enabled,
                "early_loss_cut_net": S.early_loss_cut_net, "early_proof_net": S.early_proof_net,
                "early_loss_grace_sec": S.early_loss_grace_sec,
                # Oct06 NullTradeFix: the active thresholds are derived, not the raw
                # dollars, so show what is really being enforced.
                "early_cut_mode": S.early_cut_mode, "early_cut_r": S.early_cut_r,
                "early_proof_r": S.early_proof_r,
                "early_grace_sec": S.early_grace_sec,
                "profit_lock_min_r": S.profit_lock_min_r, "profit_lock_gap_r": S.profit_lock_gap_r,
                "profit_lock_fee_mult": S.profit_lock_fee_mult,
                "max_fee_share_of_risk_pct": S.max_fee_share_of_risk_pct,
                "ut_mode": S.signal_source == "ut",
                "stop_loss_net_enabled": S.stop_loss_net_enabled, "stop_loss_net": S.stop_loss_net,
                "protection_dollar_mode": S.protection_dollar_mode,
                "signal_source": S.signal_source,
                "llm_preveto": S.llm_local_preveto,
                "llm_mode": S.llm_mode,
                "ut_key_value": S.ut_key_value, "ut_atr_period": S.ut_atr_period,
                "limits": self.LIVE_LIMITS, "symbol": S.symbol,
                "slider": {"max": 1000 if big else 10, "step": 10 if big else 0.01}}

    def reset_live_settings(self) -> dict:
        from config import Settings
        fresh = Settings()   # values from .env
        self.store.set("live_settings", {})
        out = self._apply_live_settings({"ut_mode": fresh.signal_source == "ut",
                                         "stop_loss_net_enabled": fresh.stop_loss_net_enabled,
                                         "stop_loss_net": fresh.stop_loss_net,
                                         "profit_lock_enabled": fresh.profit_lock_enabled,
                                         "profit_lock_min": fresh.profit_lock_min,
                                         "profit_lock_gap": fresh.profit_lock_gap,
                                         "early_loss_guard_enabled": fresh.early_loss_guard_enabled,
                                         "early_loss_cut_net": fresh.early_loss_cut_net,
                                         "early_proof_net": fresh.early_proof_net,
                                         "llm_preveto": fresh.llm_local_preveto})
        self.emit_log("info", f"Settings reset to .env values: {self._lock_text()}")
        self.broadcast("settings", out)
        return out

    def set_ut_mode(self, on: bool) -> None:
        """Checked: trade the UT Bot signal with the five entry gates bypassed.
        Unchecked: back to the rules from .env, gates restored.

        Trade protection is untouched either way - see UT_BYPASS_GATES.

        Safe to flip with a position open. Position.mode is fixed at entry, and
        _finalize_bar manages a position with the rules it was opened under while
        only the active source may open new trades, so the running trade keeps its
        own exits and the switch only affects what is opened next.
        """
        from config import Settings
        env = Settings()                      # the values actually in .env
        if on:
            S.signal_source = "ut"
            for g in UT_BYPASS_GATES:
                setattr(S, g, False)
        else:
            # "our existing rules". If .env itself says ut, fall back to pine, since
            # unchecking the box is a request for the non-UT behaviour.
            S.signal_source = env.signal_source if env.signal_source != "ut" else "pine"
            for g in UT_BYPASS_GATES:
                setattr(S, g, getattr(env, g))

    def _apply_live_settings(self, data: dict) -> dict:
        if "ut_mode" in data:
            want = bool(data["ut_mode"])
            if want != (S.signal_source == "ut"):
                self.set_ut_mode(want)
                held = ", ".join(f"{p} ({q.mode})" for p, q in self.positions.items())
                self.emit_log("info",
                              f"Signal mode -> {SIGNAL_LABELS.get(S.signal_source, S.signal_source)}"
                              + (" with entry gates BYPASSED (UT raw)" if want else " with entry gates restored")
                              + ". Trade protection unchanged."
                              + (f" Open position(s) keep their own rules: {held}" if held else ""))
                self.broadcast("config", {"signal_source": S.signal_source})
        if "stop_loss_net_enabled" in data:
            S.stop_loss_net_enabled = bool(data["stop_loss_net_enabled"])
        if "profit_lock_enabled" in data:
            S.profit_lock_enabled = bool(data["profit_lock_enabled"])
        if "early_loss_guard_enabled" in data:
            S.early_loss_guard_enabled = bool(data["early_loss_guard_enabled"])
        if "llm_preveto" in data:
            want = bool(data["llm_preveto"])
            if want != S.llm_local_preveto:
                S.llm_local_preveto = want
                self.emit_log("info", f"LLM pre-veto checks -> {'ON: the 5 numeric checks now filter signals before the chat' if want else 'OFF: every signal goes to the chat'}")
                self.broadcast("llm", self.llm.view())
        for key, (lo, hi) in self.LIVE_LIMITS.items():
            if key in data and data[key] is not None:
                v = float(data[key])
                if key == "early_proof_net":
                    v = abs(v)
                if not lo <= v <= hi:
                    raise ValueError(f"{key} must be between {lo} and {hi}")
                setattr(S, key, round(v, 2))
        return self.live_settings()

    def _lock_text(self) -> str:
        if not S.profit_lock_enabled:
            return "profit lock OFF"
        if S.protection_dollar_mode:
            return (f"protection arms at +{S.symbol}{S.profit_lock_min + S.profit_lock_gap:,.2f} best NET, "
                    f"protecting exactly {S.symbol}{S.profit_lock_min:,.2f}, then holds "
                    f"{S.symbol}{S.profit_lock_gap:,.2f} behind best NET")
        return (f"profit protection starts at the larger of +{S.symbol}{S.profit_lock_min:,.2f}, "
                f"{S.profit_lock_min_r:g}R and {S.profit_lock_fee_mult:g}x the round-trip fee, "
                f"then trails the best NET by the larger of {S.symbol}{S.profit_lock_gap:,.2f} "
                f"and {S.profit_lock_gap_r:g}R")

    def _guard_text(self) -> str:
        if not S.early_loss_guard_enabled:
            return "early guard OFF"
        if S.early_cut_mode == "net":
            return (f"early guard (legacy net mode) at -{S.symbol}{S.early_loss_cut_net:,.2f} "
                    f"until +{S.symbol}{S.early_proof_net:,.2f} proof")
        return (f"early guard cuts at {S.early_cut_r:g}x stop distance of adverse price move "
                f"(fees excluded) unless {S.early_proof_r:g}x was first seen in favour, "
                f"after {S.early_grace_sec:.0f}s grace")

    def update_live_settings(self, data: dict) -> dict:
        out = self._apply_live_settings(data)
        keys = ("ut_mode", "stop_loss_net_enabled", "stop_loss_net",
                "profit_lock_enabled", "profit_lock_min", "profit_lock_gap",
                "early_loss_guard_enabled", "early_loss_cut_net", "early_proof_net",
                "llm_preveto")
        self.store.set("live_settings", {k: out[k] for k in keys})
        self.emit_log("info", f"Protection settings changed: {self._lock_text()}; {self._guard_text()}. "
                              f"Existing profit locks never loosen.")
        self.broadcast("settings", out)
        return out

    def set_paused(self, v: bool):
        self.paused = v
        self.store.set("paused", v)
        self.emit_log("info", "Bot paused: no new entries (open positions still managed)" if v else "Bot resumed")

    def reset_cooldowns(self, include_daily: bool = False) -> dict:
        """Nov23: clear global + pair spacing so test runs can continue without
        waiting out PAIR_COOLDOWN / GLOBAL_COOLDOWN. Trade history is kept;
        only losses closed at or before this timestamp are ignored by the
        account-guard cooldown rules.

        Nov24: the streak pause, health pause and daily cap are deliberately
        NOT cleared. If one of them is still blocking entries, say so in the
        log and in the reply, instead of implying the bot can trade again.
        """
        now = time.time()
        self.store.set("cooldown_reset_at", now)
        if include_daily:
            # Nov25: also restart today's trade counter from now (history kept).
            self.store.set("daily_count_reset_at", now)
        still = None
        if S.account_guard_enabled:
            still = ag.entry_blocker(self.store.trades(120), "", 0, now,
                                     get_kv=self.store.get, set_kv=self.store.set)
        msg = ("Cooldowns reset: global/pair spacing "
               + ("and today's trade count " if include_daily else "")
               + f"cleared for test run (history kept; reset_at={int(now)})")
        if still:
            msg += f". Entries are still blocked by: {still}"
        self.emit_log("info", msg)
        self.broadcast("cooldowns_reset", {"reset_at": now, "still_blocked": still or ""})
        return {"ok": True, "reset_at": now, "still_blocked": still or ""}

    def emit_log(self, level: str, msg: str):
        entry = {"t": int(time.time() * 1000), "level": level, "msg": msg}
        self.logs.append(entry)
        {"warn": log.warning, "halt": log.error}.get(level, log.info)(msg)
        self.broadcast("log", entry)

    def broadcast(self, kind: str, data):
        if not self.subscribers:
            return
        msg = {"type": kind, "data": data}
        for q in list(self.subscribers):
            try:
                q.put_nowait(msg)
            except asyncio.QueueFull:
                pass
