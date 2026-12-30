# CoinDCX Futures Paper Bot · version Astra_Dec28

> **Astra_Nov25:** paper wallet is now **$100** (all fixed-dollar protections scaled by 1/10 so behaviour per unit of risk is unchanged), the profit lock now runs on LLM-planned trades (`LLM_PLAN_PROTECTIONS=lock`, new default), pairs too small for the wallet are skipped automatically, and the cooldown-reset/dashboard fixes from the Nov23 review are in. See `RELEASE_NOTES_Astra_Nov25.txt`. Start with a fresh `.env` and `data/` folder.


## Astra_Sept29_RegimeGuard — frozen 25C line

This is the dated final baseline requested for review. It preserves the 25C entry/target/trailing core and keeps the isolated restart/re-entry reliability fixes from the immediately preceding 25C upgrade. The only new trade-management rule is an **early failed-entry guard** aimed at the observed `Max P&L ≈ 0 -> full loss` pattern: by default, after a short grace period, a trade that has never reached +$0.50 NET is cut near -$3 NET instead of waiting for the wider structural stop. Once the trade proves itself, the guard stands down and the original 25C manager remains authoritative.

The dashboard is also changed to a content-driven responsive layout so the chart legend/checks cannot overlap the Current Trade section. The right-side controls are now a **Trade Protection** panel with Profit Lock, Trail Gap, Early Loss Cut and Proof Threshold sliders. Each open position shows visual NET-progress, protected-profit and stop-distance bars.

**Important:** all dashboard P&L/protection amounts are NET-of-fees estimates. This is still PAPER trading only.

### New in Astra_Sept29_RegimeGuard

The existing 27 Final signal stays authoritative. After it produces BUY/SELL, a new confirmation layer checks three independent pieces of evidence: **relative closed-bar volume**, a **candle pressure proxy** based on where the candle closed inside its range, and **fresh CoinDCX order-book depth imbalance**. The default score requires at least 1 supportive point. A hard veto requires both unusually active opposite candle pressure and fresh depth strongly stacked against the proposed trade; depth alone cannot veto.

Order-book depth is visible liquidity, not guaranteed intent, and can be cancelled quickly. The candle pressure value is also a proxy rather than true buyer/seller aggressor volume. Stale or missing depth is shown as unavailable instead of being guessed. The dashboard now shows `Vol/Depth score`, RVOL, directional pressure and directional depth beside the normal entry checks. Existing pre-fill slippage protection remains active separately.
## Astra_Sept29_RegimeGuard changes

This build keeps the tested predecessor core and adds three isolated protections based on the included trade evidence:

- **Adaptive loss-aware re-entry guard:** after a same-symbol/same-side stop that never became net-positive, a fresh Pine signal must also pass progressively stronger 7-rule market-quality confirmation. One failed entry requires 5/7, two require 6/7 plus volume, and three or more require 7/7 by default. It is not a fixed cooldown, so a genuinely strong setup can still re-enter.
- **Restart/downtime reconciliation:** the engine writes a heartbeat every five seconds. On restart, restored positions replay the offline gap with 1-minute candles before live ticks resume. If the persisted stop/target was crossed while the process was down, paper accounting closes at that protected level instead of waiting for a much later market price.
- **Profit-lock duplicate-task fix:** lock movements are now reserved and logged synchronously in the tick path so repeated ticks cannot queue identical `profit lock raised` tasks before the first one is persisted.

The original Astra_Sept27_Final tested database/log are preserved under `SOURCE_Astra_Sept27_Final_tested_evidence/`. Active `data/` starts clean so the upgraded build's performance is not mixed with the old test session.

**Validation:** 36 automated tests pass in the validation harness, including dedicated tests for order-book depth metrics, volume/depth confirmation, strong-adverse veto, stale-depth handling, adaptive re-entry, restart stop reconciliation, duplicate profit-lock reporting, and the early failed-entry guard.


Live CoinDCX futures market data, simulated orders. **No order is ever sent to the exchange:** there is no order-placement code in this project.

## LLM direction engine (decide mode, Astra_Oct_30V1)

Every local signal is still the trigger, but the chat no longer just confirms
it. The prompt is **direction-neutral**, and the model replies with the side it
would take **plus the stop-loss and target it would use**:

```
pine / ut / builtin signal        <- decides WHEN to ask
  -> all local entry gates pass
  -> direction-neutral market snapshot -> prompt
  -> ChatGPT (or Grok / Claude) in a real browser window
  -> reply: {"action":"BUY|SELL|HOLD","confidence":..,
             "stop_loss":..,"target":..,"partial_tp":..,"partial_pct":..,
             "breakeven_at":..,"trail_atr":..,"max_hold_bars":..,"reason":".."}
  -> BUY/SELL -> order placed in THAT direction (it may reverse the signal)
  -> HOLD / low confidence / failure -> skipped
  -> trade_manager manages the trade BY THE LLM's PLAN (Astra_CNov10)
```

What stays local and what the model now owns:

| | |
|---|---|
| The model picks | direction (BUY/SELL/HOLD), confidence, stop-loss price, target price |
| The bot enforces | stop band (0.4%–3% of price), fee floor, target fee multiple, risk-based sizing, leverage, slippage, position caps, daily halt |

The model's levels pass through `LLM_LEVELS_MODE` guardrails:

| Setting | Does what |
|---|---|
| `LLM_LEVELS_MODE=clamped` | model's shape, bot's rails — out-of-band stops pulled into the band, unworkable targets fall back to the local ATR levels (default) |
| `LLM_LEVELS_MODE=exact` | use the model's stop/target verbatim after only the geometric sanity check |
| `LLM_LEVELS_MODE=local` | direction from the model, stop/target stay the local 1.5/3 × ATR levels |

Missing or nonsensical levels fall back to the local ATR levels
(`LLM_FALLBACK_LEVELS=true`) or skip the trade (`false`). The five numeric
pre-veto checks from Oct_26V2 judged the **local** signal's side, so they are
**off** in decide mode; a **Pre-veto** switch in the dashboard's LLM panel
turns them back on for the session.

### LLM trade plan (Astra_CNov10)

With `LLM_TRADE_PLAN=true` (default) the chat's reply is a whole trade plan and
the position is opened in mode `llm`: trade_manager follows the plan instead of
the Pine / UT / built-in exit rules.

| Plan field | What the trade manager does with it |
|---|---|
| `stop_loss` | resting stop; also what risk-based sizing uses |
| `target` | closes everything left |
| `partial_tp` + `partial_pct` | closes that % of the original size at that price (optional) |
| `breakeven_at` | moves the stop to entry + fees when reached (optional) |
| `trail_atr` | after the partial or breakeven, trails the stop N × ATR behind the best price on bar close (optional) |
| `max_hold_bars` | closes at market after N bars (optional) |

Every level is guardrailed by `llm_gate.resolve_plan` (stop band, fee floor,
target cap, partial/breakeven must sit between entry and target). A bad
optional step is dropped and logged; a bad stop/target falls back as before.
`LLM_PLAN_PROTECTIONS` picks what the bot adds on top: `lock` (liquidation +
hard dollar stop + profit lock, default since Nov24), `safety` (liquidation +
hard dollar stop only), `all` (also loss cap and failed-entry cut), `none`
(liquidation only). `LLM_TRADE_PLAN=false` restores Astra_Oct_30V1.

### Confirmation modes (Oct_26V3 behaviour)

Set `LLM_MODE` away from `decide` to restore the reviewer gate: the prompt
states the bot's side and the model can only approve or reject it.

| Setting | Does what |
|---|---|
| `LLM_MODE=decide` | the model picks the direction and levels — **default** |
| `LLM_MODE=agree` | trade only when the model returns the same side |
| `LLM_MODE=veto` | trade unless the model returns the opposite side |
| `LLM_MODE=advisory` | always trade; the reply is only logged |
| `LLM_ON_FAILURE=skip` | no browser, no reply → no trade (default) |
| `LLM_ON_FAILURE=trade` | fall back to the local signal instead |
| `LLM_ENABLED=false` | gate off entirely; identical to the pre-LLM builds |

Watch it work in the **LLM direction engine** panel on the dashboard: how many
signals were asked, how many trades the chat called, how many were skipped,
plus the last decision with its confidence, SL/TP, latency and reason — and
the full prompt and reply one click away.

**First run:** keep `BROWSER_HEADLESS=false`. A browser window opens on the
first signal — log into the chat there once by hand. The profile in
`data/browser_profile` remembers it, and headless works from then on.

Office-laptop browser mode uses the already-installed Microsoft Edge browser by default (`BROWSER_CHANNEL=msedge`), so a separate Chromium download is not required. If Edge is unavailable but Google Chrome is installed, set `BROWSER_CHANNEL=chrome` in `.env`. Only use `BROWSER_CHANNEL=chromium` if you can download the Playwright browser with `python -m playwright install chromium`.

See `RELEASE_NOTES_Astra_Oct_30V1.txt` and `RELEASE_NOTES_Astra_CNov10.txt` for the full design.

## Quick start (Windows)

1. Run `git clone https://github.com/Ravishan11/working-trail.git`, then open the `working-trail` folder.
2. Double-click `installation.bat`. It downloads portable Python and installs packages inside the folder, uses installed Microsoft Edge for browser automation, creates `.env` from `.env.example`, and runs the self-tests. It does not download Chromium or require system Python.
3. Optionally edit `.env` (starting capital, pairs, risk).
4. Double-click `start.bat`. The dashboard opens in your browser automatically. If port 8000 is taken, the bot moves to the next free port and prints the address; it's also saved in `dashboard_url.txt`.

Stop with Ctrl+C. The paper account, open positions and history are saved in `data/paper.db` and resume on the next start. `reset_paper_account.bat` starts fresh.

Before trusting the live paper results, run `backtest.bat` to see how the rules behaved on recent CoinDCX history.

## Dashboard address

Nothing is hard-coded. Set `DASHBOARD_HOST=auto` to bind to your PC's current LAN IP, detected at each start (useful if your router hands out a different IP each time, and lets you open the dashboard from a phone on the same Wi-Fi). `DASHBOARD_PORT` is only a preference: a busy port is skipped automatically, and `auto` lets Windows choose. With `auto` host, anyone on your network can see the dashboard and use its buttons, so only use it on a network you trust.

## Chart-script mode (default: `SIGNAL_SOURCE=pine`)

Trades follow the TradingView script in `pine/coindcx_signals_v2.pine`, ported line for line to Python (`pine_strategy.py`). The dashboard chart draws the script's BUY, SELL and EXIT arrows, plus dots where the bot actually filled. To watch the same signals on TradingView, add the script to the Binance perpetual chart (for example `BINANCE:BTCUSDT.P`) on 15 minutes, since CoinDCX's `B-` contracts mirror Binance.

**Signals**

| Signal | Rule (on a closed 15m bar) |
|---|---|
| BUY | EMA20 crosses above EMA50, or EMA20 is above EMA50 and the close crosses above EMA20; RSI14 between 45 and 65 |
| SELL | Mirror image: crosses below; RSI14 between 35 and 55 |

**Only new signals are traded.**

- **History is ignored.** Candles loaded at start-up are used for indicators only, never for trades.
- **Once per bar.** Each bar is evaluated once.
- **Age limit.** A signal is acted on only if its bar closed less than `SIGNAL_MAX_AGE_SEC` (60 s) ago. After an internet drop or PC sleep, old signals are logged and skipped, never chased.

**Stop and target**

- **Stop and target.** The stop is 1.5 × ATR and the target is 3 × ATR, so the target is always 2R.
- **Stop guardrail.** The stop distance is kept between 0.4% and 3% of price. A very quiet market can't produce a stop so tight that noise and fees hit it, and a wild one can't produce a huge stop.
- **Fee guardrail.** A trade is skipped if its target is less than 4 × the round-trip fees.
- **Size.** Position size still risks 1% of the wallet, so $10 on a $1000 account.

**While a trade is open**

| Event | Action |
|---|---|
| Price reaches +1R | Stop moves to entry ± 0.2% (breakeven after fees) |
| Stop or target touched | Exit immediately on the live price, not at bar close |
| Opposite signal | Exit and open the new direction |
| EMA20 crosses EMA50 against the trade | Exit, and reverse if the opposite signal is also valid |
| After breakeven, a bar closes back through EMA20 | Exit to keep the profit |

| Net profit reaches +$2.50 (after both fees) | Trailing profit lock arms: the stop moves to where the trade still nets about +$1 |
| Profit keeps rising | The lock follows, staying $1.50 behind the best net profit; it never moves back |

**Adjusting the lock from the dashboard.** The *Trade protection* panel above Open positions has Profit Lock, *Initial protected NET* (`PROFIT_LOCK_MIN`), *Trail gap* (`PROFIT_LOCK_TRAIL_GAP`), plus the isolated *Early Loss Cut* and *Proof Threshold* controls. The summary under them shows where the lock arms. Press **Apply** to use the new values immediately, including on open trades; a lock that is already set never loosens. Applied values are saved and survive restarts, taking priority over `.env`. **Reset to .env** goes back to the file's values.

The profit lock is a bot-only layer; the TradingView script doesn't know your position size, so the chart's exits won't include it. The closed-trades table shows **Max P&L**, the best net profit each trade reached, so you can see how much open profit was given back and tune `PROFIT_LOCK_MIN` and `PROFIT_LOCK_TRAIL_GAP`.

The daily 3% halt, position limit, slippage check and liquidation check still apply. Set `SIGNAL_SOURCE=builtin` to go back to the 7-condition strategy below.

**Wallet.** `ACCOUNT_CURRENCY=USDT` with `PAPER_STARTING_CAPITAL=1000` gives a $1000 USDT-margined paper wallet. Set `INR` for rupees. Each currency keeps its own history file (`data/paper_usdt.db`, `data/paper_inr.db`).

## Built-in strategy (`SIGNAL_SOURCE=builtin`)

**Market.** It trades INR-margined perpetual futures. The contracts are quoted in USDT (for example `B-BTC_USDT`), and margin and P&L are converted to ₹ at the USDT/INR rate. That rate comes from, in order: `USDT_INR_RATE` in `.env`, then CoinDCX's futures conversion endpoint if you add a read-only API key, then CoinDCX spot USDTINR as a proxy.

**Timeframe.** It trades 15m bars, with a 1h trend filter. CoinDCX serves 5m candles, so the bot aggregates them into 15m and builds the forming bar live from the trade stream. Each closed bar is then reconciled against the official candles.

**Entry.** Signals are checked only on closed bars. A long needs all of the following (a short is the mirror image):

| Check | Rule |
|---|---|
| Trend | EMA20 above EMA50, and EMA50 rising |
| Higher timeframe | 1h close above the 1h EMA50 |
| Pullback | One of the last 2 bars came within 0.25 ATR of EMA20 |
| Trigger | The bar closed back above EMA20 as a green candle |
| Momentum | RSI14 between 45 and 65 (35 to 55 for shorts) |
| Volume | Volume above 1.2 × its 20-bar average |
| Volatility | ATR between 0.15% and 3% of price |
| Liquidity | Estimated order-book slippage for the size is at most 0.05% |

**Risk**

- **Per trade.** Each trade risks 1% of equity. The loss per unit used for sizing includes fees, 18% GST and slippage.
- **Leverage.** Default 5x, but lowered automatically so the liquidation price sits at least 1.5 stop-distances beyond the stop.
- **Portfolio.** At most 3 positions and at most 3% total open risk.
- **Circuit breaker.** If rolling 24h P&L (realized plus open) reaches −3%, entries halt for 24h and open positions are closed.

**Exits**

- **Stop:** entry ∓ 1.5 ATR.
- **TP1 at 1.5R:** closes 50% and moves the stop to breakeven plus round-trip fees.
- **Trailing stop:** the remaining 50% trails 2 ATR behind the best price, and only ever tightens.
- **Trend reversal:** exits on a bar close beyond EMA50.
- **Liquidation:** checked against the mark price.

**Paper fills.** Each order waits 150 ms (`SIM_LATENCY_MS`), then walks the live order book level by level. If the streamed book is more than 3 s old, it pulls a fresh REST snapshot first. Fees use the instrument's taker fee plus GST. Funding is charged at the live rate at 00:00, 08:00 and 16:00 UTC.

## Dashboard

- **Live prices.** Every trade received from CoinDCX is pushed to the browser immediately.
- **Feed lag.** Shows the delay from the exchange's trade timestamp to your PC, which is mostly your internet round-trip.
- **Chart.** Candles with EMA20/50, plus entry, stop, TP1 and liquidation lines for any open position.
- **Entry checklist.** Shows which conditions passed on the last closed bar for the selected pair.
- **Account.** Equity, open P&L, and the 24h P&L meter against the 3% halt.
- **Positions.** Live ₹ P&L (net of fees) and current R multiple for each position.
- **History.** Closed trades with win rate, profit factor, average R, fees paid and max drawdown.
- **Controls.** Pause entries (open positions are still managed), close one position, or close all.

## Files

| File | Purpose |
|---|---|
| `config.py` | All settings, loaded from `.env` |
| `coindcx_client.py` | Async REST calls (public data plus the optional read-only rate) |
| `market_stream.py` | Socket.IO stream with heartbeat, watchdog and resubscribe |
| `market_data.py` | Order book, live candle builder, per-pair state |
| `indicators.py` | EMA, RSI, ATR (Wilder), resampling |
| `strategy.py` | Built-in entry and structural-exit rules |
| `pine_strategy.py` | Python port of the chart script, plus chart markers |
| `pine/coindcx_signals_v2.pine` | The same script for TradingView |
| `risk_manager.py` | Sizing, leverage and liquidation safety, drawdown math |
| `trade_manager.py` | Position lifecycle rules (TP1, breakeven, trail) |
| `paper_broker.py` | Simulated fills against the live book |
| `engine.py` | Orchestration, funding, circuit breaker, dashboard feed |
| `storage.py` | SQLite persistence |
| `dashboard/` | FastAPI server and the web UI |
| `backtest.py` | Same rules on historical CoinDCX candles |
| `tests/` | Offline tests (`python -m pytest -q tests`) |

## Known limits

- **Approximate liquidation price.** It uses `MAINT_MARGIN_PCT` (0.5%). CoinDCX's real tiers may differ.
- **Taxes not modelled.** Tax isn't simulated. Speak to a tax professional about how crypto futures are taxed for you.
- **Coarser backtest.** The backtest uses bar-based fills: if a bar touched both the stop and TP1, it assumes the stop hit first. It also ignores funding.
- **Report problems.** If CoinDCX changes its stream format, the log (`bot.log`) will show handler errors. Send those lines over for a fix.

This is software for testing a strategy, not financial advice. Paper results are optimistic compared with live trading; run it for weeks, not days, before drawing conclusions.

## OfficePortable runtime

This package does not require Python on Windows PATH and does not require administrator rights. `installation.bat` downloads Python 3.12.10 into the ignored `python\` folder, bootstraps pip, installs packages from `requirements.txt`, and runs the tests. No PATH modification is performed. `start.bat` uses this local runtime. The trading engine remains PAPER-only and uses the same live CoinDCX feed and Volume+Depth logic as the standard build.
## Entry Quality / NULL_ENTRY protection
This build adds a pre-entry quality gate after the existing signal, volume/depth
confirmation and AMD context are calculated. It uses the existing market data to
avoid weak signals that have little immediate directional intent. Normal signals
need 3 evidence families; signals still inside a neutral/accumulation range need 4.
Missing/stale depth is not fabricated and does not automatically block a trade.
