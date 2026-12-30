# Astra — CoinDCX Futures Paper-Trading Bot · Project Handoff (Astra_Nov25)

> **Purpose of this file:** everything needed to understand, run, change or rebuild the project from where it stands at **Astra_Nov25 (25 Nov 2026)**. Keep it in the project root and update it with every new version.

---

## 1. What this project is

Astra is a **paper-trading** bot for **CoinDCX USDT-margined futures**. It runs on a Windows laptop:

- It streams **live** CoinDCX market data (prices, order books, candles).
- It generates signals from chart-script logic (UT Bot by default).
- It asks an LLM (ChatGPT in a real browser window) to decide direction and write a trade plan.
- It **simulates** the order against the live order book.
- It manages the position with its own protection rules.
- It shows everything on a local web dashboard.

**No real order is ever sent.** There is no order-placement code anywhere in the project. The only authenticated call (optional) reads the USDT/INR conversion rate.

| Item | Value |
|---|---|
| Current version | `Astra_Dec28` (`config.py` → `VERSION`) |
| Previous version | `Astra_Nov24` |
| Language | Python 3.10+ (portable Python installed inside the folder by `installation.bat`) |
| Wallet | **$100 USDT** paper (`PAPER_STARTING_CAPITAL=100`) |
| Timeframe | 15-minute bars (`TIMEFRAME_MIN=15`) |
| Pairs | Auto: 5 scan bots share the tradable part of the top 100 by volume (`SCAN_BOTS=5`, `SCAN_UNIVERSE=100`) |
| Signal source | UT Bot (`SIGNAL_SOURCE=ut`) |
| LLM | ChatGPT via Playwright + Microsoft Edge (`LLM_MODE=decide`) |
| Tests | 318 total (308 pass + 10 browser tests skipped without a browser in a clean env) |

---

## 2. Quick start (Windows)

1. Unzip `Astra_MOD_Nov24.zip` into a **new, empty folder**.
2. Double-click **`installation.bat`**. This sets up portable Python, installs `requirements.txt`, creates `.env` from `.env.example` and runs all tests. It refuses to finish if any test fails.
3. Optionally edit `.env`.
4. Double-click **`start.bat`**. The dashboard opens in the browser (default `http://127.0.0.1:8000`; the next free port is used if 8000 is busy, and the address is written to `dashboard_url.txt`).
5. **First run:** a browser window opens on the first signal. Log into ChatGPT there once by hand; the login is remembered in `data/browser_profile`.
6. Stop with **Ctrl+C**. The account, positions and history are saved in `data/` and resume on the next start.

Other launchers:

| File | Does |
|---|---|
| `backtest.bat` / `backtest.py` | Historical backtest on real CoinDCX candles (`python backtest.py --days 60`) |
| `reset_paper_account.bat` | Deletes the paper DB; restarts with `PAPER_STARTING_CAPITAL` |
| `portable_path_fix.bat` | Repairs paths if the folder is moved |

### ⚠️ Upgrade rule (important)

**Never copy an old `.env` or `data/` folder into a new version.**
- Old `.env` files carry old values. For example, Nov23 used a $1,000 wallet and a −$3 stop.
- Dashboard slider values saved in `data/paper_*.db` **override `.env`**.

Start fresh, or press **"Reset to .env"** on the dashboard.

---

## 3. How a trade happens (architecture)

```
CoinDCX WebSocket + REST (public data)
   │  market_stream.py / coindcx_client.py / market_data.py
   ▼
engine.py  ── builds 15m candles from ticks, on every CLOSED bar:
   │
   ├─ 1. Signal: ut_strategy.py (default) | pine_strategy.py | strategy.py (builtin)
   ├─ 2. Local entry gates: market_confirmation.py (volume/pressure/depth),
   │     market_structure.py (AMD), entry_quality.py, adaptive re-entry guard,
   │     regime / direction-health guard, correlation guard
   ├─ 3. Capacity + account checks (engine._entry_blocker):
   │     paused? daily-drawdown halt? position already open? correlation group?
   │     max open positions? portfolio risk cap? → account_guard.entry_blocker
   │     (streak pause, health pause, daily trade cap, global + pair cooldowns)
   │     Capacity reasons ("max …", "portfolio risk cap") can HOLD the signal in
   │     a pending queue; account-guard reasons always SKIP it.
   ├─ 4. LLM gate (llm_gate.py): direction-neutral market snapshot → prompt →
   │     ChatGPT in Edge via Playwright → JSON reply:
   │     {action BUY|SELL|HOLD, confidence, stop_loss, target, partial_tp,
   │      partial_pct, breakeven_at, trail_atr, max_hold_bars, reason}
   │     → HOLD / low confidence / failure → skip
   │     → confidence floor: LONG 0.70, SHORT 0.48
   │     → price-drift check during the wait (0.35%)
   ├─ 5. Plan guardrails (llm_gate.resolve_plan): stop band 0.4–3%, fee floor,
   │     target cap, partial/breakeven between entry and target
   ├─ 6. Sizing (risk_manager.size_position): 1% of equity at risk, fee-aware
   │     stop widening, safe leverage vs liquidation, exchange min qty/notional
   ├─ 7. Paper fill (paper_broker.py): 150 ms simulated latency, walks the LIVE
   │     order book → realistic spread + slippage
   └─ 8. Management on every tick (trade_manager.check_tick), in this order:
         liquidation → hard dollar stop → loss cap → profit lock → early cut →
         mode exits (LLM plan: stop/target/partial/breakeven/trail/time stop)
   ▼
storage.py (SQLite)  +  dashboard/server.py (FastAPI + WebSocket) → index.html
```

### Position modes

- **`llm`** (normal case): the trade is managed by the LLM's plan.
- **`ut` / `pine` / `builtin`**: chart-rule exits. Used when the LLM levels are unusable and fall back to local ATR levels, or when the trade plan is off.

The mode is fixed at entry and never changes.

### Which protections run on an LLM-planned trade (`LLM_PLAN_PROTECTIONS`)

| Value | Dollar stop | Profit lock | Loss cap | Early cut |
|---|---|---|---|---|
| **`lock` (Nov24 default)** | ✅ | ✅ | — | — |

Since Nov25, `lock` and `all` also include the **breakeven step** (only active when `BREAKEVEN_STEP_ENABLED=true`).
| `safety` (default until Nov23) | ✅ | — | — | — |
| `all` | ✅ | ✅ | ✅ | ✅ |
| `none` | — | — | — | — |

Liquidation always applies. Non-LLM modes always run every protection.

---

## 4. File map

| File | Lines | Role |
|---|---|---|
| `main.py` | 168 | Entry point: logging, engine, uvicorn dashboard |
| `config.py` | 749 | All settings (dataclass `Settings`), `.env` loading, `validate()`, `VERSION` |
| `engine.py` | 2249 | Orchestrator: universe scan, candles, signals, gates, LLM calls, opening/closing, restart reconciliation, dashboard snapshot, live settings |
| `trade_manager.py` | 668 | `Position` dataclass + pure exit logic (dollar stop, loss cap, profit lock, early cut, LLM-plan exits). No I/O |
| `risk_manager.py` | 166 | Position sizing, fee floor, leverage, liquidation price, drawdown breaker |
| `account_guard.py` | 325 | Account-level breakers derived from trade history: streak pause, fail-cut health pause, daily cap, global/pair cooldowns, profit ratchet |
| `llm_gate.py` | 1799 | Snapshot building, prompts (decide / agree / veto / advisory), browser automation, reply parsing, plan guardrails |
| `market_confirmation.py` | 131 | Relative volume, candle-pressure proxy, order-book depth imbalance |
| `market_structure.py` | 137 | AMD (accumulation/manipulation/distribution) + volume context |
| `entry_quality.py` | 152 | Entry-quality score to reduce "null entries" |
| `ut_strategy.py` | 179 | UT Bot Alerts port (matches `pine/ut_bot_alerts_v6.pine`) |
| `pine_strategy.py` | 130 | "CoinDCX Intraday Signals v2" port (matches `pine/coindcx_signals_v2.pine`) |
| `strategy.py` | 159 | Original built-in 7-condition pullback strategy |
| `indicators.py` | 44 | RSI / ATR / EMA (Wilder smoothing) |
| `market_data.py` | 229 | Order books, prices, funding, candle builder |
| `market_stream.py` | 164 | CoinDCX Socket.IO stream with watchdog and resubscribe |
| `coindcx_client.py` | 149 | Async REST wrapper (public endpoints only) |
| `paper_broker.py` | 66 | Simulated market orders against the live book |
| `storage.py` | 99 | SQLite: `kv`, `positions`, `trades`, `ledger`, `equity` |
| `backtest.py` | 337 | Bar-based historical backtest |
| `bump_version.py` | 60 | Renames the version in config, README, launchers, tests |
| `dashboard/server.py` | 153 | FastAPI app, REST + WebSocket, POST header check |
| `dashboard/static/index.html` | — | Single-page dashboard (lightweight-charts from jsDelivr) |
| `pine/*.pine` | — | TradingView reference scripts for the ported strategies |
| `tests/` | — | `conftest.py`, `test_core.py`, `test_llm_gate.py`, `test_llm_plan.py`, `test_account_guard.py`, `test_nov24.py`, `render_layout.py` |
| `.env.example` | — | Every setting with comments; copied to `.env` on install |
| `requirements.txt` | — | aiohttp, python-socketio, pandas, numpy, python-dotenv, fastapi, uvicorn, colorama, pytest, playwright |
| `RELEASE_NOTES_Astra_*.txt` | — | Nov17, Nov19, Nov23, Nov24 |

---

## 5. Configuration reference (Nov24 shipped values)

Everything lives in `.env` (template: `.env.example`, defaults in `config.py`).

### 5.1 Account and risk

| Setting | Value | Meaning |
|---|---|---|
| `ACCOUNT_CURRENCY` | USDT | USDT-margined futures, wallet in $ |
| `PAPER_STARTING_CAPITAL` | **100** | Paper wallet (was 1000 through Nov23) |
| `MAX_RISK_PER_TRADE_PCT` | 1.0 | 1R = 1% of equity = **$1** on $100 |
| `MAX_TOTAL_RISK_PCT` | 3.0 | Open-risk cap across positions |
| `MAX_OPEN_POSITIONS` | 3 | |
| `DEFAULT_LEVERAGE` | 5 | Further capped by liquidation safety |
| `MAX_DAILY_DRAWDOWN_PCT` | 3.0 | Rolling 24h breaker halts trading |
| `MIN_STOP_PCT` / `MAX_STOP_PCT` | 0.4 / 3.0 | Allowed stop band |
| `MAX_FEE_SHARE_OF_RISK_PCT` | 10 | Stop is widened until fees ≤ 10% of risk |
| `MAX_SLIPPAGE_PCT` | 0.05 | Pre-fill slippage check |

### 5.2 Dollar protections — the **scaling rule**

All of these are **absolute amounts in account currency**. With `PROTECTION_DOLLAR_MODE=true` (default) they are applied literally. Because the wallet went from $1,000 to $100, **each was divided by 10** so it stays the same fraction of 1R. Tests prove both setups make identical decisions.

| Setting | $1,000 (≤ Nov23) | **$100 (Nov24)** | Role |
|---|---|---|---|
| `STOP_LOSS_NET` | 3.0 | **0.30** | Hard whole-trade NET stop |
| `PROFIT_LOCK_MIN` | 0.80 | **0.08** | Profit protected when the lock arms |
| `PROFIT_LOCK_TRAIL_GAP` | 0.40 | **0.04** | Trail distance behind best NET |
| `PROFIT_LOCK_ARM_BUFFER` | 0.12 | **0.012** | Arms at MIN + buffer (prevents same-tick exit) |
| `PROFIT_FLOOR_TRIGGER_NET` | 1.50 | **0.15** | Only used when dollar mode is off |
| `PROFIT_FLOOR_NET` | 0.50 | **0.05** | Only used when dollar mode is off |
| `EARLY_LOSS_CUT_NET` | 1.5 | **0.15** | Failed-entry cut |
| `EARLY_PROOF_NET` | 0.50 | **0.05** | Profit that "proves" an entry |
| `LOSS_CAP_NET` | 5.0 | **0.50** | Never-positive loss cap |
| `LOCK_REPORT_STEP_NET` (new) | 0.25 (was hard-coded) | **0.025** | Lock move needed before it's logged and saved |

> **Since Nov25 this is automatic:** each trade scales these values by *wallet equity at entry ÷ `PROTECTION_REF_WALLET` (100)*. You only edit the table if you want different behaviour, never because the balance changed.

Validation in `config.validate()` enforces relationships such as `EARLY_LOSS_CUT_NET < STOP_LOSS_NET` and `ARM_BUFFER ≤ TRAIL_GAP`.

### 5.3 Universe

| Setting | Value | Meaning |
|---|---|---|
| `PAIRS` | (empty) | Empty = auto scan; or a comma list like `B-ETH_USDT,B-SOL_USDT` (not filtered for wallet size) |
| `SCAN_BOTS` | 5 | Bots sharing the coin list, no overlap (0 = one list of `SCAN_TOP_N`) |
| `SCAN_UNIVERSE` | 100 | Coins considered, before the liquidity and wallet filters |
| `SCAN_PICKS_PER_BAR` | 3 | Most signals sent to the LLM per bar |
| `SCAN_TOP_N` | 8 | Pairs watched when `SCAN_BOTS=0` |
| `RESCAN_HOURS` | 1 | Universe refresh |
| `LIQUIDITY_FILTER_ENABLED` | true | Spread ≤ 0.08%, depth ≥ $25,000 |
| `AFFORDABILITY_FILTER_ENABLED` (new) | true | Drops pairs whose exchange minimum order can't fit 1R (BTC on $100) |

### 5.4 LLM

| Setting | Value | Meaning |
|---|---|---|
| `LLM_MODE` | decide | Model picks the side and plan (`agree`/`veto`/`advisory` also available) |
| `LLM_TRADE_PLAN` | true | Trade managed by the model's plan (mode `llm`) |
| `LLM_PLAN_PROTECTIONS` | **lock** | See table in §3 |
| `LLM_LEVELS_MODE` | clamped | Model levels pulled into the bot's rails |
| `LLM_MIN_CONFIDENCE` | 0.48 | Floor for SHORTs |
| `LLM_MIN_CONFIDENCE_LONG` | 0.70 | Floor for LONGs (Nov23) |
| `LLM_DEFAULT_CONFIDENCE` | 0.40 | Used when a reply omits confidence (must be below the minimum) |
| `LLM_ON_FAILURE` | skip | No reply → no trade |
| `LLM_MAX_PRICE_DRIFT_PCT` | 0.35 | Skip if price ran during the wait |
| `LLM_REPLY_TIMEOUT_S` / `LLM_TOTAL_TIMEOUT_S` | 180 / 600 | |
| `BROWSER_BASE_URL` | https://chatgpt.com | Grok / Claude UIs also supported |
| `BROWSER_CHANNEL` | msedge | `chrome` or `chromium` as alternatives |
| `BROWSER_HEADLESS` | false | Keep false until logged in |

### 5.5 Account guard (`account_guard.py`)

| Setting | Value | Meaning |
|---|---|---|
| `STREAK_PAUSE_LOSSES` / `_HOURS` | 3 / 4h | 3 losses in a row (any pair) → pause 4h |
| `GLOBAL_COOLDOWN_MIN` | 20 | After any loss, no entry anywhere |
| `PAIR_COOLDOWN_MIN` | 120 | After a loss on a pair, either side |
| `PAIR_COOLDOWN_AFTER_2LOSS_MIN` | 180 | After 2 consecutive losses on the pair |
| `PAIR_2LOSS_WINDOW_HOURS` (new) | 24 | The 2 losses must be within this window (0 = no limit) |
| `MAX_TRADES_PER_DAY` | 6 | Daily close cap |
| `HEALTH_WINDOW` / `HEALTH_MAX_FAILCUT_RATE` / `HEALTH_PAUSE_HOURS` | 10 / 0.5 / 12h | Half of last 10 trades failed-entry-cut → pause |
| `RATCHET_TRIGGER_PCT` / `RATCHET_RISK_MULT` | 50% / 0.5 | Halve risk once the account is +50% |

A same-pair **opposite-side flip** is exempt from the global and pair cooldowns. The **"Reset cooldowns"** button clears only the global and pair cooldowns. It does not clear the streak pause, health pause or daily cap, and the reply says when one of those is still active.

---

## 6. Dashboard and API

| Method | Path | Does |
|---|---|---|
| GET | `/` | Dashboard page |
| GET | `/api/snapshot` | Full state |
| GET | `/api/candles/{pair}` | Chart data |
| GET | `/api/trades.csv` | Entire closed-trade history |
| GET/POST | `/api/settings` | Live protection settings (saved in DB, override `.env`) |
| POST | `/api/settings/reset` | Back to `.env` values |
| POST | `/api/pause`, `/api/resume` | Stop/allow new entries |
| POST | `/api/close/{pair}`, `/api/flatten` | Close one / all paper positions |
| POST | `/api/cooldowns/reset` | Clear global + pair cooldowns |
| WS | `/ws` | Live ticks, logs, positions |

**Nov24 security note:** every POST must carry the header `X-Astra-Dashboard: 1`. The page adds it automatically. This stops other websites from pressing the buttons, but it is **not a login**. With `DASHBOARD_HOST=auto`, anyone on your Wi-Fi can open and use the dashboard.

---

## 7. Data and persistence

- **Database:** `data/paper_usdt.db` (SQLite, WAL mode). Tables: `kv` (wallet, settings, pauses, `cooldown_reset_at`, heartbeat), `positions`, `trades`, `ledger`, `equity`.
- **Restart safety:** a heartbeat is written every 5 s. On restart, restored positions replay the offline gap with 1-minute candles. A stop or target crossed while the bot was down is closed at that level.
- **Browser login:** `data/browser_profile/`.
- **Logs:** `bot.log`; the dashboard shows the last 300 lines.

---

## 8. Testing

```
python -m pytest -q
```

- `tests/conftest.py` (new in Nov24) runs the existing suite at the **$1,000 calibration** it was written for, by setting both the settings object and the environment variables.
- Tests marked `@pytest.mark.real_defaults` instead check the **real shipped $100 defaults**, with any local `.env` removed from view.
- `tests/test_nov24.py` (34 tests) covers:
  - the profit lock on LLM plans
  - cooldown reset and display
  - the two-loss window and message
  - the POST header check
  - the $100 = 1/10 scaling, including the identical-decisions proof across both setups
  - lock save throttling
  - the affordability filter
- Browser tests in `test_llm_gate.py` need Edge/Chromium. They are skipped where no browser is available.
- `installation.bat` runs the suite and blocks the install on any failure.
- **Lesson from Nov24:** test only with packages in `requirements.txt`. `fastapi.testclient` needs `httpx`, which isn't in requirements and broke the install. Before shipping, run the suite in a clean environment:
  ```
  python -m venv cleanenv && cleanenv\Scripts\pip install -r requirements.txt
  cleanenv\Scripts\python -m pytest -q
  ```
  Expected Nov24 result in that setup: **279 passed, 10 skipped**.

---

## 9. Version history (lineage)

Older entries are summarised from code comments and release notes.

| Version | Key change |
|---|---|
| Sept27_Final / Sept29_RegimeGuard | 25C entry/target core; volume + depth confirmation; adaptive re-entry guard; restart reconciliation; early failed-entry guard |
| Oct05_AMDVolume | AMD market-structure context |
| Oct06_NullTradeFix | Fee-aware stops; R- and fee-relative profit lock |
| Oct12_V3 | `PROTECTION_DOLLAR_MODE`: panel dollars taken literally |
| Oct19V1 | UT Bot becomes default; liquidity filter; lock arm buffer |
| Oct26V2 / V3 | LLM pre-veto checks; account guard (streaks, cooldowns, health, ratchet) |
| Oct_27V4 / Oct_30V1 | LLM **decide** mode: model picks direction and levels |
| CNov10 | **LLM trade plan**: partial TP, breakeven, ATR trail, time stop; `LLM_PLAN_PROTECTIONS` |
| Nov17 | Fresh chat page before every prompt |
| Nov19 | Confidence floor 0.55 → 0.48; softer prompt to trade more |
| Nov23 | Tighter profit lock; LONG floor 0.70; pair cooldown 120/180; Reset-cooldowns button |
| Nov24 | Review fixes + $100 wallet |
| **Nov25** | Reset + today's count button; breakeven step (off); ChatGPT sizing (record-only); size-scaled protections |

---

## 10. Nov24 changes in detail

1. **The profit lock now runs on LLM trades.** Under the old `safety` default the lock never ran on mode-`llm` trades, so Nov23's lock tightening had no effect (only one trade had ever closed as `profit_lock_stop`). The new `lock` set adds the lock without the loss cap or early cut, and the decide prompt mentions it.
2. **$100 wallet.** All dollar protections are ÷10 (table in §5.2), with dashboard slider minimums and step lowered to fit.
3. **`LOCK_REPORT_STEP_NET`.** This replaces a hard-coded $0.25, and the first arming is always saved. Without it, a locked stop on $100 was rarely persisted, and a restart lost it.
4. **Affordability filter.** Pairs the wallet can't size at the tightest allowed stop are dropped from the auto scan, and the next liquid pair fills the slot. This avoids wasting a ChatGPT prompt on a signal that can't be traded.
5. **Account guard fixes:**
   - the dashboard status now honours the cooldown reset
   - the pair message shows the real 180m
   - the two-loss count is limited to a 24h window
   - the reset reports any pause it didn't clear
6. **Dashboard POST header check** (stops cross-site button presses).
7. **Cleanup:** unused variables, a redundant import, stale messages and comments.
8. **Test infrastructure:** `conftest.py` calibration fixture, `real_defaults` marker, `test_nov24.py`, and no `httpx` dependency.

---

## 10b. Nov25 changes

Based on the first live Nov24 day: 9 trades, 7 lock wins averaging +$0.084, 2 dollar-stop losses averaging −$0.308, net −$0.03. That needs a 78.6% win rate to break even; the day's was 77.8%.

1. **"Reset cooldowns + today's count" button.** Also restarts the daily trade counter from the moment it's pressed (`daily_count_reset_at`). History is kept. The streak and health pauses are still not cleared.
2. **Breakeven step, off by default.** Once best NET reaches `BREAKEVEN_TRIGGER_NET` ($0.05), the stop moves to the price that nets `BREAKEVEN_LOCK_NET` ($0.00). Exits are named `breakeven_net_stop`. Replaying the Nov24 SOL loser, it would have closed near $0 instead of −$0.31.
3. **ChatGPT sizing, `LLM_SIZING=record`.** ChatGPT suggests `size_mult` (0.5–2.0) and `leverage` (≤ `LLM_MAX_LEVERAGE` 10, still capped for liquidation safety).
   - In `record` mode the bot trades normal size and logs what ChatGPT's size would have made.
   - In `apply` mode it trades ChatGPT's size.
   - **Every fixed-dollar protection scales with `size_mult`** (`trade_manager.usd`), so a 2× trade exits at the same prices as a 1× trade. Tests prove this.
4. **New trade columns:** `confidence`, `size_mult`, `llm_size_mult`, `llm_leverage`, `pnl_normal_inr`, `pnl_llm_inr`.
5. **Dashboard:** a "ChatGPT confidence record" table showing win rate and normal-vs-ChatGPT-size P&L by confidence band.
6. **Protections follow the real wallet** (`PROTECTION_REF_WALLET=100`). The dollar protections are written for a $100 reference wallet and scaled per trade by *equity at entry ÷ 100*, fixed at entry. On $250 the stop becomes −$0.75 and the lock +$0.20, the same 0.3R and 0.08R. This is what live trading needs: whatever real balance is read from CoinDCX, sizing and protections both follow it. `0` turns scaling off.
7. **ChatGPT sizes in CoinDCX terms.** It sees the wallet's equity and free margin and replies with `margin` (USDT) and `leverage`. Position = margin × leverage, which the bot converts to a size multiple with the same limits. The position card shows "margin × leverage = position" and "loses $X at stop".

**When to switch sizing to `apply`:** after ~40+ trades, if the higher confidence bands show clearly better win rates and the "ChatGPT size" total beats "Normal size".

---

## 11. Known limitations and open items

| Item | Status / note |
|---|---|
| Very tight lock on $100 | Arms at about +$0.08 net (0.08R) and trails $0.04. Winners get banked early and LLM targets are rarely reached. **Review after 1–2 days of trades.** |
| BTC (and other large-minimum pairs) | Not tradable at $1 risk; excluded automatically. Raising wallet or risk would bring them back. |
| LONG confidence floor 0.70 | Based on 18 trades (about 7 longs); may just reflect one week's market direction. Revisit with more data; could become a dashboard setting. |
| Not yet built | XAU-specific size cut; changing the stop size itself. (Confidence sizing: built in Nov25, record-only.) |
| Dashboard has no login | Use `DASHBOARD_HOST=127.0.0.1` unless on a trusted network |
| Dashboard pair-cooldown display | Shows only the newest closed trade's pair |
| Candle-pressure "volume delta" | An OHLCV proxy, not true aggressor volume; order-book depth can be spoofed |
| ChatGPT UI changes | Browser automation can break when the chat UI changes; check `llm_gate.py` selectors |
| Paper only | No live trading path exists; adding one would need a separate, carefully reviewed module |

---

## 12. How to make the next version

1. Copy the folder to a new name, for example `Astra_MOD_Nov2X`, **without** `.env`, `data/*.db*`, `data/browser_profile`, `bot.log`, `__pycache__` or `.pytest_cache`.
2. Make the change. Keep `trade_manager.py` free of I/O, and put new settings in **`config.py` + `.env.example` + `validate()`**.
3. If you add a dollar-denominated setting, add it to `CAL_1000` in `tests/conftest.py` (with its $1,000 value), and follow the scaling rule in §5.2.
4. Add tests in a new `tests/test_<version>.py`, using only packages from `requirements.txt`.
5. Run `python bump_version.py Astra_<NewVersion>`. It updates `config.py`, README, launchers and `test_core.py`.
6. Write `RELEASE_NOTES_Astra_<NewVersion>.txt`, and update this `project.md` (§1, §5, §9, §10, §11).
7. Run the tests in a **clean venv** (§8), then zip.

---

## 13. Rebuild / handoff prompt

To continue with an AI assistant or a developer, share the zip plus this file and say:

> "This is Astra_Nov24, a CoinDCX futures paper-trading bot (Python, FastAPI dashboard, ChatGPT browser gate). Read `project.md` first. Wallet is $100 with all dollar protections scaled ÷10 from the $1,000 calibration; tests run the old suite at $1,000 via `tests/conftest.py`. The open items are in §11. My next change is: …"
