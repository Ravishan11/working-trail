"""Central configuration. Every value can be overridden in .env."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

VERSION = "Astra_Dec28"
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _f(name: str, default: float) -> float:
    v = os.getenv(name, "").strip()
    return float(v) if v else default


def _i(name: str, default: int) -> int:
    v = os.getenv(name, "").strip()
    return int(float(v)) if v else default


def _b(name: str, default: bool) -> bool:
    v = os.getenv(name, "").strip().lower()
    return default if not v else v in ("1", "true", "yes", "on")


def _s(name: str, default: str) -> str:
    v = os.getenv(name, "").strip()
    return v or default


def _list(name: str) -> list[str]:
    v = os.getenv(name, "").strip()
    return [p.strip().upper() for p in v.split(",") if p.strip()] if v else []


@dataclass
class Settings:
    # --- Mode ---------------------------------------------------------------
    # Paper trading only. Market data is 100% live; orders are simulated locally.
    # ACCOUNT_CURRENCY=USDT -> USDT-margined futures, wallet in $ (Nov24 default $100)
    # ACCOUNT_CURRENCY=INR  -> INR-margined futures, wallet in Rs
    account_currency: str = field(default_factory=lambda: _s("ACCOUNT_CURRENCY", "USDT").upper())
    paper_starting_capital_inr: float = field(default_factory=lambda: _f(
        "PAPER_STARTING_CAPITAL",
        _f("PAPER_STARTING_CAPITAL_INR", 100_000) if _s("ACCOUNT_CURRENCY", "USDT").upper() == "INR" else 100))

    # Which rules generate entries: "pine" (your chart script) or "builtin" (7-condition pullback)
    signal_source: str = field(default_factory=lambda: _s("SIGNAL_SOURCE", "ut").lower())
    signal_max_age_sec: float = field(default_factory=lambda: _f("SIGNAL_MAX_AGE_SEC", 60))

    # --- LLM entry gate (Astra_Oct_18V11) ------------------------------------
    # Every local signal is turned into a prompt, sent to a chat UI in a real
    # browser, and the reply decides whether the order is placed.
    #
    # Astra_Oct_30V1 adds LLM_MODE=decide: the prompt is DIRECTION-NEUTRAL and
    # the model picks the side itself, replying BUY / SELL / HOLD together with
    # the stop-loss and target prices it would use. The local signal only
    # decides WHEN to ask; the model decides WHAT - including the opposite side
    # of the signal that triggered the question. Size, leverage and every risk
    # cap stay local; the model's stop/target pass through the same local
    # guardrails as before (see llm_levels_mode below).
    llm_enabled: bool = field(default_factory=lambda: _b("LLM_ENABLED", True))
    llm_provider: str = field(default_factory=lambda: _s("LLM_PROVIDER", "browser").lower())
    # decide  : the model picks the side (BUY/SELL/HOLD) and supplies its own
    #           stop-loss and target; the local signal is only the trigger
    # agree   : V3 behaviour - trade only when the model returns the SAME side
    # veto    : trade unless the model returns the OPPOSITE side (HOLD still trades)
    # advisory: always trade; the reply is logged only
    llm_mode: str = field(default_factory=lambda: _s("LLM_MODE", "decide").lower())
    llm_min_confidence: float = field(default_factory=lambda: _f("LLM_MIN_CONFIDENCE", 0.48))
    # Nov23: LONGs require a higher confidence floor (shorts keep llm_min_confidence).
    # Live data showed longs at 28% winrate vs shorts at 55%; raise the bar for BUY.
    llm_min_confidence_long: float = field(default_factory=lambda: _f("LLM_MIN_CONFIDENCE_LONG", 0.70))
    # Oct_27V4. What to do with the stop-loss / target the model returns in
    # decide mode:
    # clamped : use them, but run the same guardrails the bot always applied -
    #           stop distance clamped to MIN/MAX_STOP_PCT of price and widened
    #           past the fee floor, target skipped if it does not clear the
    #           fee multiple. Missing or nonsensical levels fall back to the
    #           local ATR levels (LLM_FALLBACK_LEVELS) instead of trusting junk.
    # exact   : use the model's stop and target verbatim after only the
    #           geometric sanity check (stop on one side, target on the other).
    # local   : direction comes from the model, stop/target stay the local
    #           ATR levels - the Oct_26V3 behaviour with the model's levels ignored.
    llm_levels_mode: str = field(default_factory=lambda: _s("LLM_LEVELS_MODE", "clamped").lower())
    # clamped mode: a target further away than this share of price reads as a
    # hallucinated number rather than a plan, so the levels fall back to local.
    llm_max_target_pct: float = field(default_factory=lambda: _f("LLM_MAX_TARGET_PCT", 10.0))
    # When the model returns no usable stop/target (or geometry that cannot be
    # repaired): true = fall back to the local ATR levels, false = skip the trade.
    llm_fallback_levels: bool = field(default_factory=lambda: _b("LLM_FALLBACK_LEVELS", True))
    # --- Astra_CNov10: the LLM's trade plan -----------------------------------
    # decide mode only. When ON, the chat replies with a whole trade plan -
    # stop_loss, target, and optionally a partial take-profit, a breakeven
    # trigger, an ATR trail and a time stop - and trade_manager manages the
    # trade by THAT plan (position mode "llm") instead of the signal source's
    # own exit rules. Every number still passes llm_gate.resolve_plan first.
    # OFF = the Astra_Oct_30V1 behaviour: model stop/target only, managed by
    # the signal source's rules.
    llm_trade_plan: bool = field(default_factory=lambda: _b("LLM_TRADE_PLAN", True))
    # Which of the bot's own protections still run on top of an LLM plan:
    #   lock   : liquidation + hard dollar stop + the profit lock (Nov24 default)
    #   safety : liquidation + the hard dollar stop (STOP_LOSS_NET) only
    #   all    : also the loss cap, the profit lock and the failed-entry cut
    #   none   : liquidation only - the plan is followed exactly as sent
    # Reversal exits never touch an LLM-planned trade: the chart script that
    # triggered the prompt does not own it.
    llm_plan_protections: str = field(default_factory=lambda: _s("LLM_PLAN_PROTECTIONS", "lock").lower())
    # Nov25 ChatGPT sizing. The model suggests size_mult (x normal risk) and leverage.
    #   record : trade normal size, log what ChatGPT's size would have made (default)
    #   apply  : trade ChatGPT's size, within the limits below
    #   off    : don't ask
    llm_sizing: str = field(default_factory=lambda: _s("LLM_SIZING", "record").lower())
    llm_size_min_mult: float = field(default_factory=lambda: _f("LLM_SIZE_MIN_MULT", 0.5))
    llm_size_max_mult: float = field(default_factory=lambda: _f("LLM_SIZE_MAX_MULT", 2.0))
    llm_max_leverage: int = field(default_factory=lambda: _i("LLM_MAX_LEVERAGE", 10))
    # Partial take-profit share, as sent by the model, is clamped into this band.
    # A plan that names a partial price but no share uses the default.
    llm_plan_partial_min_pct: float = field(default_factory=lambda: _f("LLM_PLAN_PARTIAL_MIN_PCT", 10.0))
    llm_plan_partial_max_pct: float = field(default_factory=lambda: _f("LLM_PLAN_PARTIAL_MAX_PCT", 90.0))
    llm_plan_default_partial_pct: float = field(default_factory=lambda: _f("LLM_PLAN_DEFAULT_PARTIAL_PCT", 50.0))
    # ATR trail multiple, as sent by the model, is clamped into this band.
    llm_plan_trail_atr_min: float = field(default_factory=lambda: _f("LLM_PLAN_TRAIL_ATR_MIN", 0.5))
    llm_plan_trail_atr_max: float = field(default_factory=lambda: _f("LLM_PLAN_TRAIL_ATR_MAX", 5.0))
    # Longest time stop the model may ask for, in bars. 0 = no upper limit.
    llm_plan_max_hold_bars: int = field(default_factory=lambda: _i("LLM_PLAN_MAX_HOLD_BARS", 96))
    # ---- Nov25_fix: LLM live position monitor --------------------------------
    # After entry, on every Nth closed bar (and optionally on a large adverse move),
    # the bot builds a position snapshot and asks ChatGPT whether to HOLD, tighten
    # the stop, move the target, take a partial, or EXIT. Stops only tighten;
    # targets only move further in favour (never closer in a way that reduces R).
    # Requires LLM_ENABLED + browser provider. OFF = plan is static after entry.
    llm_monitor_enabled: bool = field(default_factory=lambda: _b("LLM_MONITOR_ENABLED", True))
    # Ask every this many closed bars while a position is open (1 = every bar).
    llm_monitor_every_bars: int = field(default_factory=lambda: _i("LLM_MONITOR_EVERY_BARS", 1))
    # Also ask when adverse excursion from peak reaches this share of the stop
    # distance (0 = disable the adverse trigger). 0.35 = 35% of original risk given back.
    llm_monitor_adverse_r: float = field(default_factory=lambda: _f("LLM_MONITOR_ADVERSE_R", 0.40))
    # Minimum seconds between two monitor calls on the same position (rate limit).
    llm_monitor_min_sec: float = field(default_factory=lambda: _f("LLM_MONITOR_MIN_SEC", 90.0))
    # Local structure ratchet (no LLM): on bar close, tighten stop behind the newest
    # swing in the trade's favour when price has moved at least this many R.
    dynamic_structure_stop: bool = field(default_factory=lambda: _b("DYNAMIC_STRUCTURE_STOP", True))
    dynamic_structure_min_r: float = field(default_factory=lambda: _f("DYNAMIC_STRUCTURE_MIN_R", 0.5))
    dynamic_structure_lookback: int = field(default_factory=lambda: _i("DYNAMIC_STRUCTURE_LOOKBACK", 8))
    # Require fresh order-book depth to score above this imbalance for entry
    # (in addition to existing confirm rules). 0 = use only confirm_min_depth_imbalance.
    entry_min_depth_imbalance: float = field(default_factory=lambda: _f("ENTRY_MIN_DEPTH_IMBALANCE", 0.15))
    # Reject entry if top-of-book depth (bid+ask notional) is below this USDT.
    entry_min_book_depth_usdt: float = field(default_factory=lambda: _f("ENTRY_MIN_BOOK_DEPTH_USDT", 5000.0))
    # Oct_26V2. The prompt's five numeric veto checks are plain arithmetic on values
    # the snapshot already carries. When this is ON, the bot evaluates them locally
    # BEFORE spending a prompt: any fired check skips the entry without a chat call.
    # This enforces exactly what the prompt already promises ("if ANY of them fires,
    # answer HOLD"), so the model can no longer misread 2.05 against a 2.0 threshold
    # and turn a written veto into an entry - and doomed signals no longer sit in
    # the chat queue aging their snapshot for a minute or more. In advisory mode the
    # flags are logged but the chat is still asked, because advisory exists to
    # observe the model.
    # Oct_27V4: OFF by default - in decide mode the model owns the direction, and
    # these checks were tuned against the LOCAL signal's side. A dashboard switch
    # (LLM pre-veto) toggles it live for sessions that want the extra filter back.
    llm_local_preveto: bool = field(default_factory=lambda: _b("LLM_LOCAL_PREVETO", False))
    # What to do when the browser gate errors or times out.
    # skip = no trade (default, safe)   trade = fall back to the local signal
    llm_on_failure: str = field(default_factory=lambda: _s("LLM_ON_FAILURE", "skip").lower())
    # Price can move while the model is thinking; abandon the entry if it ran away.
    llm_max_price_drift_pct: float = field(default_factory=lambda: _f("LLM_MAX_PRICE_DRIFT_PCT", 0.35))
    # How long to wait when the chat shows NO sign of working (no text, no stop
    # button). While it IS visibly generating, the wait extends to the hard cap.
    llm_reply_timeout_s: float = field(default_factory=lambda: _f("LLM_REPLY_TIMEOUT_S", 180))
    # 0 = no inner cap: wait for as long as the answer is still coming, bounded
    # only by LLM_TOTAL_TIMEOUT_S.
    llm_reply_hard_cap_s: float = field(default_factory=lambda: _f("LLM_REPLY_HARD_CAP_S", 0))
    # Candles sent in the prompt. Oct_20V2 raised this from 6 to 40. Six bars is
    # 90 minutes on the 15m chart: not enough to see where the entry sits in the
    # recent range, and not enough for the model to sanity-check the EMAs it is
    # handed. 40 bars is still a small prompt and answers come back no slower.
    llm_candles: int = field(default_factory=lambda: _i("LLM_CANDLES", 40))
    # Oct_20V2. Send the bot's own rule_checks to the model. OFF by default: it
    # is the bot's own reasoning, and handing a reviewer the conclusion makes it
    # agree rather than check. The "_dir" field is stripped even when this is on.
    llm_send_rule_checks: bool = field(default_factory=lambda: _b("LLM_SEND_RULE_CHECKS", False))
    # Higher-timeframe context is the signal timeframe x this. 15m x 4 = 1h.
    llm_htf_multiple: int = field(default_factory=lambda: _i("LLM_HTF_MULTIPLE", 4))
    # Bars scanned for the swing high/low the entry has to trade through.
    llm_swing_lookback: int = field(default_factory=lambda: _i("LLM_SWING_LOOKBACK", 20))
    # Several pairs close their bars together and queue at the one chat window.
    # Drop a signal that has been waiting longer than this rather than acting on
    # a snapshot the market has moved past. 0 disables the check.
    llm_max_queue_wait_s: float = field(default_factory=lambda: _f("LLM_MAX_QUEUE_WAIT_S", 300))
    # Outer cap. MUST stay above LLM_REPLY_TIMEOUT_S or replies get cut off
    # while the model is still legitimately answering.
    llm_total_timeout_s: float = field(default_factory=lambda: _f("LLM_TOTAL_TIMEOUT_S", 600))
    # Astra_Oct_30V1. Extra attempts after a BROWSER-side failure - prompt box not
    # found, could not type into it, nothing submitted, page crashed. The session is
    # torn down and relaunched between attempts, so the retry starts on a fresh page
    # and a new chat. A slow model is NOT retried (see ReplyTimeout in llm_gate).
    # 0 restores the old behaviour: one attempt, then skip the signal.
    llm_browser_retries: int = field(default_factory=lambda: _i("LLM_BROWSER_RETRIES", 2))
    # Do not start another attempt with less than this left of LLM_TOTAL_TIMEOUT_S.
    # Relaunching Chromium alone costs ~20s, so a shorter window buys nothing and
    # risks answering about a bar that has already gone stale.
    llm_retry_min_budget_s: float = field(default_factory=lambda: _f("LLM_RETRY_MIN_BUDGET_S", 45))

    # --- browser automation --------------------------------------------------
    browser_base_url: str = field(default_factory=lambda: _s("BROWSER_BASE_URL", "https://chatgpt.com"))
    browser_headless: bool = field(default_factory=lambda: _b("BROWSER_HEADLESS", False))
    browser_max_prompts: int = field(default_factory=lambda: _i("BROWSER_MAX_PROMPTS", 25))
    browser_submit_verify_s: float = field(default_factory=lambda: _f("BROWSER_SUBMIT_VERIFY_S", 4))
    browser_settle_polls: int = field(default_factory=lambda: _i("BROWSER_SETTLE_POLLS", 3))
    browser_page_settle_s: float = field(default_factory=lambda: _f("BROWSER_PAGE_SETTLE_S", 2.5))
    # Per-selector wait, used only when the composer has not rendered yet.
    browser_composer_wait_s: float = field(default_factory=lambda: _f("BROWSER_COMPOSER_WAIT_S", 3.0))
    browser_new_chat_each_time: bool = field(default_factory=lambda: _b("BROWSER_NEW_CHAT_EACH_TIME", False))
    browser_profile_dir: str = field(default_factory=lambda: _s("BROWSER_PROFILE_DIR", "data/browser_profile"))
    # Open the browser and load the chat page at START-UP instead of lazily on the
    # first signal. Launch + page load + login check cost ~20s, and paying that
    # inside the gate ages the market snapshot that was captured before it. It also
    # means a cold start discovers "not logged in" on a real signal rather than at
    # boot, when nothing is pending.
    llm_prewarm: bool = field(default_factory=lambda: _b("LLM_PREWARM", True))
    # Confidence assumed when the reply carries an action but no confidence field.
    # Deliberately BELOW the default LLM_MIN_CONFIDENCE: a reply that ignores the
    # JSON contract should not pass a confidence test it never actually answered.
    llm_default_confidence: float = field(default_factory=lambda: _f("LLM_DEFAULT_CONFIDENCE", 0.40))

    # --- Oct19V1: held signals -------------------------------------------------
    # With MAX_OPEN_POSITIONS full, a fresh signal used to be dropped on the floor
    # and the slot then sat empty until some pair happened to signal again - which,
    # on UT flips, can be many bars away. A signal is now HELD and re-tried the
    # moment a position closes. 0 disables holding (pre-Oct19 behaviour).
    pending_signals_enabled: bool = field(default_factory=lambda: _b("PENDING_SIGNALS_ENABLED", True))
    # A held signal is binned once it is older than this many bars. Its snapshot
    # describes a market that no longer exists.
    pending_signal_ttl_bars: float = field(default_factory=lambda: _f("PENDING_SIGNAL_TTL_BARS", 2.0))
    # At most this many signals waiting at once (newest wins, one per pair).
    pending_signals_max: int = field(default_factory=lambda: _i("PENDING_SIGNALS_MAX", 6))

    # --- Oct19V1: exit integrity ----------------------------------------------
    # Exits used to be evaluated ONLY when a trade print arrived for that pair. On a
    # thin instrument the first tick after the stop level can already be well past
    # it: two live CL trades settled at -$4.95 and -$4.63 against a -$3.00 cap.
    # Every open position is now re-checked on a timer with the freshest price
    # available, so a quiet feed can no longer walk through a stop unnoticed.
    # 0 disables the sweep.
    exit_sweep_sec: float = field(default_factory=lambda: _f("EXIT_SWEEP_SEC", 1.0))
    # When the last trade print for a pair is older than this, the sweep falls back
    # to the order book mid before giving up on the pair for this pass.
    exit_sweep_stale_sec: float = field(default_factory=lambda: _f("EXIT_SWEEP_STALE_SEC", 3.0))

    # --- Oct19V1: universe liquidity filter -----------------------------------
    # SCAN_TOP_N ranked purely on 24h turnover, which let thin instruments in on
    # headline volume. Both stop-overshoot trades came from one such pair. A pair
    # must now also be cheap enough to GET OUT of at the size this account trades.
    liquidity_filter_enabled: bool = field(default_factory=lambda: _b("LIQUIDITY_FILTER_ENABLED", True))
    max_spread_pct: float = field(default_factory=lambda: _f("MAX_SPREAD_PCT", 0.08))
    min_book_depth_usdt: float = field(default_factory=lambda: _f("MIN_BOOK_DEPTH_USDT", 25_000))

    # --- Pine script ("CoinDCX Intraday Signals v2") inputs ---------------------
    pine_ema_fast: int = field(default_factory=lambda: _i("PINE_EMA_FAST", 20))
    pine_ema_slow: int = field(default_factory=lambda: _i("PINE_EMA_SLOW", 50))
    pine_rsi_len: int = field(default_factory=lambda: _i("PINE_RSI_LEN", 14))
    pine_rsi_long_min: float = field(default_factory=lambda: _f("PINE_RSI_LONG_MIN", 45))
    pine_rsi_long_max: float = field(default_factory=lambda: _f("PINE_RSI_LONG_MAX", 65))
    pine_rsi_short_min: float = field(default_factory=lambda: _f("PINE_RSI_SHORT_MIN", 35))
    pine_rsi_short_max: float = field(default_factory=lambda: _f("PINE_RSI_SHORT_MAX", 55))
    pine_atr_len: int = field(default_factory=lambda: _i("PINE_ATR_LEN", 14))

    # ---- UT Bot (SIGNAL_SOURCE=ut). Direction and timing only; stop/target/size still
    # come from the pine_* risk settings below, so every tested guardrail still applies.
    ut_key_value: float = field(default_factory=lambda: _f("UT_KEY_VALUE", 1.0))
    ut_atr_period: int = field(default_factory=lambda: _i("UT_ATR_PERIOD", 10))
    ut_use_ha: bool = field(default_factory=lambda: _b("UT_USE_HA", False))
    # A flip that prints right on top of the trailing line is the one most likely to
    # flip straight back. Require the bar to close at least this fraction of the nLoss
    # band clear of the line. 0 disables the filter (pure chart behaviour).
    ut_min_gap_frac: float = field(default_factory=lambda: _f("UT_MIN_GAP_FRAC", 0.0))
    # Astra_Oct_30V1. Signal-driven REVERSAL exits: the UT flip (reverse_signal /
    # trend_flip), the Pine EMA cross against the trade (trend_flip), and the
    # built-in structural exit (trend_reversal). OFF by default: an open trade is
    # now carried to its stop, its target or its protection ladder, and a bar-close
    # signal can no longer take it off at market.
    # NOTE this changes what the strategy IS, not just when it exits. UT Bot is
    # always-in on the chart and the flip is its own exit; with this off, a trade
    # that flips runs to the ATR stop instead. Expect fewer, longer trades and
    # larger individual losses. Everything in trade_manager still applies in full:
    # liquidation, the hard dollar stop, the loss cap, the profit lock, the early
    # failed-entry cut, breakeven and the target are untouched by this flag.
    exit_on_reversal: bool = field(default_factory=lambda: _b("EXIT_ON_REVERSAL", False))
    pine_sl_atr: float = field(default_factory=lambda: _f("PINE_SL_ATR", 1.5))
    pine_tp_atr: float = field(default_factory=lambda: _f("PINE_TP_ATR", 3.0))
    pine_be_at_r: float = field(default_factory=lambda: _f("PINE_BE_AT_R", 1.0))
    pine_be_fee_buf_pct: float = field(default_factory=lambda: _f("PINE_BE_FEE_BUF_PCT", 0.2))
    # Guardrails that keep stop/target sensible whatever ATR does
    min_stop_pct: float = field(default_factory=lambda: _f("MIN_STOP_PCT", 0.4))
    max_stop_pct: float = field(default_factory=lambda: _f("MAX_STOP_PCT", 3.0))
    min_reward_fee_mult: float = field(default_factory=lambda: _f("MIN_REWARD_FEE_MULT", 4.0))

    # --- Trailing profit lock (amounts in account currency, NET of both fees) -----
    # PROFIT_LOCK_MIN is the user-facing activation/protected-profit level. Protection
    # starts as soon as best NET reaches this level, leaving a small headroom so +$1
    # is not treated as a take-profit. Once enough headroom exists the full minimum is
    # protected; after MIN + TRAIL_GAP the normal best-minus-gap trail takes over.
    profit_lock_enabled: bool = field(default_factory=lambda: _b("PROFIT_LOCK_ENABLED", True))
    # Nov25-fix: lower activation so locks arm earlier (was 0.08 → arm at ~0.092).
    # Live Nov24 near-misses peaked +0.074/+0.088 and then rode to -$0.30. New
    # defaults arm the full lock at ~+$0.068 and the breakeven step (now ON) at +$0.05.
    profit_lock_min: float = field(default_factory=lambda: _f("PROFIT_LOCK_MIN", 0.06))
    profit_lock_gap: float = field(default_factory=lambda: _f("PROFIT_LOCK_TRAIL_GAP", 0.03))
    # Oct19V1. In dollar mode the lock used to arm only once best NET reached
    # MIN + GAP, so a $1.00/$1.50 setup protected nothing at all until +$2.50 and
    # a trade that peaked at +$1.90 was free to run back to the stop. The arming
    # test is now MIN + this buffer, and the first protected amount is still
    # exactly MIN. The buffer exists only so the lock cannot arm at the current
    # price and stop the trade out on the same tick, which would turn it into a
    # take-profit. Keep it small; 0 re-creates that same-tick exit.
    # Nov25-fix: tighter arm buffer (was 0.012) so protection starts earlier.
    profit_lock_arm_buffer: float = field(default_factory=lambda: _f("PROFIT_LOCK_ARM_BUFFER", 0.008))
    # Sept29 surgical floor: once a trade has genuinely printed this much NET profit,
    # raise the stop to preserve a small positive NET floor. The existing dynamic
    # trailing lock then takes over and ratchets higher as the winner expands.
    # Nov23: trigger earlier so mid-sized open profits are floored.
    profit_floor_trigger_net: float = field(default_factory=lambda: _f("PROFIT_FLOOR_TRIGGER_NET", 0.15))
    profit_floor_net: float = field(default_factory=lambda: _f("PROFIT_FLOOR_NET", 0.05))
    # Nov24: how far the protected profit must rise before the move is logged and
    # saved to disk (was a hard-coded $0.25 for the $1,000 wallet). The first arming
    # is always saved regardless.
    lock_report_step_net: float = field(default_factory=lambda: _f("LOCK_REPORT_STEP_NET", 0.025))
    # Nov25 / Nov25-fix breakeven step: once best NET reaches the trigger, move the
    # stop to the price that nets BREAKEVEN_LOCK_NET (0 = all fees paid).
    # ON by default from Nov25-fix: the Nov24 live day had two losers that peaked
    # just under the profit-lock arm and then rode to the hard dollar stop. This
    # step closes the "slightly green → full loss" gap.
    # Nov25: the $ protections above are written for a wallet of this size. Each
    # trade scales them by equity-at-entry / this value (0 = no scaling).
    protection_ref_wallet: float = field(default_factory=lambda: _f("PROTECTION_REF_WALLET", 100.0))
    breakeven_step_enabled: bool = field(default_factory=lambda: _b("BREAKEVEN_STEP_ENABLED", True))
    breakeven_trigger_net: float = field(default_factory=lambda: _f("BREAKEVEN_TRIGGER_NET", 0.05))
    breakeven_lock_net: float = field(default_factory=lambda: _f("BREAKEVEN_LOCK_NET", 0.0))

    # --- Oct06 NullTradeFix: make the lock R-relative and fee-aware ----------------
    # The fixed-dollar lock above was calibrated for a $1,000 wallet and ignored the
    # cost of the round trip. On a 0.139% round-trip instrument the fee alone was
    # $2.16 while the lock armed at +$1.00, so the bot banked +$0.75 winners against
    # -$3.00 losers (break-even win rate 76%). The effective activation level is now
    #     max(PROFIT_LOCK_MIN, PROFIT_LOCK_MIN_R x risk, PROFIT_LOCK_FEE_MULT x round-trip fee)
    # and the trail gap scales the same way, so reward and risk stay symmetric at any
    # account size and on any fee schedule. Set *_R and *_FEE_MULT to 0 for the old
    # fixed-dollar behaviour.
    profit_lock_min_r: float = field(default_factory=lambda: _f("PROFIT_LOCK_MIN_R", 0.60))
    profit_lock_gap_r: float = field(default_factory=lambda: _f("PROFIT_LOCK_TRAIL_GAP_R", 0.25))
    profit_lock_fee_mult: float = field(default_factory=lambda: _f("PROFIT_LOCK_FEE_MULT", 3.0))

    # Early failed-entry guard. It only targets trades that have not proved themselves:
    # if the trade never shows EARLY_PROOF favourable movement and then gives up more
    # than EARLY_LOSS_CUT of its stop distance after the grace period, close early
    # instead of allowing the original structural stop to absorb the full loss.
    #
    # Oct06 NullTradeFix. EARLY_CUT_MODE selects how the threshold is measured:
    #   "excursion" (default) - adverse PRICE movement as a fraction of the stop
    #                           distance. Entry/exit fees are a sunk cost of opening
    #                           the trade, not evidence the thesis failed, so they are
    #                           excluded from the comparison.
    #   "net"                 - legacy Oct05 behaviour: whole-trade NET P&L in account
    #                           currency, fees included. Kept for reproducibility.
    # The legacy mode is what produced the NULL_ENTRY cluster: with a $3.00 net cut and
    # a $2.16 round-trip fee only $0.84 of price movement was left, so trades were cut
    # at 6-16% of their own stop distance - inside the spread, within 20 seconds.
    early_loss_guard_enabled: bool = field(default_factory=lambda: _b("EARLY_LOSS_GUARD_ENABLED", True))
    # Oct12_V3. When true, EVERY dollar figure in the Trade protection panel is taken
    # literally: $1.00 initial protected NET protects exactly $1.00, a $0.75 trail gap
    # trails by exactly $0.75, a -$3.00 cut fires at exactly -$3.00 net, and proof is
    # +$0.50 net. No R-multiple and no fee-multiple may raise or lower them.
    # Set false to go back to the Oct06 behaviour where those figures were FLOORS and
    # PROFIT_LOCK_MIN_R / PROFIT_LOCK_TRAIL_GAP_R / PROFIT_LOCK_FEE_MULT and the
    # excursion-based early guard could override them.
    protection_dollar_mode: bool = field(default_factory=lambda: _b("PROTECTION_DOLLAR_MODE", True))
    # Oct12_V3. Hard dollar stop loss. Unlike LOSS_CAP_NET, which only governs a trade
    # that has NEVER been net-positive, this applies to every trade for its whole life:
    # whole-trade NET can never be worse than -STOP_LOSS_NET. Evaluated before every
    # other exit, and pushed into the resting stop price so it survives a restart or a
    # dropped feed.
    # Console logging. The rotating file always keeps everything; these only affect
    # what reaches the terminal.
    log_console_level: str = field(default_factory=lambda: _s("LOG_CONSOLE_LEVEL", "INFO").upper())
    log_dedupe_sec: float = field(default_factory=lambda: _f("LOG_DEDUPE_SEC", 10.0))
    stop_loss_net_enabled: bool = field(default_factory=lambda: _b("STOP_LOSS_NET_ENABLED", True))
    stop_loss_net: float = field(default_factory=lambda: _f("STOP_LOSS_NET", 0.30))
    early_cut_mode: str = field(default_factory=lambda: _s("EARLY_CUT_MODE", "excursion").lower())
    early_cut_r: float = field(default_factory=lambda: _f("EARLY_CUT_R", 0.55))
    early_proof_r: float = field(default_factory=lambda: _f("EARLY_PROOF_R", 0.25))
    early_loss_cut_net: float = field(default_factory=lambda: _f("EARLY_LOSS_CUT_NET", 0.15))
    early_proof_net: float = field(default_factory=lambda: _f("EARLY_PROOF_NET", 0.05))
    # ---- Hard loss cap for trades that were never net-positive ----
    # While a trade's best whole-trade NET P&L (max_pnl) is still below zero, the loss
    # is capped at LOSS_CAP_NET including all charges. A trade that has been net-positive
    # at least once is left to the normal stop / profit-lock machinery.
    loss_cap_enabled: bool = field(default_factory=lambda: _b("LOSS_CAP_ENABLED", True))
    loss_cap_net: float = field(default_factory=lambda: _f("LOSS_CAP_NET", 0.50))
    # Sanity floor. LOSS_CAP_NET is an absolute amount in ACCOUNT CURRENCY, so a value
    # chosen for a USDT wallet (5.0 ~ 0.5R) becomes a hair-trigger on an INR wallet
    # where 1R is 300. The cap is ignored for any position where it would risk less
    # than this fraction of planned risk, which keeps it meaningful across currencies
    # and account sizes. Set to 0 to apply LOSS_CAP_NET literally everywhere.
    loss_cap_min_r: float = field(default_factory=lambda: _f("LOSS_CAP_MIN_R", 0.25))
    early_loss_grace_sec: int = field(default_factory=lambda: _i("EARLY_LOSS_GRACE_SEC", 20))
    # Grace is also expressed in bars of the trading timeframe. A 15m strategy cannot
    # be judged in 20 seconds; the effective grace is the larger of the two.
    early_loss_grace_bars: float = field(default_factory=lambda: _f("EARLY_LOSS_GRACE_BARS", 1.0))

    # --- Oct06 NullTradeFix: fee-aware stop floor ---------------------------------
    # Round-trip fees are a fixed fraction of NOTIONAL, so a tight stop makes them a
    # huge fraction of RISK. At a 0.50% stop and 0.139% round-trip cost, 22% of every
    # 1R was fee before price moved at all - unrecoverable regardless of signal
    # quality. The stop distance is therefore widened until the round trip is at most
    # MAX_FEE_SHARE_OF_RISK_PCT of planned risk. If that cannot be achieved within
    # MAX_STOP_PCT the instrument is simply too expensive to trade on this timeframe
    # and the signal is skipped with an explicit reason.
    fee_aware_stop_enabled: bool = field(default_factory=lambda: _b("FEE_AWARE_STOP_ENABLED", True))
    max_fee_share_of_risk_pct: float = field(default_factory=lambda: _f("MAX_FEE_SHARE_OF_RISK_PCT", 10.0))

    @property
    def margin_currency(self) -> str:
        return self.account_currency

    @property
    def symbol(self) -> str:
        return "$" if self.account_currency == "USDT" else "₹"

    # --- Optional API keys (read-only use: USDT/INR futures conversion rate) --
    api_key: str = field(default_factory=lambda: _s("COINDCX_API_KEY", ""))
    api_secret: str = field(default_factory=lambda: _s("COINDCX_API_SECRET", ""))
    usdt_inr_override: float = field(default_factory=lambda: _f("USDT_INR_RATE", 0.0))

    # --- Universe -----------------------------------------------------------
    pairs: list[str] = field(default_factory=lambda: _list("PAIRS"))       # e.g. B-BTC_USDT,B-ETH_USDT
    scan_top_n: int = field(default_factory=lambda: _i("SCAN_TOP_N", 8))
    # Nov24: when PAIRS is empty, skip pairs whose exchange minimum order is bigger
    # than this wallet can size at 1R (e.g. BTC on a $100 wallet). The next most
    # liquid pair takes the slot, so SCAN_TOP_N pairs are still watched.
    affordability_filter_enabled: bool = field(default_factory=lambda: _b("AFFORDABILITY_FILTER_ENABLED", True))
    # Dec28 scan bots. SCAN_BOTS bots share the top SCAN_UNIVERSE coins with no
    # overlap; each nominates its best signal per bar and at most SCAN_PICKS_PER_BAR
    # go to the LLM. SCAN_BOTS=0 restores the single SCAN_TOP_N list.
    scan_bots: int = field(default_factory=lambda: _i("SCAN_BOTS", 5))
    scan_universe: int = field(default_factory=lambda: _i("SCAN_UNIVERSE", 100))
    scan_picks_per_bar: int = field(default_factory=lambda: _i("SCAN_PICKS_PER_BAR", 3))
    scan_collect_sec: float = field(default_factory=lambda: _f("SCAN_COLLECT_SEC", 8))
    scan_pick_max_age_sec: float = field(default_factory=lambda: _f("SCAN_PICK_MAX_AGE_SEC", 240))
    rescan_hours: float = field(default_factory=lambda: _f("RESCAN_HOURS", 1))

    # --- Timeframe ------------------------------------------------------------
    timeframe_min: int = field(default_factory=lambda: _i("TIMEFRAME_MIN", 15))  # must be a multiple of 5
    htf_min: int = field(default_factory=lambda: _i("HTF_MIN", 60))              # trend filter timeframe
    history_bars: int = field(default_factory=lambda: _i("HISTORY_BARS", 400))

    # --- Strategy ---------------------------------------------------------------
    ema_fast: int = 20
    ema_slow: int = 50
    rsi_len: int = 14
    atr_len: int = 14
    vol_sma_len: int = 20
    rsi_long_min: float = field(default_factory=lambda: _f("RSI_LONG_MIN", 45))
    rsi_long_max: float = field(default_factory=lambda: _f("RSI_LONG_MAX", 65))
    rsi_short_min: float = field(default_factory=lambda: _f("RSI_SHORT_MIN", 35))
    rsi_short_max: float = field(default_factory=lambda: _f("RSI_SHORT_MAX", 55))
    vol_mult: float = field(default_factory=lambda: _f("VOLUME_MULT", 1.2))
    pullback_atr: float = field(default_factory=lambda: _f("PULLBACK_ATR", 0.25))
    atr_pct_min: float = field(default_factory=lambda: _f("ATR_PCT_MIN", 0.15))
    atr_pct_max: float = field(default_factory=lambda: _f("ATR_PCT_MAX", 3.0))

    # --- Risk -------------------------------------------------------------------
    risk_per_trade_pct: float = field(default_factory=lambda: _f("MAX_RISK_PER_TRADE_PCT", 1.0))
    max_daily_drawdown_pct: float = field(default_factory=lambda: _f("MAX_DAILY_DRAWDOWN_PCT", 3.0))
    max_open_positions: int = field(default_factory=lambda: _i("MAX_OPEN_POSITIONS", 3))
    max_total_risk_pct: float = field(default_factory=lambda: _f("MAX_TOTAL_RISK_PCT", 3.0))
    leverage: int = field(default_factory=lambda: _i("DEFAULT_LEVERAGE", 5))
    maint_margin_pct: float = field(default_factory=lambda: _f("MAINT_MARGIN_PCT", 0.5))
    liq_buffer_mult: float = field(default_factory=lambda: _f("LIQ_BUFFER_MULT", 1.5))  # liq must sit this many stop-distances away
    max_slippage_pct: float = field(default_factory=lambda: _f("MAX_SLIPPAGE_PCT", 0.05))
    halt_flatten: bool = field(default_factory=lambda: _b("HALT_FLATTEN_POSITIONS", True))

    # Adaptive re-entry guard: after a symbol stops without ever getting positive,
    # require progressively stronger confirmation before taking the same side again.
    # 1 failed entry -> 5/7 quality checks, 2 -> 6/7, 3+ -> 7/7 by default.
    reentry_guard_enabled: bool = field(default_factory=lambda: _b("REENTRY_GUARD_ENABLED", True))
    reentry_guard_base_checks: int = field(default_factory=lambda: _i("REENTRY_GUARD_BASE_CHECKS", 5))
    reentry_guard_max_checks: int = field(default_factory=lambda: _i("REENTRY_GUARD_MAX_CHECKS", 7))
    reentry_guard_require_volume_after: int = field(default_factory=lambda: _i("REENTRY_GUARD_REQUIRE_VOLUME_AFTER", 2))

    # Sept29 Direction Health / Regime Guard. This is portfolio-wide and looks for
    # clusters of immediate same-direction failures across different symbols. It
    # does not permanently ban a side: a fresh setup can clear the guard when both
    # directional quality and volume/depth confirmation recover strongly.
    regime_guard_enabled: bool = field(default_factory=lambda: _b("REGIME_GUARD_ENABLED", True))
    regime_guard_window_min: int = field(default_factory=lambda: _i("REGIME_GUARD_WINDOW_MIN", 90))
    regime_guard_sample_size: int = field(default_factory=lambda: _i("REGIME_GUARD_SAMPLE_SIZE", 4))
    regime_guard_failures: int = field(default_factory=lambda: _i("REGIME_GUARD_FAILURES", 3))
    regime_guard_recovery_checks: int = field(default_factory=lambda: _i("REGIME_GUARD_RECOVERY_CHECKS", 6))
    regime_guard_recovery_confirm_score: int = field(default_factory=lambda: _i("REGIME_GUARD_RECOVERY_CONFIRM_SCORE", 2))

    # Correlation protection: XAU/PAXG/XAUT are treated as one GOLD exposure bucket
    # so a single gold move cannot consume multiple full-risk slots at once.
    correlation_guard_enabled: bool = field(default_factory=lambda: _b("CORRELATION_GUARD_ENABLED", True))

    # --- Oct26V3 Account Guard ---------------------------------------------------
    # The layer between per-trade protection and the 24h drawdown breaker: the
    # ACCOUNT CONTEXT. Calibrated on the Oct 20 + Oct 26 export, where both losing
    # days ran the same script - one early winner, then four consecutive losses
    # across DIFFERENT pairs and DIFFERENT sides within a few hours, a BNB re-entry
    # 49 minutes after the same pair had stopped out, and 7 of the last 10 entries
    # dying as failed_entry_cut. No existing rule fires on that sequence; these do.
    # State is derived from the closed-trades ledger, so restarts change nothing.
    account_guard_enabled: bool = field(default_factory=lambda: _b("ACCOUNT_GUARD_ENABLED", True))
    # N losses in a row (any pair, any side) pause new entries for this many hours,
    # measured from the LAST loss. The pause is the reset: once served, trading
    # resumes even though the derived streak still reads >= N.
    streak_pause_losses: int = field(default_factory=lambda: _i("STREAK_PAUSE_LOSSES", 3))
    streak_pause_hours: float = field(default_factory=lambda: _f("STREAK_PAUSE_HOURS", 4.0))
    # After ANY losing close: no new entry anywhere for this many minutes (the Oct 26
    # BTC entry came 6 minutes after the SOL loss). A newer WIN ends it early, and a
    # SAME-PAIR OPPOSITE-SIDE strategy flip is exempt - a reversal is the freshest
    # information the bot has, not a chase. Systemic rules still apply to flips.
    global_cooldown_min: float = field(default_factory=lambda: _f("GLOBAL_COOLDOWN_MIN", 20.0))
    # After a losing close on a pair, no re-entry on that pair for this many minutes
    # on the SAME side - the Oct 20 BNB re-entry came 49 minutes after BNB stopped
    # out. The opposite side is exempt (strategy flip); see GLOBAL_COOLDOWN_MIN.
    # Nov23: longer pair cooldown after a loss to reduce same-pair chop
    # (XAU had 3 stops inside 1 hour on Nov 19).
    pair_cooldown_min: float = field(default_factory=lambda: _f("PAIR_COOLDOWN_MIN", 120.0))
    # Nov23: after 2 consecutive losses on the SAME pair, extend the pair cooldown.
    pair_cooldown_after_2loss_min: float = field(default_factory=lambda: _f("PAIR_COOLDOWN_AFTER_2LOSS_MIN", 180.0))
    # Nov24: both losses must fall within this many hours of each other to count
    # as "two in a row" for the extended cooldown (0 = no time limit).
    pair_2loss_window_hours: float = field(default_factory=lambda: _f("PAIR_2LOSS_WINDOW_HOURS", 24.0))
    # Fully-closed trades per server-local day. The Oct 20 session paid fees on 7
    # trades in one chop day; winners averaged less than the fee bill.
    max_trades_per_day: int = field(default_factory=lambda: _i("MAX_TRADES_PER_DAY", 6))
    # Strategy health: when HEALTH_WINDOW closed trades contain this share of
    # failed_entry_cut exits, entry quality itself is broken. The pause persists
    # HEALTH_PAUSE_HOURS from first detection (kv-backed, survives restarts), then
    # re-reads the window: still hot re-arms, healthier resumes trading. The
    # persistence is what stops a purely derived window from freezing forever - a
    # paused bot closes no trades, so the window would never slide on its own.
    health_window: int = field(default_factory=lambda: _i("HEALTH_WINDOW", 10))
    health_max_failcut_rate: float = field(default_factory=lambda: _f("HEALTH_MAX_FAILCUT_RATE", 0.5))
    health_pause_hours: float = field(default_factory=lambda: _f("HEALTH_PAUSE_HOURS", 12.0))
    # Profit ratchet: once equity sits this far above the baseline snapshotted on
    # first start, risk per trade is scaled by RATCHET_RISK_MULT (<= 1) until the
    # account falls back under the trigger. Banked profit is the hardest money to
    # rebuild - as the cushion grows, the bot de-risks instead of compounding into
    # the first serious drawdown.
    ratchet_enabled: bool = field(default_factory=lambda: _b("RATCHET_ENABLED", True))
    ratchet_trigger_pct: float = field(default_factory=lambda: _f("RATCHET_TRIGGER_PCT", 50.0))
    ratchet_risk_mult: float = field(default_factory=lambda: _f("RATCHET_RISK_MULT", 0.5))

    # --- AMD + Volume Market Structure Brain -------------------------------------
    # Context layer only: consolidation -> sweep/manipulation -> expansion.
    # It does NOT require a textbook AMD pattern for every trade. A hard veto is
    # used only when strong, volume-backed structure is clearly opposite the signal.
    amd_enabled: bool = field(default_factory=lambda: _b("AMD_ENABLED", True))
    amd_range_bars: int = field(default_factory=lambda: _i("AMD_RANGE_BARS", 12))
    amd_atr_len: int = field(default_factory=lambda: _i("AMD_ATR_LEN", 14))
    amd_max_range_atr: float = field(default_factory=lambda: _f("AMD_MAX_RANGE_ATR", 2.5))
    amd_sweep_lookback: int = field(default_factory=lambda: _i("AMD_SWEEP_LOOKBACK", 4))
    amd_sweep_buffer_atr: float = field(default_factory=lambda: _f("AMD_SWEEP_BUFFER_ATR", 0.08))
    amd_breakout_buffer_atr: float = field(default_factory=lambda: _f("AMD_BREAKOUT_BUFFER_ATR", 0.05))
    amd_volume_sma_len: int = field(default_factory=lambda: _i("AMD_VOLUME_SMA_LEN", 20))
    amd_min_rvol: float = field(default_factory=lambda: _f("AMD_MIN_RVOL", 1.10))
    amd_delta_lookback: int = field(default_factory=lambda: _i("AMD_DELTA_LOOKBACK", 8))
    amd_min_delta_ratio: float = field(default_factory=lambda: _f("AMD_MIN_DELTA_RATIO", 0.12))
    amd_block_strong_opposite: bool = field(default_factory=lambda: _b("AMD_BLOCK_STRONG_OPPOSITE", True))

    # --- Entry Quality Gate -------------------------------------------------------
    # Purpose: reduce "NULL_ENTRY" trades (entry -> never net-positive -> early cut).
    # This gate does NOT demand one perfect indicator. It asks for multiple pieces
    # of immediate directional intent from the same data we already collect.
    entry_quality_enabled: bool = field(default_factory=lambda: _b("ENTRY_QUALITY_ENABLED", True))
    entry_quality_min_score: int = field(default_factory=lambda: _i("ENTRY_QUALITY_MIN_SCORE", 3))
    entry_quality_midrange_min_score: int = field(default_factory=lambda: _i("ENTRY_QUALITY_MIDRANGE_MIN_SCORE", 4))
    entry_quality_min_body_atr: float = field(default_factory=lambda: _f("ENTRY_QUALITY_MIN_BODY_ATR", 0.20))
    entry_quality_require_intent: bool = field(default_factory=lambda: _b("ENTRY_QUALITY_REQUIRE_INTENT", True))

    # --- Volume + live depth confirmation ----------------------------------------
    # This layer runs only after the existing strategy has produced a valid signal.
    # Candle pressure is a close-location proxy, not true aggressor-side volume.
    confirm_enabled: bool = field(default_factory=lambda: _b("CONFIRM_ENABLED", True))
    confirm_min_score: int = field(default_factory=lambda: _i("CONFIRM_MIN_SCORE", 1))
    confirm_volume_sma_len: int = field(default_factory=lambda: _i("CONFIRM_VOLUME_SMA_LEN", 20))
    confirm_min_relative_volume: float = field(default_factory=lambda: _f("CONFIRM_MIN_RELATIVE_VOLUME", 1.05))
    confirm_min_pressure: float = field(default_factory=lambda: _f("CONFIRM_MIN_PRESSURE", 0.10))
    confirm_depth_levels: int = field(default_factory=lambda: _i("CONFIRM_DEPTH_LEVELS", 10))
    confirm_min_depth_imbalance: float = field(default_factory=lambda: _f("CONFIRM_MIN_DEPTH_IMBALANCE", 0.08))
    confirm_block_strong_adverse: bool = field(default_factory=lambda: _b("CONFIRM_BLOCK_STRONG_ADVERSE", True))
    confirm_adverse_relative_volume: float = field(default_factory=lambda: _f("CONFIRM_ADVERSE_RELATIVE_VOLUME", 1.20))
    confirm_adverse_pressure: float = field(default_factory=lambda: _f("CONFIRM_ADVERSE_PRESSURE", 0.35))
    confirm_adverse_depth_imbalance: float = field(default_factory=lambda: _f("CONFIRM_ADVERSE_DEPTH_IMBALANCE", 0.20))
    confirm_fail_open_stale_depth: bool = field(default_factory=lambda: _b("CONFIRM_FAIL_OPEN_STALE_DEPTH", True))

    # --- Exits ------------------------------------------------------------------
    sl_atr_mult: float = field(default_factory=lambda: _f("SL_ATR_MULT", 1.5))
    tp1_r: float = field(default_factory=lambda: _f("TP1_R", 1.5))
    tp1_fraction: float = field(default_factory=lambda: _f("TP1_CLOSE_FRACTION", 0.5))
    trail_atr_mult: float = field(default_factory=lambda: _f("TRAIL_ATR_MULT", 2.0))

    # --- Costs (fees default to each instrument's live taker fee) ---------------
    taker_fee_pct_override: float = field(default_factory=lambda: _f("TAKER_FEE_PCT", 0.0))
    gst_pct: float = field(default_factory=lambda: _f("GST_PCT", 18.0))
    sim_latency_ms: int = field(default_factory=lambda: _i("SIM_LATENCY_MS", 150))
    funding_hours_utc: list[int] = field(
        default_factory=lambda: [int(h) for h in _s("FUNDING_HOURS_UTC", "0,8,16").split(",")]
    )

    # --- Connectivity -------------------------------------------------------------
    socket_url: str = field(default_factory=lambda: _s("SOCKET_URL", "wss://stream.coindcx.com"))
    api_base: str = "https://api.coindcx.com"
    public_base: str = "https://public.coindcx.com"
    stale_book_sec: float = 3.0

    # --- Dashboard / storage --------------------------------------------------------
    dashboard_host: str = field(default_factory=lambda: _s("DASHBOARD_HOST", "127.0.0.1"))
    # Preferred port; if busy the next free one is used. "auto" = let Windows pick any free port.
    dashboard_port: int = field(default_factory=lambda: 0 if _s("DASHBOARD_PORT", "8000").lower() == "auto"
                                else _i("DASHBOARD_PORT", 8000))
    open_browser: bool = field(default_factory=lambda: _b("OPEN_BROWSER", True))
    db_path: str = field(default_factory=lambda: _s(
        "DB_PATH", str(BASE_DIR / "data" / f"paper_{_s('ACCOUNT_CURRENCY', 'USDT').lower()}.db")))
    log_path: str = field(default_factory=lambda: _s("LOG_PATH", str(BASE_DIR / "bot.log")))

    def validate(self) -> None:
        if self.timeframe_min % 5 != 0:
            raise ValueError("TIMEFRAME_MIN must be a multiple of 5 (built from 5m exchange candles).")
        if self.htf_min % self.timeframe_min != 0:
            raise ValueError("HTF_MIN must be a multiple of TIMEFRAME_MIN.")
        if self.account_currency not in ("USDT", "INR"):
            raise ValueError("ACCOUNT_CURRENCY must be USDT or INR.")
        if self.signal_source not in ("pine", "builtin", "ut"):
            raise ValueError("SIGNAL_SOURCE must be pine, ut or builtin.")
        if self.log_console_level not in ("DEBUG", "INFO", "WARNING", "ERROR"):
            raise ValueError("LOG_CONSOLE_LEVEL must be DEBUG, INFO, WARNING or ERROR.")
        if self.log_dedupe_sec < 0:
            raise ValueError("LOG_DEDUPE_SEC cannot be negative.")
        if self.stop_loss_net <= 0:
            raise ValueError("STOP_LOSS_NET must be greater than 0.")
        if self.stop_loss_net_enabled and self.stop_loss_net <= self.profit_lock_min * 0.5:
            raise ValueError("STOP_LOSS_NET is tiny next to PROFIT_LOCK_MIN; check the units.")
        if self.ut_key_value <= 0:
            raise ValueError("UT_KEY_VALUE must be greater than 0.")
        if self.ut_atr_period < 1:
            raise ValueError("UT_ATR_PERIOD must be at least 1.")
        if not 0 <= self.ut_min_gap_frac < 1:
            raise ValueError("UT_MIN_GAP_FRAC must be between 0 and 1.")
        if not 0 < self.tp1_fraction < 1:
            raise ValueError("TP1_CLOSE_FRACTION must be between 0 and 1.")
        if not 0 <= self.confirm_min_score <= 3:
            raise ValueError("CONFIRM_MIN_SCORE must be between 0 and 3.")
        if not 1 <= self.confirm_depth_levels <= 20:
            raise ValueError("CONFIRM_DEPTH_LEVELS must be between 1 and 20.")
        if self.confirm_volume_sma_len < 5:
            raise ValueError("CONFIRM_VOLUME_SMA_LEN must be at least 5.")
        if self.amd_range_bars < 5 or self.amd_volume_sma_len < 5:
            raise ValueError("AMD range/volume windows must be at least 5 bars.")
        if not 0 <= self.entry_quality_min_score <= 5:
            raise ValueError("ENTRY_QUALITY_MIN_SCORE must be between 0 and 5.")
        if not self.entry_quality_min_score <= self.entry_quality_midrange_min_score <= 5:
            raise ValueError("ENTRY_QUALITY_MIDRANGE_MIN_SCORE must be between ENTRY_QUALITY_MIN_SCORE and 5.")
        if self.entry_quality_min_body_atr < 0:
            raise ValueError("ENTRY_QUALITY_MIN_BODY_ATR cannot be negative.")
        # --- Oct06 NullTradeFix ---
        if self.early_cut_mode not in ("excursion", "net"):
            raise ValueError("EARLY_CUT_MODE must be excursion or net.")
        if not 0 < self.early_cut_r <= 1.0:
            raise ValueError("EARLY_CUT_R must be >0 and <=1 (a fraction of the stop distance).")
        if not 0 <= self.early_proof_r < self.early_cut_r:
            raise ValueError("EARLY_PROOF_R must be >=0 and below EARLY_CUT_R.")
        if self.early_loss_grace_bars < 0:
            raise ValueError("EARLY_LOSS_GRACE_BARS cannot be negative.")
        if self.profit_lock_min_r < 0 or self.profit_lock_gap_r < 0 or self.profit_lock_fee_mult < 0:
            raise ValueError("PROFIT_LOCK_MIN_R / TRAIL_GAP_R / FEE_MULT cannot be negative.")
        if not 0 < self.max_fee_share_of_risk_pct < 100:
            raise ValueError("MAX_FEE_SHARE_OF_RISK_PCT must be between 0 and 100.")
        # --- Astra_Oct_18V11 LLM gate ---
        if self.llm_provider not in ("browser", "off"):
            raise ValueError("LLM_PROVIDER must be browser or off")
        if self.llm_mode not in ("decide", "agree", "veto", "advisory"):
            raise ValueError("LLM_MODE must be decide, agree, veto or advisory")
        if self.llm_levels_mode not in ("clamped", "exact", "local"):
            raise ValueError("LLM_LEVELS_MODE must be clamped, exact or local")
        if not 0 < self.llm_max_target_pct <= 100:
            raise ValueError("LLM_MAX_TARGET_PCT must be within (0, 100].")
        if self.llm_on_failure not in ("skip", "trade"):
            raise ValueError("LLM_ON_FAILURE must be skip or trade.")
        if not 0 <= self.llm_min_confidence <= 1:
            raise ValueError("LLM_MIN_CONFIDENCE must be between 0 and 1.")
        if not 0 <= self.llm_min_confidence_long <= 1:
            raise ValueError("LLM_MIN_CONFIDENCE_LONG must be between 0 and 1.")
        if self.browser_max_prompts < 1:
            raise ValueError("BROWSER_MAX_PROMPTS must be at least 1.")
        # 0 means "no inner cap - wait while the answer is still coming".
        if self.llm_reply_hard_cap_s and self.llm_reply_hard_cap_s < self.llm_reply_timeout_s:
            raise ValueError("LLM_REPLY_HARD_CAP_S must be 0 (wait indefinitely) or at "
                             "least LLM_REPLY_TIMEOUT_S.")
        inner = self.llm_reply_hard_cap_s or self.llm_reply_timeout_s
        if self.llm_total_timeout_s <= inner:
            raise ValueError("LLM_TOTAL_TIMEOUT_S must be greater than the inner reply "
                             "budget, otherwise a slow but healthy answer is cut off by "
                             "the outer cap and reported as a timeout.")
        if self.llm_browser_retries < 0:
            raise ValueError("LLM_BROWSER_RETRIES must be 0 or more.")
        if self.llm_retry_min_budget_s < 0:
            raise ValueError("LLM_RETRY_MIN_BUDGET_S must be 0 or more.")
        if self.llm_candles < 1:
            raise ValueError("LLM_CANDLES must be at least 1.")
        if self.llm_htf_multiple < 2:
            raise ValueError("LLM_HTF_MULTIPLE must be at least 2 (a higher timeframe "
                             "has to be higher than the signal timeframe).")
        if self.llm_swing_lookback < 5:
            raise ValueError("LLM_SWING_LOOKBACK must be at least 5 bars.")
        if not 0 <= self.llm_default_confidence <= 1:
            raise ValueError("LLM_DEFAULT_CONFIDENCE must be between 0 and 1.")
        # --- Astra_CNov10 LLM trade plan ---
        if self.llm_sizing not in ("record", "apply", "off"):
            raise ValueError("LLM_SIZING must be record, apply or off.")
        if not 0 < self.llm_size_min_mult <= 1 <= self.llm_size_max_mult <= 5:
            raise ValueError("Need 0 < LLM_SIZE_MIN_MULT <= 1 <= LLM_SIZE_MAX_MULT <= 5.")
        if self.protection_ref_wallet < 0:
            raise ValueError("PROTECTION_REF_WALLET cannot be negative (0 = no scaling).")
        if self.llm_max_leverage < 1:
            raise ValueError("LLM_MAX_LEVERAGE must be at least 1.")
        if self.breakeven_step_enabled:
            if self.breakeven_trigger_net <= 0:
                raise ValueError("BREAKEVEN_TRIGGER_NET must be positive.")
            if self.breakeven_lock_net >= self.breakeven_trigger_net:
                raise ValueError("BREAKEVEN_LOCK_NET must be below BREAKEVEN_TRIGGER_NET, "
                                 "or the step would exit on the tick it arms.")
            if self.breakeven_lock_net <= -abs(self.stop_loss_net):
                raise ValueError("BREAKEVEN_LOCK_NET must be above -STOP_LOSS_NET.")
        if self.llm_plan_protections not in ("lock", "safety", "all", "none"):
            raise ValueError("LLM_PLAN_PROTECTIONS must be lock, safety, all or none.")
        if not 0 < self.llm_plan_partial_min_pct <= self.llm_plan_partial_max_pct < 100:
            raise ValueError("LLM_PLAN_PARTIAL_MIN_PCT / MAX_PCT must satisfy "
                             "0 < min <= max < 100.")
        if not (self.llm_plan_partial_min_pct <= self.llm_plan_default_partial_pct
                <= self.llm_plan_partial_max_pct):
            raise ValueError("LLM_PLAN_DEFAULT_PARTIAL_PCT must sit between "
                             "LLM_PLAN_PARTIAL_MIN_PCT and LLM_PLAN_PARTIAL_MAX_PCT.")
        if not 0 < self.llm_plan_trail_atr_min <= self.llm_plan_trail_atr_max:
            raise ValueError("LLM_PLAN_TRAIL_ATR_MIN / MAX must satisfy 0 < min <= max.")
        if self.llm_plan_max_hold_bars < 0:
            raise ValueError("LLM_PLAN_MAX_HOLD_BARS cannot be negative.")
        if self.llm_monitor_every_bars < 1:
            raise ValueError("LLM_MONITOR_EVERY_BARS must be at least 1.")
        if self.llm_monitor_adverse_r < 0:
            raise ValueError("LLM_MONITOR_ADVERSE_R cannot be negative.")
        if self.llm_monitor_min_sec < 0:
            raise ValueError("LLM_MONITOR_MIN_SEC cannot be negative.")
        if self.dynamic_structure_min_r < 0:
            raise ValueError("DYNAMIC_STRUCTURE_MIN_R cannot be negative.")
        if self.dynamic_structure_lookback < 3:
            raise ValueError("DYNAMIC_STRUCTURE_LOOKBACK must be at least 3.")
        # --- Astra_Oct_30V1 ---
        if self.profit_lock_arm_buffer < 0:
            raise ValueError("PROFIT_LOCK_ARM_BUFFER cannot be negative.")
        if self.protection_dollar_mode and self.profit_lock_enabled:
            # The buffer is what stops the lock arming at the current price. Larger
            # than the gap and the lock would arm already underwater relative to the
            # trail, which is a confusing way to describe the same level twice.
            if self.profit_lock_arm_buffer > self.profit_lock_gap:
                raise ValueError("PROFIT_LOCK_ARM_BUFFER must not exceed "
                                 "PROFIT_LOCK_TRAIL_GAP.")
        # The early cut only means anything if it fires BEFORE the hard dollar stop.
        # Set to the same number (the Oct18 default was 3.0 for both) it is dead
        # code: check_tick evaluates the dollar stop first, so the guard never runs.
        if (self.early_loss_guard_enabled and self.protection_dollar_mode
                and self.stop_loss_net_enabled
                and abs(self.early_loss_cut_net) >= abs(self.stop_loss_net)):
            raise ValueError(
                f"EARLY_LOSS_CUT_NET ({self.early_loss_cut_net:g}) must be smaller than "
                f"STOP_LOSS_NET ({self.stop_loss_net:g}), otherwise the hard dollar stop "
                f"always fires first and the early loss guard never runs at all. "
                f"Set EARLY_LOSS_GUARD_ENABLED=false to turn the guard off on purpose.")
        if self.early_proof_net < 0:
            raise ValueError("EARLY_PROOF_NET cannot be negative.")
        if not 0 <= self.scan_bots <= 10:
            raise ValueError("SCAN_BOTS must be between 0 and 10.")
        if self.scan_bots and (self.scan_universe < self.scan_bots or self.scan_picks_per_bar < 1):
            raise ValueError("SCAN_UNIVERSE must be at least SCAN_BOTS, and SCAN_PICKS_PER_BAR at least 1.")
        if self.scan_collect_sec < 0 or self.scan_pick_max_age_sec <= 0 or self.rescan_hours <= 0:
            raise ValueError("SCAN_COLLECT_SEC cannot be negative; SCAN_PICK_MAX_AGE_SEC and "
                             "RESCAN_HOURS must be positive.")
        if self.pending_signal_ttl_bars < 0:
            raise ValueError("PENDING_SIGNAL_TTL_BARS cannot be negative.")
        if self.pending_signals_max < 0:
            raise ValueError("PENDING_SIGNALS_MAX cannot be negative.")
        if self.exit_sweep_sec < 0:
            raise ValueError("EXIT_SWEEP_SEC cannot be negative.")
        if self.max_spread_pct <= 0:
            raise ValueError("MAX_SPREAD_PCT must be positive.")
        # --- Astra_Oct_30V1 account guard ---
        if self.streak_pause_losses < 1:
            raise ValueError("STREAK_PAUSE_LOSSES must be at least 1.")
        if min(self.streak_pause_hours, self.global_cooldown_min,
               self.pair_cooldown_min, self.health_pause_hours) < 0:
            raise ValueError("Account-guard pauses and cooldowns cannot be negative.")
        if self.pair_cooldown_after_2loss_min < 0 or self.pair_2loss_window_hours < 0:
            raise ValueError("PAIR_COOLDOWN_AFTER_2LOSS_MIN and PAIR_2LOSS_WINDOW_HOURS "
                             "cannot be negative.")
        if self.max_trades_per_day < 1:
            raise ValueError("MAX_TRADES_PER_DAY must be at least 1.")
        if self.health_window < 2:
            raise ValueError("HEALTH_WINDOW must be at least 2.")
        if not 0 < self.health_max_failcut_rate <= 1:
            raise ValueError("HEALTH_MAX_FAILCUT_RATE must be between 0 and 1.")
        if not 0 < self.ratchet_risk_mult <= 1:
            raise ValueError("RATCHET_RISK_MULT must be between 0 and 1 - the "
                             "ratchet only ever reduces risk, never sizes up.")
        if self.ratchet_trigger_pct <= 0:
            raise ValueError("RATCHET_TRIGGER_PCT must be positive.")
        if self.min_book_depth_usdt < 0:
            raise ValueError("MIN_BOOK_DEPTH_USDT cannot be negative.")

    @property
    def early_grace_sec(self) -> float:
        """Effective grace period: the larger of the raw seconds and whole bars."""
        return max(float(self.early_loss_grace_sec),
                   self.early_loss_grace_bars * self.timeframe_min * 60.0)


settings = Settings()
