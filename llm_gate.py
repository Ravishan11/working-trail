"""
LLM entry gate - Astra_Nov17

Flow:
    local signal (pine / ut / builtin)
        -> market snapshot
        -> prompt
        -> chat UI in a real browser (ChatGPT by default)
        -> reply
        -> decision used to place (or skip) the order
        -> trade_manager owns the trade from there - in decide mode with
           LLM_TRADE_PLAN on (Astra_CNov10), by the PLAN the model sent:
           stop, target, partial take-profit, breakeven, ATR trail, time stop
           (see resolve_plan below and trade_manager._llm_exit_checks)

Two modes, chosen by LLM_MODE:

  decide (new in Oct_27V4, default)
      The prompt is DIRECTION-NEUTRAL. The local signal only decides WHEN to
      ask; the model picks the side itself and replies BUY / SELL / HOLD
      together with the stop_loss and target prices it would use. It may
      answer the opposite side of the signal that triggered the question.
      Its levels pass through the same local guardrails as everything else
      (resolve_levels below); failures still resolve to HOLD.

  agree / veto / advisory (the Oct_26V3 confirmation gate, unchanged)
      The model reviews the bot's own signal. It supplies DIRECTION and
      TIMING only; stop distance, target, size, leverage, fee floor,
      slippage and every risk cap stay local and are never shown to, nor
      negotiable by, the model.

Any failure - no composer, prompt not submitted, no reply, unparsable reply -
resolves to HOLD, which skips the entry. The bot never trades on a guess.

Browser session rules (Astra_Nov17):
  * persistent profile (data/browser_profile) keeps the login between runs
  * after every reply is received, the next prompt forces a page refresh
    (new chat / re-navigate) so the composer starts clean and previous
    conversation context cannot leak into the next independent signal
  * at most BROWSER_MAX_PROMPTS prompts per session, then a clean recycle
  * first run: keep BROWSER_HEADLESS=false and log in once by hand
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from config import settings as S
import risk_manager as rm
import pine_strategy as pine

log = logging.getLogger("llm")

VALID_ACTIONS = ("BUY", "SELL", "HOLD")

# Oct_26V2. The veto thresholds from the prompt, named once. build_prompt() renders
# them into the text and local_vetoes() compares against the same numbers, so the
# wording the model reads and the arithmetic the bot checks can never drift apart.
VETO_BAR_RANGE_ATR = 2.0        # the move already happened on the signal bar
VETO_EXTENSION_ATR = 1.5        # already extended this far from EMA20 in-trade direction
VETO_RVOL = 3.0                 # volume spike ...
VETO_RVOL_BAR_RANGE_ATR = 1.5   # ... on a wide bar: exhaustion as often as continuation
VETO_ROOM_ATR = 0.5             # entry sits right on recent structure


class ReplyTimeout(Exception):
    """The model did not finish answering in time.

    A distinct class on purpose: Python 3.11+ makes TimeoutError and
    asyncio.TimeoutError the same object, so raising a plain TimeoutError here
    would be caught by the handler for the OUTER cap and reported with the
    wrong number - which is exactly how a 90s reply wait got logged as
    "timed out after 180s".
    """


class SubmitFailed(Exception):
    """The prompt reached the box but no send path worked."""


# ---------------------------------------------------------------- decision
@dataclass
class Decision:
    action: str = "HOLD"
    confidence: float = 0.0
    reason: str = ""
    raw: str = ""
    latency_s: float = 0.0
    error: str = ""
    # Oct_27V4, decide mode: the model's own levels, as ABSOLUTE prices.
    # 0.0 = not provided / not valid. They are advisory numbers from a chat
    # model - every consumer must pass them through resolve_levels() before
    # they come anywhere near sizing or an order.
    stop: float = 0.0
    target: float = 0.0
    # Astra_CNov10, the rest of the trade plan. 0 = not provided. Prices are
    # ABSOLUTE like stop/target; resolve_plan() turns them into distances and
    # drops any that do not fit between entry and target.
    partial_tp: float = 0.0
    partial_pct: float = 0.0
    breakeven_at: float = 0.0
    trail_atr: float = 0.0
    max_hold_bars: int = 0
    # Nov25 sizing suggestion (0 = not given). size_mult is x normal risk; the bot
    # clamps it and, under LLM_SIZING=record, only logs what it would have meant.
    size_mult: float = 0.0
    leverage: float = 0.0
    margin: float = 0.0            # Nov25: USDT of wallet margin (preferred over size_mult)

    @property
    def side(self) -> int:
        return {"BUY": 1, "SELL": -1}.get(self.action, 0)

    @property
    def has_levels(self) -> bool:
        return self.stop > 0 and self.target > 0

    def to_dict(self) -> dict:
        out = {"action": self.action, "confidence": round(self.confidence, 2),
               "reason": self.reason[:200], "latency_s": round(self.latency_s, 1),
               "error": self.error[:200]}
        if self.stop > 0:
            out["stop_loss"] = self.stop
        if self.target > 0:
            out["target"] = self.target
        for k in ("partial_tp", "partial_pct", "breakeven_at", "trail_atr", "max_hold_bars",
                  "size_mult", "leverage", "margin"):
            v = getattr(self, k)
            if v:
                out[k] = v
        return out

    def plan(self, ref: float) -> dict:
        """The levels dict the engine carries from the gate to _open."""
        return {"stop": self.stop, "target": self.target, "ref": ref or 0.0,
                "partial_tp": self.partial_tp, "partial_pct": self.partial_pct,
                "breakeven_at": self.breakeven_at, "trail_atr": self.trail_atr,
                "max_hold_bars": self.max_hold_bars,
                "size_mult": self.size_mult, "leverage": self.leverage, "margin": self.margin,
                "confidence": self.confidence}


@dataclass
class MonitorDecision:
    """LLM live-monitor reply for an already-open position (Nov25_fix)."""
    action: str = "HOLD"          # HOLD | TIGHTEN_STOP | MOVE_TARGET | PARTIAL | EXIT
    confidence: float = 0.0
    reason: str = ""
    new_stop: float = 0.0
    new_target: float = 0.0
    partial_pct: float = 0.0
    raw: str = ""
    latency_s: float = 0.0
    error: str = ""

    def to_dict(self) -> dict:
        out = {"action": self.action, "confidence": round(self.confidence, 2),
               "reason": self.reason[:200], "latency_s": round(self.latency_s, 1)}
        if self.new_stop > 0:
            out["new_stop"] = self.new_stop
        if self.new_target > 0:
            out["new_target"] = self.new_target
        if self.partial_pct > 0:
            out["partial_pct"] = self.partial_pct
        if self.error:
            out["error"] = self.error[:200]
        return out


# ---------------------------------------------------------------- prompting
def _allowed_actions(side_label: str) -> str:
    """Which verbs the reply may use, given the mode the gate is running in.

    In agree mode the engine trades only on an exact match and treats every
    other answer as a skip, so offering the opposite side is offering an option
    that cannot change the outcome - it only adds a way to answer wrongly.
    veto and advisory modes DO read the opposite side, so there it stays.
    """
    other = "SELL" if side_label == "BUY" else "BUY"
    if S.llm_mode == "agree":
        return f"{side_label}|HOLD"
    return f"{side_label}|HOLD|{other}"


def _plan_extras_text() -> str:
    """What the bot adds on top of the model's plan, worded from the live settings
    so the prompt never promises something LLM_PLAN_PROTECTIONS does not do."""
    mode = S.llm_plan_protections
    if mode == "all":
        return (" plus its own loss cap, profit lock and failed-entry cut, which may "
                "close the trade earlier")
    if mode == "lock":
        return (" plus an outer hard loss limit and a profit lock that trails the "
                "stop behind the best open profit, which may close the trade earlier"
                if S.stop_loss_net_enabled else
                " plus a profit lock that trails the stop behind the best open "
                "profit, which may close the trade earlier")
    if mode == "safety" and S.stop_loss_net_enabled:
        return " and nothing else except an outer hard loss limit"
    return " and nothing else"


def build_decide_prompt(pair: str, snap: dict[str, Any]) -> str:
    """Oct_27V4, rewritten for Astra_CNov10. The DIRECTION-NEUTRAL prompt for
    LLM_MODE=decide.

    The model picks the side itself from the snapshot and, with LLM_TRADE_PLAN
    on, writes the whole trade plan the bot will then manage the position by:
    stop, target, and optionally a partial take-profit, a breakeven trigger, an
    ATR trail and a time stop. The prompt states NO direction anywhere; the
    local signal is visible only as ``signal_source``.

    What changed against Oct_27V4, and why:
      * The model is told plainly that its plan IS the exit logic. A model that
        thinks the bot will "fall back to its own levels" quotes careless ones.
      * The guardrails are handed over as numbers (snapshot.limits), so levels
        are built to survive them instead of being clamped after the fact.
      * A short fixed procedure (trend -> location -> trigger -> levels -> R:R)
        replaces loose advice. It makes HOLD the result of a failed step rather
        than a mood, which is what keeps confidence numbers comparable.
      * Every optional field has a defined "not used" value (0), so a reply
        that skips one is still a valid plan.
    The bot still re-checks every number in resolve_plan(); nothing the model
    sends reaches sizing unfiltered.
    """
    plan_on = S.llm_trade_plan
    rules = (
        "You are the direction engine for a crypto futures PAPER trading bot. "
        "You decide whether to BUY, SELL, or HOLD right now, and you write the "
        "trade plan the bot will follow.\n"
        f"Instrument: {pair}. Entry is a market order at about snapshot.price, "
        f"on the {snap.get('timeframe_min', S.timeframe_min)}-minute timeframe.\n"
        "\n"
        "Snapshot guide: candles_ohlcv is the recent bar history (OLDEST first, "
        "NEWEST last); htf is the higher-timeframe trend; entry_metrics carries "
        "bar range, close position, rvol and ATR as a share of price; "
        "swing_high / swing_low are the recent structure; atr is one bar's "
        "normal range; limits holds the bot's hard rails for your levels.\n"
        "\n"
        "Decide in this order. Prefer HOLD when a step clearly fails, but weigh "
        "the overall picture — mixed evidence can still produce a lower-confidence "
        "BUY or SELL:\n"
        "1. Trend: read htf and the EMAs. Prefer trading WITH the higher-timeframe "
        "trend when the evidence is even. Against it needs a clear reversal: a stall "
        "into structure, a wick rejection, a momentum shift on above-median volume.\n"
        "2. Location: avoid buying into swing_high or selling into swing_low with less "
        "than 1 * atr of room, and avoid chasing a bar that already ran more than "
        "2 * atr.\n"
        "3. Trigger: the newest bars should show the move starting, not finishing. "
        "Compressed bars or trend and momentum disagreeing lower confidence but do "
        "not automatically force HOLD.\n"
        "4. Levels: stop_loss goes where the idea is WRONG - for a BUY BELOW the "
        "entry, behind swing_low or 1-2 * atr down; for a SELL the mirror, ABOVE "
        "the entry. target goes at the next structure the move can reach.\n"
        "5. Reward: target at least 1.5x your stop distance when structure allows. "
        "If structure is tight, you may still trade with a smaller target and lower "
        "confidence rather than always HOLD.\n"
        "A mediocre setup can still be taken at reduced confidence; only skip when "
        "the edge is clearly poor.\n"
        "\n"
        "Rails (snapshot.limits): stop distance between min_stop_distance and "
        "max_stop_distance, target distance between min_target_distance and "
        "max_target_distance. Quote all prices as absolute prices, not "
        "percentages. A stop outside the band is clamped; a target outside it "
        "voids your levels.\n"
    )
    if plan_on:
        rules += (
            "\n"
            "Your plan IS the exit logic. Once filled, the bot manages the trade "
            f"by these fields{_plan_extras_text()}, so write them as you mean them:\n"
            "- stop_loss, target: required for BUY or SELL.\n"
            "- partial_tp: price to bank part of the trade early, strictly between "
            "entry and target (0 = none). partial_pct: percent of the position to "
            "close there, 10-90 (0 = bot default 50).\n"
            "- breakeven_at: price at which the stop moves to entry plus fees, "
            "strictly between entry and target and at least 0.5 * atr from entry "
            "(0 = never). Usually at or before partial_tp.\n"
            "- trail_atr: after the partial fills or breakeven is reached, trail "
            "the stop this many ATRs behind the best price, 0.5-5 (0 = no trail; "
            "the trade then runs to stop or target).\n"
            "- max_hold_bars: close at market after this many bars if neither "
            "stop nor target was hit (0 = no time limit).\n"
            "Keep it simple: stop and target alone are a complete plan. Add a step "
            "only when the chart gives a reason for it.\n"
        )
    if S.llm_sizing != "off":
        w = snap.get("wallet") or {}
        eq, free = w.get("equity"), w.get("free_margin")
        normal = (eq or 0) * S.risk_per_trade_pct / 100
        wallet_txt = (f"Wallet now: equity {eq:,.2f} USDT, free margin {free:,.2f} USDT. "
                      if eq else "")
        rules += (
            "\nSizing (your suggestion; the bot enforces its own limits):\n"
            + wallet_txt +
            f"- margin: USDT from the wallet to put on this trade. leverage: whole number "
            f"1-{S.llm_max_leverage}. Position = margin x leverage.\n"
            "- Your loss if stop_loss is hit is about position x stop distance. A normal "
            f"trade loses {S.risk_per_trade_pct:g}% of the wallet"
            + (f" ({normal:,.2f} USDT)" if eq else "")
            + f" at its stop; the bot allows {S.llm_size_min_mult:g}x to "
            f"{S.llm_size_max_mult:g}x that. Size up only for an unusually clean setup, "
            "down when it is marginal. The bot lowers leverage if liquidation would sit "
            "too close to your stop.\n"
        )
    schema = ('{"action":"BUY|SELL|HOLD","confidence":0.0-1.0,'
              '"stop_loss":number,"target":number,')
    if S.llm_sizing != "off":
        schema += '"margin":number,"leverage":integer,'
    if plan_on:
        schema += ('"partial_tp":number,"partial_pct":number,"breakeven_at":number,'
                   '"trail_atr":number,"max_hold_bars":integer,')
    schema += '"reason":"<=120 chars"}'
    zero = ("all numeric plan fields = 0" if plan_on else "stop_loss and target = 0")
    return (
        rules
        + "\n"
        "Reply with ONE line of minified JSON and NOTHING else. No markdown, no "
        "code fences, no text before or after:\n"
        + schema + "\n"
        f"For HOLD use {zero}. confidence is your confidence in the action "
        "itself: 0.70+ when trend, location and trigger largely agree; "
        "0.50–0.65 when evidence is mixed but still tradable; use HOLD mainly "
        "when the setup is clearly poor. Weak BUY/SELL with moderate confidence "
        "is acceptable.\n"
        "reason: at most 120 characters, plain ASCII, no double quotes, naming "
        "the single clearest fact behind the call.\n"
        "Market snapshot (JSON):\n"
        + json.dumps(snap, separators=(",", ":"), default=str)
    )


def build_prompt(pair: str, side_label: str, snap: dict[str, Any]) -> str:
    """Route to the right prompt for the mode.

    decide  -> build_decide_prompt (direction-neutral, model picks the side)
    else    -> the Oct_20V2/Oct_26V2 reviewer prompt below, unchanged.
    """
    if S.llm_mode == "decide":
        return build_decide_prompt(pair, snap)
    # ---- reviewer prompt (agree / veto / advisory), Oct_20V2 + Oct_26V2 ----
    # It states the direction ONCE and spends the rest of its length on the
    # job: a fixed list of veto conditions, each written against a metric that
    # is actually in the snapshot, each with a number attached. Checks 1-5
    # carry the same numbers the bot enforces locally in local_vetoes() (one
    # source of truth - the VETO_* constants). Check 6 judges the signal bar
    # itself via close_pos_in_bar, since the snapshot's NEWEST bar IS the
    # signal bar. Nothing about size, stop or leverage is mentioned.
    direction = "long" if side_label == "BUY" else "short"
    actions = _allowed_actions(side_label)
    # Check 6, direction-aware. For a long, a signal bar that closed in the bottom
    # of its own range (or left the wick against the trade) is a late entry into a
    # move that already faded; for a short, the mirror.
    if side_label == "BUY":
        check6 = ("6. The signal bar itself reads as exhaustion rather than "
                  "continuation: it closed in the bottom 40% of its own range "
                  "(close_pos_in_bar < 0.4) or left a long upper wick into the "
                  "close, or the one or two bars before it already rolled over "
                  "into it. The signal bar is the NEWEST (last) candle in "
                  "candles_ohlcv.\n")
    else:
        check6 = ("6. The signal bar itself reads as exhaustion rather than "
                  "continuation: it closed in the top 40% of its own range "
                  "(close_pos_in_bar > 0.6) or left a long lower wick into the "
                  "close, or the one or two bars before it already rolled over "
                  "into it. The signal bar is the NEWEST (last) candle in "
                  "candles_ohlcv.\n")
    return (
        "You review entry signals for a crypto futures PAPER trading bot. "
        "You do not generate signals and you do not pick direction.\n"
        f"Instrument: {pair}. The bot wants to go {direction.upper()} now.\n"
        "Your only job: decide whether this entry is being taken at a BAD moment "
        "- too late, too extended, into exhaustion, or against the larger trend.\n"
        "\n"
        "Apply these checks against entry_metrics and htf in the snapshot. "
        "If ANY of them fires, answer HOLD:\n"
        f"1. last_bar_range_atr > {VETO_BAR_RANGE_ATR:g} - the move already happened "
        "on the signal bar.\n"
        f"2. extension_atr > {VETO_EXTENSION_ATR:g} - price has already run this far "
        "from EMA20 in the direction of the trade, so the entry is chasing.\n"
        f"3. rvol > {VETO_RVOL:g} AND last_bar_range_atr > {VETO_RVOL_BAR_RANGE_ATR:g} "
        "- volume spike on a wide bar, which is as often exhaustion as continuation.\n"
        f"4. room_to_swing_atr < {VETO_ROOM_ATR:g} - the entry sits right on recent "
        "structure with nowhere to go before it.\n"
        "5. htf.aligned_with_signal is false - the trade is against the higher "
        "timeframe trend.\n"
        + check6 +
        "\n"
        "Scale: atr is one bar's normal range on this timeframe. Any price gap "
        "smaller than 0.5 * atr is noise - do not read direction into it, and do "
        "not let it fire check 6.\n"
        "\n"
        f"If NO check fires, answer {side_label}. If a metric you need is missing, "
        "treat that check as not fired rather than guessing. When genuinely "
        "unsure you may still answer {side_label} at lower confidence rather than "
        "always defaulting to HOLD.\n"
        "\n"
        "Reply with ONE line of minified JSON and NOTHING else. No markdown, no "
        "code fences, no text before or after:\n"
        f'{{"action":"{actions}","confidence":0.0-1.0,"reason":"<=120 chars"}}\n'
        "confidence is your confidence in the action you are returning, not in the "
        f"{direction}. Use 0.70+ when no check fires and the higher timeframe agrees, "
        "0.50–0.65 when evidence is mixed but still acceptable. Weak agreement at "
        "moderate confidence is allowed; reserve HOLD mainly for clear vetoes.\n"
        "reason: at most 120 characters, plain ASCII, no double quotes, name the "
        "check that fired or the clearest supporting fact. A word count is "
        "something you have to estimate; a character cap is something the text "
        "either fits or does not.\n"
        "Do not mention position size, leverage or stop levels - the bot sets those "
        "locally and ignores any suggestion.\n"
        "Market snapshot (JSON):\n"
        + json.dumps(snap, separators=(",", ":"), default=str)
    )


def local_vetoes(snap: dict[str, Any]) -> dict[str, str]:
    """Oct_26V2. The five deterministic veto checks, evaluated HERE instead of
    trusting the model to do arithmetic.

    The prompt already promises that ANY of these answers HOLD. A chat model
    comparing 2.05 against a 2.0 threshold inside a wall of JSON is the least
    reliable component in that chain, and a near-threshold misread flips a veto
    into an entry. These are also the only checks where every input is a number
    the snapshot already carries - no judgment involved.

    Missing metrics leave the check unfired, exactly as the prompt instructs.
    Returns {check_name: human reason} for whatever fired; empty dict = clean.
    """
    em = (snap or {}).get("entry_metrics") or {}
    htf = (snap or {}).get("htf") or {}
    fired: dict[str, str] = {}

    bar_range = _f(em.get("last_bar_range_atr"))
    if bar_range is not None and bar_range > VETO_BAR_RANGE_ATR:
        fired["bar_range"] = (f"signal bar already ran {bar_range:g} ATR "
                              f"(limit {VETO_BAR_RANGE_ATR:g})")

    extension = _f(em.get("extension_atr"))
    if extension is not None and extension > VETO_EXTENSION_ATR:
        fired["extension"] = (f"extended {extension:g} ATR from EMA20 "
                              f"(limit {VETO_EXTENSION_ATR:g})")

    rvol = _f(em.get("rvol"))
    if (rvol is not None and bar_range is not None
            and rvol > VETO_RVOL and bar_range > VETO_RVOL_BAR_RANGE_ATR):
        fired["rvol_exhaustion"] = (f"rvol {rvol:g} on a {bar_range:g} ATR bar "
                                    "- as often exhaustion as continuation")

    room = _f(em.get("room_to_swing_atr"))
    if room is not None and room < VETO_ROOM_ATR:
        fired["no_room"] = (f"only {room:g} ATR to recent structure "
                            f"(need > {VETO_ROOM_ATR:g})")

    if htf.get("aligned_with_signal") is False:
        fired["htf_against"] = (f"{htf.get('tf_min', '?')}m trend is "
                                f"{htf.get('trend', '?')} - against the signal")
    return fired


def parse_decision(text: str | None, price: float | None = None) -> Decision:
    """Pull a decision out of whatever the model replied with.

    Oct_27V4: also reads the decide-mode level fields (stop_loss / target,
    with the common aliases) and validates their GEOMETRY against ``price``
    when one is supplied - a BUY whose stop sits above the entry is not a
    plan, it is a typo, and the levels are dropped (action kept) rather than
    handed to the engine. The engine decides what to do with missing levels:
    fall back to its own, or skip the trade.
    """
    if not text or not str(text).strip():
        return Decision("HOLD", 0.0, "empty reply")
    text = str(text)
    action = None
    confidence = None
    reason = ""
    stop = 0.0
    target = 0.0
    extras: dict[str, float] = {}

    def _extras_from(data: dict) -> dict[str, float]:
        """Astra_CNov10 plan fields. Missing, null, negative or junk = 0 (not used)."""
        def num(*keys):
            for k in keys:
                v = _f(data.get(k))
                if v is not None and v > 0:
                    return v
            return 0.0
        return {
            "partial_tp": num("partial_tp", "tp1", "partial_target", "take_profit_1"),
            "partial_pct": num("partial_pct", "partial_close_pct", "tp1_pct", "tp1_close_pct"),
            "breakeven_at": num("breakeven_at", "move_sl_to_be_at", "be_at", "breakeven"),
            "trail_atr": num("trail_atr", "trailing_atr", "trail_atr_mult"),
            "max_hold_bars": num("max_hold_bars", "time_stop_bars", "max_bars"),
            "size_mult": num("size_mult", "size", "risk_mult", "position_mult", "size_multiplier"),
            "leverage": num("leverage", "lev", "suggested_leverage"),
            "margin": num("margin", "margin_usdt", "margin_usd", "margin_amount"),
        }

    def _levels_from(data: dict) -> tuple[float, float]:
        def num(*keys):
            for k in keys:
                v = _f(data.get(k))
                if v is not None and v > 0:
                    return v
            return 0.0
        return num("stop_loss", "stoploss", "stop", "sl"), \
            num("target", "take_profit", "target_price", "tp")

    def _geometry_ok(act: str, sl: float, tp: float, px: float) -> bool:
        if act == "BUY":
            return 0 < sl < px < tp
        if act == "SELL":
            return 0 < tp < px < sl
        return False

    # 1) JSON object anywhere in the reply (handles code fences and prose)
    for candidate in re.findall(r"\{[^{}]*\}", text, flags=re.DOTALL):
        try:
            data = json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        raw_action = str(data.get("action", "")).strip().upper()
        if raw_action in ("BUY", "LONG", "SELL", "SHORT", "HOLD"):
            action = {"LONG": "BUY", "SHORT": "SELL"}.get(raw_action, raw_action)
            try:
                confidence = float(data.get("confidence"))
            except (TypeError, ValueError):
                confidence = None
            reason = str(data.get("reason", ""))[:160]
            stop, target = _levels_from(data)
            extras = _extras_from(data)
            break

    # 2) Keyword scan when the model ignored the JSON contract
    if action is None:
        upper = text.upper()
        has_buy = re.search(r"\b(BUY|LONG)\b", upper) is not None
        has_sell = re.search(r"\b(SELL|SHORT)\b", upper) is not None
        has_hold = re.search(r"\bHOLD\b", upper) is not None
        # Oct_26V2. HOLD wins every tie. A prose veto like "I answer HOLD, not
        # BUY" names the other side while rejecting it - BUY and HOLD both
        # appear, and the old order read the BUY. In agree mode the missing
        # confidence usually caught it anyway, but any config where the floor
        # sits at or below the default turned a written HOLD into an entry.
        # The asymmetry the prompt states - skipping a good trade costs nothing -
        # applies to parsing too, so ambiguity resolves to the safe side.
        if has_hold and (has_buy or has_sell):
            action = "HOLD"
        elif has_buy and not has_sell:
            action = "BUY"
        elif has_sell and not has_buy:
            action = "SELL"
        elif has_hold:
            action = "HOLD"
        elif has_buy and has_sell:
            return Decision("HOLD", 0.0, "conflicting BUY and SELL in reply", text[:400])
        else:
            return Decision("HOLD", 0.0, "no parsable action", text[:400])

    # 3) Decide-mode geometry check. Absolute prices that point the wrong way
    #    are worse than none: the engine would size off a nonsense stop.
    if action in ("BUY", "SELL") and price and _f(price) and price > 0 \
            and (stop > 0 or target > 0) \
            and not _geometry_ok(action, stop, target, price):
        stop, target = 0.0, 0.0
        extras = {}          # the plan hangs off stop/target; without them it is noise
        if not reason:
            reason = "levels contradicted the action - dropped"

    if confidence is None:
        # Oct19V1. This used to be hard-coded 0.55, which was also the default
        # LLM_MIN_CONFIDENCE - and the gate tests `confidence < min`, so a reply
        # that never stated a confidence passed a confidence check it had not
        # answered. The default now sits BELOW the threshold on purpose: a reply
        # that ignores the JSON contract should not clear agree mode by accident.
        confidence = S.llm_default_confidence
    confidence = max(0.0, min(1.0, confidence))
    if action == "HOLD":
        extras = {}
    return Decision(action, confidence, reason or "parsed from reply", text[:400],
                    stop=stop, target=target,
                    partial_tp=extras.get("partial_tp", 0.0),
                    partial_pct=extras.get("partial_pct", 0.0),
                    breakeven_at=extras.get("breakeven_at", 0.0),
                    trail_atr=extras.get("trail_atr", 0.0),
                    max_hold_bars=int(round(extras.get("max_hold_bars", 0.0))),
                    size_mult=extras.get("size_mult", 0.0),
                    leverage=extras.get("leverage", 0.0),
                    margin=extras.get("margin", 0.0))


# ---------------------------------------------------------------- the model's levels
def resolve_levels(side: int, ref_price: float, entry_price: float,
                   stop: float, target: float,
                   fee_rate: float = 0.0) -> tuple[str, float, float, str]:
    """Oct_27V4. Guardrails for the decide-mode stop/target, in ONE place.

    Returns (status, stop_dist, target_dist, note) where the distances are in
    price units derived from ``ref_price`` - the snapshot price the model
    quoted its levels against. The caller applies those distances to whatever
    price it actually fills at; the gate's price-drift check bounds how far
    the fill can sit from the reference. ``entry_price`` is used only for the
    percentage guardrails (stop band, target cap, fee floor).

    status:
      "ok"       - the model's levels survived the guardrails; use the distances
      "fallback" - they did not (missing, one-sided, absurd, or fee-floor fail);
                   the caller falls back to the local ATR levels, or skips if
                   LLM_FALLBACK_LEVELS is false
    "skip" never comes back from here: skip-vs-fallback is a config decision,
    not a property of the numbers.

    Modes (S.llm_levels_mode):
      clamped - the model's shape, the bot's rails: stop distance clamped into
                [MIN_STOP_PCT, MAX_STOP_PCT] of entry and widened past the fee
                floor (widening only shrinks size, never risk); target must sit
                on the correct side, within LLM_MAX_TARGET_PCT of entry, and
                clear the fee multiple (pine.reward_ok).
      exact   - only the geometric sanity check (stop and target on their
                correct sides, positive distances). Trust the numbers as sent.
      local   - never called; the engine ignores model levels entirely.
    """
    ref = _f(ref_price) or 0.0
    entry = _f(entry_price) or 0.0
    if side not in (-1, 1) or entry <= 0 or ref <= 0:
        return "fallback", 0.0, 0.0, "no usable price"
    sl = _f(stop) or 0.0
    tp = _f(target) or 0.0
    if sl <= 0 or tp <= 0:
        return "fallback", 0.0, 0.0, "model sent no usable stop/target"

    if S.llm_levels_mode == "exact":
        # Geometry only: stop on the adverse side, target on the favourable
        # side, both as positive distances from the reference price.
        stop_dist = (ref - sl) * side
        target_dist = (tp - ref) * side
        if stop_dist <= 0 or target_dist <= 0:
            return "fallback", 0.0, 0.0, "model levels on the wrong sides"
        return "ok", stop_dist, target_dist, "model levels used as sent"

    # clamped mode (default). Same sided-ness check as exact mode first - a
    # wrong-side level must fall back, not silently flip sign through abs().
    if (ref - sl) * side <= 0 or (tp - ref) * side <= 0:
        return "fallback", 0.0, 0.0, "model levels on the wrong sides"
    stop_dist = (ref - sl) * side
    target_dist = (tp - ref) * side
    min_d = entry * S.min_stop_pct / 100
    max_d = entry * S.max_stop_pct / 100
    if stop_dist < min_d:
        stop_dist = min_d
        note = f"stop clamped up to {S.min_stop_pct:g}% of price"
    elif stop_dist > max_d:
        stop_dist = max_d
        note = f"stop clamped down to {S.max_stop_pct:g}% of price"
    else:
        note = "model stop used"
    if S.fee_aware_stop_enabled and fee_rate > 0:
        floored = rm.apply_fee_floor(entry, stop_dist, fee_rate)
        if floored > stop_dist + 1e-12:
            note = "stop widened past the fee floor"
            stop_dist = floored
    if target_dist <= 0:
        return "fallback", 0.0, 0.0, "target on the wrong side of entry"
    if target_dist > entry * S.llm_max_target_pct / 100:
        return ("fallback", 0.0, 0.0,
                f"target {target_dist / entry * 100:.2f}% away is beyond "
                f"LLM_MAX_TARGET_PCT={S.llm_max_target_pct:g}%")
    if fee_rate > 0:
        ok, reward_pct = pine.reward_ok(entry, entry + side * target_dist, fee_rate)
        if not ok:
            return ("fallback", 0.0, 0.0,
                    f"target only {reward_pct:.2f}% away, under "
                    f"{S.min_reward_fee_mult:g}x round-trip fees")
    return "ok", stop_dist, target_dist, note


@dataclass
class ResolvedPlan:
    """Astra_CNov10. The model's plan after the guardrails, as DISTANCES from the
    price it quoted against. _open applies them to the fill, exactly like the
    stop/target distances from resolve_levels."""
    stop_dist: float
    target_dist: float
    partial_dist: float = 0.0
    partial_frac: float = 0.0
    be_dist: float = 0.0
    trail_atr: float = 0.0
    max_hold_bars: int = 0
    notes: list = field(default_factory=list)

    @property
    def note(self) -> str:
        return "; ".join(n for n in self.notes if n)


def resolve_plan(side: int, ref_price: float, entry_price: float, levels: dict,
                 fee_rate: float = 0.0) -> tuple[str, ResolvedPlan | None, str]:
    """Astra_CNov10. resolve_levels() for the stop/target, plus the optional plan
    steps. Returns (status, plan, note); status is "ok" or "fallback" with the
    same meaning as resolve_levels.

    The stop and target decide whether the plan is usable at all. The optional
    steps never do: one that does not fit is DROPPED with a note and the rest of
    the plan is kept, because a missing breakeven step is a smaller departure
    from what the model asked for than throwing the whole trade away.

      partial_tp    must sit strictly between entry and target and clear the fee
                    multiple on its own (a partial that pays less than its fees
                    is a loss booked as a win). Share clamped to
                    [LLM_PLAN_PARTIAL_MIN_PCT, LLM_PLAN_PARTIAL_MAX_PCT].
      breakeven_at  strictly between entry and target, and far enough from entry
                    that the fee-buffered breakeven stop sits BEHIND price when it
                    moves - otherwise moving it would stop the trade out at once.
      trail_atr     clamped to [LLM_PLAN_TRAIL_ATR_MIN, LLM_PLAN_TRAIL_ATR_MAX].
      max_hold_bars capped at LLM_PLAN_MAX_HOLD_BARS (0 = no cap).
    """
    levels = levels or {}
    status, sd, td, note = resolve_levels(
        side, float(levels.get("ref") or 0.0), entry_price,
        float(levels.get("stop") or 0.0), float(levels.get("target") or 0.0), fee_rate)
    if status != "ok":
        return status, None, note
    plan = ResolvedPlan(stop_dist=sd, target_dist=td, notes=[note])
    ref = _f(levels.get("ref")) or 0.0
    entry = _f(entry_price) or 0.0

    ptp = _f(levels.get("partial_tp")) or 0.0
    if ptp > 0:
        d = (ptp - ref) * side
        if not 0 < d < td:
            plan.notes.append("partial_tp dropped (not between entry and target)")
        elif fee_rate > 0 and not pine.reward_ok(entry, entry + side * d, fee_rate)[0]:
            plan.notes.append("partial_tp dropped (does not clear the fee multiple)")
        else:
            pct = _f(levels.get("partial_pct")) or 0.0
            if pct <= 0:
                pct = S.llm_plan_default_partial_pct
            elif pct <= 1.0:
                pct *= 100                 # the model sent a fraction, not a percent
            clamped = min(max(pct, S.llm_plan_partial_min_pct), S.llm_plan_partial_max_pct)
            if abs(clamped - pct) > 1e-9:
                plan.notes.append(f"partial share clamped to {clamped:g}%")
            plan.partial_dist, plan.partial_frac = d, clamped / 100.0

    be = _f(levels.get("breakeven_at")) or 0.0
    if be > 0:
        d = (be - ref) * side
        be_buf = abs(pine.be_stop(entry, side) - entry) if entry > 0 else 0.0
        if not 0 < d < td:
            plan.notes.append("breakeven_at dropped (not between entry and target)")
        elif d <= 1.5 * be_buf:
            plan.notes.append("breakeven_at dropped (too close to entry to cover fees)")
        else:
            plan.be_dist = d

    trail = _f(levels.get("trail_atr")) or 0.0
    if trail > 0:
        clamped = min(max(trail, S.llm_plan_trail_atr_min), S.llm_plan_trail_atr_max)
        if abs(clamped - trail) > 1e-9:
            plan.notes.append(f"trail clamped to {clamped:g} ATR")
        plan.trail_atr = clamped

    hold = int(round(_f(levels.get("max_hold_bars")) or 0))
    if hold > 0:
        if S.llm_plan_max_hold_bars and hold > S.llm_plan_max_hold_bars:
            plan.notes.append(f"time stop capped at {S.llm_plan_max_hold_bars} bars")
            hold = S.llm_plan_max_hold_bars
        plan.max_hold_bars = hold
    return "ok", plan, plan.note


def plan_limits(price: float, fee_rate: float = 0.0) -> dict:
    """Astra_CNov10. The guardrails resolve_plan applies, as absolute DISTANCES
    from the snapshot price, so the model can quote levels that survive them
    instead of guessing and being clamped. Same settings, one source of truth."""
    px = _f(price) or 0.0
    if px <= 0:
        return {}
    digits = 2 if px >= 100 else 6
    out = {
        "min_stop_distance": round(px * S.min_stop_pct / 100, digits),
        "max_stop_distance": round(px * S.max_stop_pct / 100, digits),
        "max_target_distance": round(px * S.llm_max_target_pct / 100, digits),
    }
    if fee_rate > 0:
        out["min_target_distance"] = round(px * S.min_reward_fee_mult * 2 * fee_rate, digits)
        out["round_trip_fee_pct"] = round(2 * fee_rate * 100, 4)
    if S.llm_plan_max_hold_bars:
        out["max_hold_bars"] = S.llm_plan_max_hold_bars
    return out


# ---------------------------------------------------------------- snapshot
def _f(v, default=None):
    """float() that never raises and never returns a NaN."""
    try:
        x = float(v)
        return x if x == x and x not in (float("inf"), float("-inf")) else default
    except (TypeError, ValueError):
        return default


def _htf_context(df, side: int, digits: int) -> dict | None:
    """Higher-timeframe trend, computed locally from the same candle history.

    Oct_20V2. The gate used to be asked to judge a 15m entry on 90 minutes of
    data, which cannot show whether the signal is with the larger trend or
    against it - the single most useful thing to know about an entry. The bot
    already keeps up to 1500 bars, so this costs one resample and a few tokens.
    """
    try:
        from indicators import resample

        tf = max(1, int(S.timeframe_min * max(2, S.llm_htf_multiple)))
        htf = resample(df[["open", "high", "low", "close", "volume"]], tf)
        if htf is None or len(htf) < 50:
            return None
        closes = htf["close"].astype(float)
        e20 = _f(closes.ewm(span=20, adjust=False).mean().iloc[-1])
        e50 = _f(closes.ewm(span=50, adjust=False).mean().iloc[-1])
        if e20 is None or e50 is None:
            return None
        trend = "up" if e20 > e50 else ("down" if e20 < e50 else "flat")
        out = {"tf_min": tf, "trend": trend,
               "ema20": round(e20, digits), "ema50": round(e50, digits)}
        if side:
            want = "up" if side > 0 else "down"
            out["aligned_with_signal"] = bool(trend == want)
        return out
    except Exception:                                    # noqa: BLE001 - context is best effort
        log.debug("snapshot HTF section failed", exc_info=True)
        return None


def _entry_metrics(df, price: float, atr: float, side: int, digits: int) -> dict:
    """The handful of numbers the veto rules in the prompt are written against.

    Every one of these is DIRECTION-AWARE where direction matters, so the model
    compares a number to a threshold instead of reasoning about which way "above
    the EMA" cuts for a short. That is the difference between a rule it applies
    the same way every time and a rule it re-derives, differently, on each call.
    """
    out: dict[str, Any] = {}
    atr = _f(atr) or 0.0
    price = _f(price) or 0.0
    if atr <= 0 or price <= 0 or df is None or not len(df):
        return out
    sign = 1.0 if side > 0 else (-1.0 if side < 0 else 0.0)
    last = df.iloc[-1]
    hi, lo = _f(last["high"]), _f(last["low"])
    op, cl = _f(last["open"]), _f(last["close"])

    # 1) How big was the bar the signal fired on, relative to normal?
    if hi is not None and lo is not None:
        out["last_bar_range_atr"] = round((hi - lo) / atr, 2)
    # Where in that bar did it close - 1.0 at the high, 0.0 at the low. A short
    # signal closing at the very bottom of a wide bar is the classic late entry.
    if hi is not None and lo is not None and cl is not None and hi > lo:
        out["close_pos_in_bar"] = round((cl - lo) / (hi - lo), 2)
    if op is not None and cl is not None:
        out["last_bar_body_atr"] = round(abs(cl - op) / atr, 2)

    # 2) How far has price already run from the mean, IN THE SIGNAL'S DIRECTION?
    #    Positive = extended the way the trade wants to go = chasing.
    try:
        closes = df["close"].astype(float)
        if len(closes) >= 20:
            e20 = _f(closes.ewm(span=20, adjust=False).mean().iloc[-1])
            if e20 is not None and sign:
                # (price - mean) * sign: positive means price has ALREADY run the way
                # the trade wants to go. Writing it the other way round made a
                # chased short read as a fresh one.
                out["extension_atr"] = round((price - e20) * sign / atr, 2)
    except Exception:                                    # noqa: BLE001
        pass

    # 3) Volume on the signal bar against its own recent median. Median, not
    #    mean: one spike bar in the window drags a mean up and hides the next.
    try:
        vols = df["volume"].astype(float).iloc[-21:-1]
        med = _f(vols.median())
        cur = _f(last["volume"])
        if med and med > 0 and cur is not None:
            out["rvol"] = round(cur / med, 2)
    except Exception:                                    # noqa: BLE001
        pass

    # 4) Room to the nearest structure the trade has to get through. For a short
    #    that is the recent swing low; for a long, the swing high.
    #    Oct_27V4: the raw swing levels ALSO go out on a neutral (side=0)
    #    snapshot - the decide prompt tells the model to anchor its stop behind
    #    that structure, so it needs the numbers even with no signal side.
    try:
        look = max(5, int(S.llm_swing_lookback))
        window = df.iloc[-look:]
        swing_hi, swing_lo = _f(window["high"].max()), _f(window["low"].min())
        if swing_hi is not None and swing_lo is not None:
            out["swing_high"] = round(swing_hi, digits)
            out["swing_low"] = round(swing_lo, digits)
            out["swing_lookback"] = look
            if sign > 0:
                out["room_to_swing_atr"] = round((swing_hi - price) / atr, 2)
            elif sign < 0:
                out["room_to_swing_atr"] = round((price - swing_lo) / atr, 2)
    except Exception:                                    # noqa: BLE001
        pass

    out["atr_pct_of_price"] = round(atr / price * 100, 3)
    return out


def market_snapshot(pair: str, price: float, atr: float, df, book: dict | None,
                    checks: Any = None, source: str = "",
                    side: int = 0) -> dict[str, Any]:
    """Trim the world down to what a model can reason about in one message.

    Oct_20V2 changes what "enough" means. The old snapshot sent six candles and
    the bot's own rule_checks - including ``_dir``, which spelled out the answer
    the bot wanted before the model had read a single price. A reviewer handed
    the verdict up front reviews nothing. What goes out now is the candle
    history, locally computed higher-timeframe trend, and the specific metrics
    the prompt's veto rules are written against. Which way the bot wants to
    trade is stated ONCE, in the prompt, where it belongs.
    """
    def rnd(v, d=6):
        x = _f(v)
        return round(x, d) if x is not None else None

    snap: dict[str, Any] = {
        "symbol": pair,
        "price": rnd(price),
        "time_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "timeframe_min": S.timeframe_min,
        "signal_source": source,
        "atr": rnd(atr, 2),
    }
    try:
        if df is not None and len(df):
            # Compact [open, high, low, close, volume] rows, newest last.
            # The old format spelled out 12 keyed objects at 6 decimals, which
            # buried the question under a wall of digits and gave the model far
            # more to read before it could answer - the single biggest reason
            # replies were slow enough to time out.
            tail = df.tail(max(1, S.llm_candles))
            digits = 2 if (_f(df["close"].iloc[-1]) or 0) >= 100 else 6
            # Say out loud which end is which. Without this the model has to
            # guess the array's direction, and it does not always guess right -
            # a reversed read turns every late entry into an early one.
            snap["candles_note"] = ("[open,high,low,close,volume] per bar, "
                                    "OLDEST first, NEWEST last, all bars CLOSED")
            snap["candles_ohlcv"] = [
                [rnd(r.open, digits), rnd(r.high, digits), rnd(r.low, digits),
                 rnd(r.close, digits), rnd(getattr(r, "volume", 0.0), 1)]
                for r in tail.itertuples()
            ]
            closes = df["close"].astype(float)
            if len(closes) >= 50:
                snap["ema20"] = rnd(closes.ewm(span=20, adjust=False).mean().iloc[-1], digits)
                snap["ema50"] = rnd(closes.ewm(span=50, adjust=False).mean().iloc[-1], digits)
            htf = _htf_context(df, side, digits)
            if htf:
                snap["htf"] = htf
            metrics = _entry_metrics(df, _f(price) or 0.0, _f(atr) or 0.0, side, digits)
            if metrics:
                snap["entry_metrics"] = metrics
    except Exception:                                    # noqa: BLE001 - snapshot is best effort
        log.debug("snapshot candle section failed", exc_info=True)
    # Oct_26V1. The book only goes out when it says something the snapshot does
    # not already say. When the depth feed is quiet, `book` arrives as {"mark":
    # 740.57} next to "price": 740.54 - two names for the same number, costing
    # tokens and inviting the model to treat a 0.03 difference as information.
    # A bid and an ask ARE worth sending, so when they exist the spread is
    # derived here rather than left for the model to subtract.
    if book:
        clean = {k: rnd(v, 2) for k, v in book.items() if _f(v) is not None}
        bid, ask = _f(clean.get("bid")), _f(clean.get("ask"))
        if bid and ask and ask > bid:
            mid = (bid + ask) / 2
            clean["spread"] = round(ask - bid, 6)
            if mid:
                clean["spread_pct"] = round((ask - bid) / mid * 100, 4)
            a = _f(atr)
            if a and a > 0:
                clean["spread_atr"] = round((ask - bid) / a, 3)
            snap["book"] = clean
        elif set(clean) - {"mark"}:
            snap["book"] = clean
    # The bot's own rule output is OFF by default. It is the bot's reasoning,
    # and feeding it back as evidence just asks the model to agree with a
    # conclusion it was handed. LLM_SEND_RULE_CHECKS=true restores it for
    # debugging; ``_dir`` is stripped either way, because that field is
    # literally the answer.
    if checks and S.llm_send_rule_checks:
        try:
            if isinstance(checks, dict):
                snap["rule_checks"] = {k: v for k, v in checks.items()
                                       if not str(k).startswith("_")}
            else:
                snap["rule_checks"] = checks if isinstance(checks, list) else str(checks)[:400]
        except Exception:                                # noqa: BLE001
            pass
    return snap


# ---------------------------------------------------------------- browser
class BrowserChat:
    """
    Playwright automation for chat web apps (ChatGPT, Grok, Claude...).

    Per request:
      1. open / reuse the chat tab (persistent profile keeps the login)
      2. snapshot the thread                       <- baseline
      3. type the prompt as a single line
      4. SUBMIT it and verify the composer emptied
      5. wait for a genuinely NEW assistant message to stop streaming
      6. hand the text back
    """

    COMPOSER_SELECTORS = [
        "#prompt-textarea",                              # chatgpt
        "div#prompt-textarea[contenteditable='true']",
        "textarea[data-testid='tweetTextarea_0']",       # grok on x.com
        "div.ProseMirror[contenteditable='true']",       # grok.com / claude.ai
        "textarea[aria-label*='Ask' i]",
        "textarea[placeholder*='Ask' i]",
        "textarea[placeholder*='Message' i]",
        "div[contenteditable='true'][aria-label*='Message' i]",
        "textarea[data-id]",
        "div[contenteditable='true']",
        "textarea",
    ]
    SEND_SELECTORS = [
        "button[data-testid='send-button']",
        "button[aria-label='Send prompt']",
        "button[aria-label*='Send' i]:not([disabled])",
        "button[aria-label*='Submit' i]:not([disabled])",
        "button[data-testid*='send' i]:not([disabled])",
        "button[type='submit']:not([disabled])",
    ]
    REPLY_SELECTORS = [
        "[data-message-author-role='assistant']",        # chatgpt
        "div[data-testid='message-bubble']",
        "div.message-bubble",                            # grok.com
        "div[class*='response-content']",
        "div.font-claude-response",                      # claude.ai
        ".markdown",
    ]
    STOP_SELECTORS = [
        "button[data-testid='stop-button']",             # chatgpt
        "button[aria-label*='Stop' i]",
        "button[aria-label*='Cancel' i][data-testid*='send' i]",
    ]
    NEW_CHAT_SELECTORS = [
        "[aria-label='New chat']",
        "a[data-testid='create-new-chat']",
        "[data-testid='new-chat-button']",
    ]

    def __init__(self, profile_dir: str, report=None):
        # report(phase, detail, elapsed) - lets the operator watch the gate
        # work instead of staring at a frozen panel for minutes.
        self._report_cb = report
        self.profile_dir = os.path.abspath(profile_dir)
        os.makedirs(self.profile_dir, exist_ok=True)
        self.prompts_this_session = 0
        self.sessions_launched = 0
        self._pw = None
        self._ctx = None

    def _report(self, phase: str, detail: str = "", elapsed: float = 0.0) -> None:
        if self._report_cb is None:
            return
        try:
            self._report_cb(phase, detail, elapsed)
        except Exception:                                # noqa: BLE001 - never break a trade on a UI hook
            pass

    # ---- helpers ----------------------------------------------------
    @staticmethod
    def flatten(text: str) -> str:
        """
        Collapse the prompt onto ONE line.

        Chat composers are contenteditable: a raw newline either inserts a
        soft break or fires a half-finished submit. One line removes both.
        """
        parts = [p.strip() for p in (text or "").splitlines()]
        return " | ".join(p for p in parts if p)

    @staticmethod
    def is_echo(candidate: str, sent: str) -> bool:
        """
        True when the on-screen text is our own prompt bubble.

        Many chat UIs give user and assistant messages the same class, so
        without this the bot reads its own question back - and that question
        contains the words BUY/SELL/HOLD, which would parse as a decision.
        """
        if not candidate or not sent:
            return False
        a = " ".join(candidate.split()).lower()
        b = " ".join(sent.split()).lower()
        if not a:
            return False
        # A short answer can never be an echo of a long prompt; matching it
        # as a substring would throw the real reply away.
        if len(a) >= 40 and a[:80] in b:
            return True
        if len(b) >= 40 and b[:80] in a:
            return True
        return False

    # ---- lifecycle --------------------------------------------------
    async def _ensure(self):
        if self._ctx is not None:
            return self._ctx
        try:
            from playwright.async_api import async_playwright
        except ImportError as exc:
            raise RuntimeError(
                "playwright is not installed - run: pip install playwright "
                "&& python -m playwright install chromium") from exc
        self._pw = await async_playwright().start()
        # Office-laptop mode: use the already-installed Microsoft Edge browser
        # instead of downloading Playwright Chromium (often blocked by corporate
        # proxy/firewall). Set BROWSER_CHANNEL=chrome to use Google Chrome, or
        # BROWSER_CHANNEL=chromium to use the Playwright-managed browser.
        browser_channel = os.getenv("BROWSER_CHANNEL", "msedge").strip().lower()
        launch_options = dict(
            user_data_dir=self.profile_dir,
            headless=S.browser_headless,
            viewport={"width": 1280, "height": 860},
            args=["--disable-blink-features=AutomationControlled", "--no-first-run"],
        )
        try:
            if browser_channel == "chromium":
                self._ctx = await self._pw.chromium.launch_persistent_context(**launch_options)
            else:
                self._ctx = await self._pw.chromium.launch_persistent_context(
                    channel=browser_channel, **launch_options
                )
        except Exception as exc:
            raise RuntimeError(
                f"Could not launch browser channel '{browser_channel}'. "
                "Install/enable Microsoft Edge on this laptop, or set "
                "BROWSER_CHANNEL=chrome if Google Chrome is installed. "
                "For Playwright-managed Chromium set BROWSER_CHANNEL=chromium "
                "and run: python -m playwright install chromium. "
                f"Original error: {exc}"
            ) from exc
        self.sessions_launched += 1
        self.prompts_this_session = 0
        log.info("browser session #%d launched (profile=%s, headless=%s)",
                 self.sessions_launched, self.profile_dir, S.browser_headless)
        return self._ctx

    async def recycle(self) -> None:
        ctx, self._ctx = self._ctx, None
        pw, self._pw = self._pw, None
        for closer in (getattr(ctx, "close", None), getattr(pw, "stop", None)):
            if closer is None:
                continue
            try:
                await closer()
            except Exception:                            # noqa: BLE001
                pass
        self.prompts_this_session = 0

    # ---- page interaction -------------------------------------------
    async def _goto(self, page, force_new_chat: bool) -> None:
        try:
            current = page.url or ""
        except Exception:                                # noqa: BLE001
            current = ""
        host = S.browser_base_url.split("//")[-1].split("/")[0]
        if host and host in current and not force_new_chat:
            return                                       # stay in the thread
        await page.goto(S.browser_base_url, wait_until="domcontentloaded", timeout=45_000)
        await asyncio.sleep(S.browser_page_settle_s)
        if force_new_chat:
            for sel in self.NEW_CHAT_SELECTORS:
                try:
                    await page.click(sel, timeout=2_500)
                    break
                except Exception:                        # noqa: BLE001
                    continue

    async def _composer(self, page):
        """
        Find the prompt box.

        Two passes. The first checks every selector with NO wait, because the
        list is ordered for ChatGPT and a Grok or Claude page would otherwise
        burn the per-selector timeout on each ChatGPT selector before reaching
        its own - seconds of dead time on every single prompt.
        Only if nothing is on the page yet do we wait for it to render.
        """
        for sel in self.COMPOSER_SELECTORS:
            try:
                handle = await page.query_selector(sel)
                if handle and await handle.is_visible() and await handle.is_enabled():
                    return page.locator(sel).first, sel
            except Exception:                            # noqa: BLE001
                continue
        for sel in self.COMPOSER_SELECTORS:
            try:
                loc = page.locator(sel).first
                await loc.wait_for(state="visible", timeout=S.browser_composer_wait_s * 1000)
                if await loc.is_enabled():
                    return loc, sel
            except Exception:                            # noqa: BLE001
                continue
        return None, ""

    async def _text_in(self, loc) -> str:
        try:
            val = await loc.input_value(timeout=1_500)
            if val is not None:
                return val.strip()
        except Exception:                                # noqa: BLE001
            pass
        try:
            return ((await loc.inner_text(timeout=1_500)) or "").strip()
        except Exception:                                # noqa: BLE001
            return ""

    async def _type(self, page, loc, prompt: str) -> bool:
        try:
            await loc.scroll_into_view_if_needed(timeout=3_000)
        except Exception:                                # noqa: BLE001
            pass
        try:
            await loc.click(timeout=5_000)
        except Exception:                                # noqa: BLE001
            try:
                await loc.focus(timeout=3_000)
            except Exception:                            # noqa: BLE001
                return False
        await asyncio.sleep(0.15)
        for clear in (lambda: page.keyboard.press("Control+A"),
                      lambda: page.keyboard.press("Delete")):
            try:
                await clear()
            except Exception:                            # noqa: BLE001
                pass
        try:
            await loc.fill("", timeout=2_000)
        except Exception:                                # noqa: BLE001
            pass
        await asyncio.sleep(0.1)
        try:
            await page.keyboard.insert_text(self.flatten(prompt))
        except Exception:                                # noqa: BLE001
            try:
                await loc.type(self.flatten(prompt), delay=5)
            except Exception:                            # noqa: BLE001
                return False
        await asyncio.sleep(0.4)                         # let the send button enable
        return bool(await self._text_in(loc))

    async def _click_send(self, page) -> bool:
        for sel in self.SEND_SELECTORS:
            try:
                buttons = await page.query_selector_all(sel)
            except Exception:                            # noqa: BLE001
                continue
            for btn in buttons:
                try:
                    if not await btn.is_visible() or await btn.is_disabled():
                        continue
                    await btn.click(timeout=3_000)
                    return True
                except Exception:                        # noqa: BLE001
                    continue
        return False

    async def _cleared(self, loc) -> bool:
        deadline = time.time() + max(S.browser_submit_verify_s, 1.0)
        while time.time() < deadline:
            if not await self._text_in(loc):
                return True
            await asyncio.sleep(0.25)
        return False

    async def _press(self, page, key: str) -> bool:
        await page.keyboard.press(key)
        await asyncio.sleep(0.4)
        return True

    async def _submit(self, page, loc) -> str:
        """
        Actually SEND the prompt. Returns the method that worked, or "".

        Every attempt is verified by checking the composer emptied, so a
        keystroke the page swallowed is never counted as sent. This is what
        stops the prompt sitting in the box forever.
        """
        attempts = (
            ("send button", lambda: self._click_send(page)),
            ("Enter", lambda: self._press(page, "Enter")),
            ("Ctrl+Enter", lambda: self._press(page, "Control+Enter")),
            ("Meta+Enter", lambda: self._press(page, "Meta+Enter")),
        )
        for label, action in attempts:
            try:
                attempted = await action()
            except Exception:                            # noqa: BLE001
                attempted = False
            if not attempted:
                continue
            if await self._cleared(loc):
                return label
            try:
                await loc.click(timeout=2_000)           # refocus and try the next one
            except Exception:                            # noqa: BLE001
                pass
        return ""

    async def _page_text(self, page) -> str:
        """The whole visible page as text. Used by the markup-free fallback."""
        try:
            return (await page.inner_text("body")) or ""
        except Exception:                                # noqa: BLE001
            return ""

    def _new_text(self, now_text: str, before_text: str, sent: str) -> str:
        """
        Whatever appeared on the page since the baseline, minus our own prompt.

        Line-based diff, deliberately crude: it needs to know nothing about
        the site's markup. A chat UI we have no selectors for still answers
        in plain view, and this reads it.
        """
        if not now_text:
            return ""
        before = set(before_text.splitlines())
        flat_sent = " ".join(sent.split()).lower()
        fresh = []
        for line in now_text.splitlines():
            clean = line.strip()
            if not clean or line in before:
                continue
            low = " ".join(clean.split()).lower()
            if low and low in flat_sent:                 # part of our own prompt
                continue
            if self.is_echo(clean, sent):
                continue
            fresh.append(clean)
        # Keep the tail: chrome and sidebars sort above the answer.
        return "\n".join(fresh[-12:]).strip()

    async def _messages(self, page, sent: str) -> list[str]:
        for sel in self.REPLY_SELECTORS:
            try:
                handles = await page.query_selector_all(sel)
            except Exception:                            # noqa: BLE001
                continue
            if not handles:
                continue
            out = []
            # Read a generous tail, NOT a short one. The count of these messages
            # is what tells a new reply apart from the last one, so a window that
            # fills up makes the count stop growing - and when the model answers
            # the same thing twice (HOLD, HOLD), an unchanged count plus unchanged
            # text reads as "nothing arrived" and the real reply is missed.
            # A session is capped at BROWSER_MAX_PROMPTS, so this never truncates
            # in practice; it only guards against a huge pre-existing thread.
            for h in handles[-40:]:
                try:
                    t = await h.inner_text()
                except Exception:                        # noqa: BLE001
                    continue
                if t and t.strip() and not self.is_echo(t, sent):
                    out.append(t.strip())
            if out:
                return out
        return []

    async def _messages_or_text(self, page, sent: str, before_text: str) -> tuple[list[str], str]:
        """
        Read the reply by selector, and fall back to a page-text diff.

        The selector lists cover the chat UIs we know. They do NOT cover every
        surface those products ship: chatgpt.com/uc/... renders a different DOM
        where none of the ChatGPT selectors exist, so a selector-only reader
        finds nothing while the answer sits in plain view on the screen.
        Returns (messages, how) so the caller can report which path worked.
        """
        msgs = await self._messages(page, sent)
        if msgs:
            return msgs, "selector"
        diff = self._new_text(await self._page_text(page), before_text, sent)
        return ([diff] if diff else []), ("text-diff" if diff else "none")

    async def _is_generating(self, page) -> bool:
        """
        True while the chat UI is still producing an answer.

        Chat apps swap their send button for a stop button while streaming.
        Watching for it is far better than a fixed clock: a model that thinks
        for three minutes before typing a word is still clearly working, and
        giving up on it just because no text has appeared yet is what made
        every signal time out while the answer was on its way.
        """
        for sel in self.STOP_SELECTORS:
            try:
                handle = await page.query_selector(sel)
                if handle and await handle.is_visible():
                    return True
            except Exception:                            # noqa: BLE001
                continue
        return False

    async def _await_reply(self, page, sent: str, base_n: int, base_last: str,
                           before_text: str = "") -> tuple[str, str]:
        """
        Wait for a NEW message, then for it to stop streaming.

        Two clocks, not one:
          * llm_reply_timeout_s is the budget for a page showing NO sign of
            working - no new text and no stop button. That is a stuck page.
          * while the UI says it is generating, the budget extends up to
            llm_reply_hard_cap_s. Set that to 0 to wait as long as it takes
            (still bounded by the outer LLM_TOTAL_TIMEOUT_S).

        Returns (reply, how_it_was_read).
        """
        started = time.time()
        need = max(S.browser_settle_polls, 1)
        grace = need + 2                                 # polls allowed after it stops
        last, how, stable, idle_after_gen = "", "none", 0, 0
        while True:
            now = time.time()
            elapsed = now - started
            if S.llm_reply_hard_cap_s > 0 and elapsed >= S.llm_reply_hard_cap_s:
                break

            generating = await self._is_generating(page)
            # ALWAYS read the page before deciding to give up. The UI drops its
            # stop button the moment the answer is complete, so a check that
            # bails on "not generating" without one final read walks away from
            # the reply in the very poll it arrives.
            msgs, path = await self._messages_or_text(page, sent, before_text)
            cur = msgs[-1] if msgs else ""

            self._report(
                "waiting",
                f"{'generating' if generating else 'reading'} "
                f"{elapsed:.0f}s" + (f" ({len(cur)} chars so far)" if cur else ""),
                elapsed,
            )

            if cur and (len(msgs) > base_n or cur != base_last):
                if cur == last:
                    # Text settled. Only call it finished once the UI has also
                    # stopped generating, or a pause mid-stream reads as the end.
                    stable += 1
                    if stable >= need and not generating:
                        return cur, path
                else:
                    stable, last, how = 0, cur, path

            if not generating:
                # Generation has ended. Give the text a few polls to appear or
                # settle, then stop - but never before that final read above.
                idle_after_gen += 1
                if last and idle_after_gen >= grace:
                    return last, how
                if not last and elapsed >= S.llm_reply_timeout_s and idle_after_gen >= grace:
                    break                                # nothing happening at all
            else:
                idle_after_gen = 0

            await asyncio.sleep(0.8)
        return last, how

    async def _diagnose(self, page, sent: str) -> str:
        """
        What was actually on the page when we gave up.

        Without this a capture failure looks identical to a slow model, and
        the only way to tell them apart is to sit and watch the window.
        """
        bits = []
        try:
            bits.append(f"url={page.url[:90]}")
        except Exception:                                # noqa: BLE001
            pass
        matched = []
        for sel in self.REPLY_SELECTORS:
            try:
                n = len(await page.query_selector_all(sel))
            except Exception:                            # noqa: BLE001
                n = -1
            if n:
                matched.append(f"{sel}={n}")
        # Say so explicitly when nothing matched. An absent list reads as "no
        # information"; "NO reply selector matched" names the actual fault -
        # this chat UI is not one the selector lists know.
        bits.append("selectors: " + (", ".join(matched) if matched
                                     else "NO reply selector matched this page"))
        try:
            bits.append(f"generating={await self._is_generating(page)}")
        except Exception:                                # noqa: BLE001
            pass
        msgs = await self._messages(page, sent)
        bits.append(f"non-echo messages={len(msgs)}")
        if msgs:
            bits.append(f"last={msgs[-1][:120]!r}")
        else:
            page_chars = len(await self._page_text(page))
            bits.append(f"page text={page_chars} chars (text-diff fallback found nothing new)")
        return " | ".join(bits)

    # ---- public ------------------------------------------------------
    async def ask(self, prompt: str) -> tuple[str, str]:
        """Send one prompt, return (reply_text, how_it_was_sent_and_read)."""
        started = time.time()
        self._report("opening", "starting the browser session")
        ctx = await self._ensure()
        page = ctx.pages[0] if ctx.pages else await ctx.new_page()
        self._report("opening", f"loading {S.browser_base_url}", time.time() - started)
        # Astra_Nov17: every independent signal starts on a fresh page.
        # After a reply is received the next prompt always refreshes
        # (new chat / re-navigate) so previous conversation context cannot
        # leak and the composer is guaranteed clean. First prompt of a
        # session also navigates. BROWSER_NEW_CHAT_EACH_TIME remains
        # available but is now effectively always-on for reliability.
        force_new = True
        await self._goto(page, force_new_chat=force_new)
        sent = self.flatten(prompt)

        loc, sel = await self._composer(page)
        if loc is None:
            raise RuntimeError("prompt box not found - log in once in the browser window, "
                               "or set BROWSER_PROMPT_SELECTORS for this chat UI")
        log.debug("composer matched %s", sel)

        # Baseline BOTH ways: the selector view and the whole page as text, so
        # the text-diff fallback has something to diff against.
        msgs = await self._messages(page, sent)
        base_n, base_last = len(msgs), (msgs[-1] if msgs else "")
        before_text = await self._page_text(page)

        self._report("typing", f"typing {len(sent)} characters", time.time() - started)
        if not await self._type(page, loc, prompt):
            raise RuntimeError("could not type into the prompt box")
        method = await self._submit(page, loc)
        if not method:
            raise SubmitFailed("prompt typed but not submitted - no send button worked "
                               "and Enter was ignored")
        self.prompts_this_session += 1
        self._report("sent", f"submitted via {method}", time.time() - started)

        reply, how = await self._await_reply(page, sent, base_n, base_last, before_text)
        if not reply:
            waited = time.time() - started
            # Report the time actually waited, not the configured cap. A cap
            # quoted as the elapsed time is how a 90s wait got reported as
            # "240s" and sent debugging after the wrong number.
            raise ReplyTimeout(f"no reply captured after {waited:.0f}s "
                               f"[{await self._diagnose(page, sent)}]")
        self._report("received", f"{len(reply)} chars via {how}", time.time() - started)
        if how == "text-diff":
            log.info("reply read by page-text fallback - no reply selector matched %s; "
                     "consider setting BROWSER_RESPONSE_SELECTORS for this UI", page.url[:60])
        if self.prompts_this_session >= max(S.browser_max_prompts, 1):
            log.info("session prompt cap reached (%d) - recycling browser",
                     S.browser_max_prompts)
            await self.recycle()
        return reply, f"{method}/{how}"

# ---------------------------------------------------------------- Nov25_fix live monitor

def build_monitor_prompt(pair: str, pos_snap: dict[str, Any], market_snap: dict[str, Any]) -> str:
    """Prompt for reviewing an OPEN position. Model may HOLD, tighten stop,
    extend target, take a partial, or EXIT. Stops may only tighten; the bot
    enforces that regardless of what the model returns."""
    return (
        "You are the live trade manager for a crypto futures PAPER trading bot. "
        f"There is an OPEN position on {pair}. Review the position and the market, "
        "then decide ONE action.\n"
        "\n"
        "Allowed actions:\n"
        "- HOLD: leave stop and target alone.\n"
        "- TIGHTEN_STOP: move stop closer to price (reduce risk). Provide new_stop "
        "as an absolute price. The bot will only apply it if it is tighter than the "
        "current stop; never looser.\n"
        "- MOVE_TARGET: move target further in the trade's favour. Provide new_target. "
        "The bot will only apply it if it is further from entry than the current target.\n"
        "- PARTIAL: bank part of the position at market. Provide partial_pct 10-90.\n"
        "- EXIT: close the entire remaining position at market. Use when the thesis "
        "is broken, structure flipped, or further risk is not justified.\n"
        "\n"
        "Rules:\n"
        "1. Prefer HOLD unless the market clearly changed against the plan.\n"
        "2. Do not loosen the stop. Do not move the target closer.\n"
        "3. If price is near the stop and structure broke, EXIT rather than hope.\n"
        "4. If price ran in favour and structure supports it, TIGHTEN_STOP behind "
        "the newest swing or MOVE_TARGET to the next structure level.\n"
        "5. Quote absolute prices, not percentages.\n"
        "\n"
        "Reply with ONLY one JSON object, no markdown, no extra text:\n"
        '{"action":"HOLD|TIGHTEN_STOP|MOVE_TARGET|PARTIAL|EXIT",'
        '"confidence":0.0-1.0,'
        '"new_stop":number or 0,'
        '"new_target":number or 0,'
        '"partial_pct":number or 0,'
        '"reason":"short reason"}\n'
        "\n"
        f"Position snapshot (JSON):\n{json.dumps(pos_snap, separators=(',', ':'))}\n"
        "\n"
        f"Market snapshot (JSON):\n{json.dumps(market_snap, separators=(',', ':'))}\n"
    )


def parse_monitor_decision(text: str | None) -> MonitorDecision:
    """Parse a monitor reply into a MonitorDecision. Fail-soft to HOLD.

    Only a JSON object can act on the trade. Fix3: prose used to be scanned for
    words, so "HOLD. Price is close to the stop" was read as EXIT because it
    contains "close". The resting stop and target still protect the trade on HOLD.
    """
    if not text or not str(text).strip():
        return MonitorDecision("HOLD", 0.0, "empty reply")
    text = str(text)
    try:
        import re
        m = re.search(r"\{[^{}]*\}", text, re.DOTALL)
        if m:
            data = json.loads(m.group(0))
            raw_act = str(data.get("action") or data.get("decision") or "HOLD").upper().strip()
            aliases = {
                "HOLD": "HOLD", "NONE": "HOLD", "WAIT": "HOLD",
                "TIGHTEN_STOP": "TIGHTEN_STOP", "TIGHTEN": "TIGHTEN_STOP",
                "STOP": "TIGHTEN_STOP", "MOVE_STOP": "TIGHTEN_STOP",
                "MOVE_TARGET": "MOVE_TARGET", "TARGET": "MOVE_TARGET", "EXTEND": "MOVE_TARGET",
                "PARTIAL": "PARTIAL", "TP1": "PARTIAL", "TAKE_PARTIAL": "PARTIAL",
                "EXIT": "EXIT", "CLOSE": "EXIT", "FLAT": "EXIT",
            }
            action = aliases.get(raw_act, "HOLD")
            confidence = float(data.get("confidence") or data.get("conf") or 0.0)
            confidence = min(max(confidence, 0.0), 1.0)
            reason = str(data.get("reason") or data.get("why") or "")[:200]
            new_stop = float(data.get("new_stop") or data.get("stop") or data.get("stop_loss") or 0) or 0.0
            new_target = float(data.get("new_target") or data.get("target") or 0) or 0.0
            partial_pct = float(data.get("partial_pct") or data.get("partial") or 0) or 0.0
            return MonitorDecision(action, confidence, reason, new_stop, new_target, partial_pct, raw=text[:800])
    except Exception:                                    # noqa: BLE001
        pass

    return MonitorDecision("HOLD", 0.0, "reply was not valid JSON - holding", raw=text[:800])


def position_snapshot(pos, ltp: float, atr: float = 0.0) -> dict[str, Any]:
    """Compact open-position view for the monitor prompt."""
    import trade_manager as tm
    net = tm.net_profit_at(pos, ltp) if ltp > 0 else 0.0
    risk = abs(pos.entry - (pos.initial_stop or pos.stop)) or 1e-9
    return {
        "side": pos.side_str,
        "entry": round(pos.entry, 8),
        "qty": round(pos.qty, 6),
        "initial_qty": round(pos.initial_qty or pos.qty, 6),
        "stop": round(pos.stop, 8),
        "initial_stop": round(pos.initial_stop or pos.stop, 8),
        "target": round(pos.tp1, 8),
        "peak": round(pos.peak, 8),
        "ltp": round(ltp, 8),
        "net_pnl": round(net, 4),
        "max_pnl": round(pos.max_pnl, 4),
        "min_pnl": round(pos.min_pnl, 4),
        "r_open": round(pos.side * (ltp - pos.entry) / risk, 3),
        "r_peak": round(pos.side * (pos.peak - pos.entry) / risk, 3),
        "partial_done": bool(pos.partial_done),
        "be_done": bool(pos.be_done),
        "lock_active": bool(pos.lock_active),
        "trail_active": bool(pos.trail_active),
        "trail_atr": pos.trail_atr_mult,
        "atr": round(atr or pos.atr or 0.0, 8),
        "bars_held": pos.monitor_bars,
        "monitor_count": pos.monitor_count,
        "plan_note": (pos.plan_note or "")[:120],
        "confidence_at_entry": pos.confidence,
    }


# ---------------------------------------------------------------- gate
class LLMGate:
    """
    The engine's single entry point. One signal in, one Decision out.

    Serialised by a lock: one chat conversation, one question at a time,
    even when several pairs close their bars together.
    """

    def __init__(self, profile_dir: str = "data/browser_profile", on_update=None):
        self.chat = BrowserChat(profile_dir, report=self._on_phase)
        self._lock = asyncio.Lock()
        # Live status, so the dashboard can show "waiting 48s" instead of a
        # panel frozen on the previous answer for minutes at a time.
        self.status: dict[str, Any] = {"phase": "idle", "detail": "", "pair": "",
                                       "signal": "", "elapsed_s": 0.0, "since": time.time()}
        self.on_update = on_update       # called whenever the phase changes
        self._pushed = 0.0
        self.asked = 0
        self.agreed = 0
        self.vetoed = 0
        self.failed = 0
        # Astra_Oct_30V1. Browser sessions relaunched mid-signal and asked again.
        # A rising count with a flat `failed` means the retry is doing its job.
        self.browser_retries = 0
        self.last: dict[str, Any] = {}
        self.history: list[dict] = []

    def _on_phase(self, phase: str, detail: str = "", elapsed: float = 0.0) -> None:
        self.status.update({"phase": phase, "detail": detail,
                            "elapsed_s": round(elapsed, 1), "since": time.time()})
        # Throttle the push: the wait loop ticks every 0.8s and the dashboard
        # does not need that, but it does need to see the seconds moving.
        now = time.time()
        if self.on_update and (now - self._pushed > 1.0 or phase != "waiting"):
            self._pushed = now
            try:
                self.on_update()
            except Exception:                            # noqa: BLE001
                pass

    def set_phase(self, phase: str, detail: str = "", pair: str = "", signal: str = "") -> None:
        if pair:
            self.status["pair"], self.status["signal"] = pair, signal
        self._on_phase(phase, detail)

    def enabled(self) -> bool:
        return S.llm_enabled and S.llm_provider == "browser"

    async def warmup(self) -> bool:
        """Open the browser and load the chat page BEFORE the first signal.

        Launching Chromium, loading the page and checking the login costs ~20s.
        Paying it inside the gate ages the market snapshot that was captured just
        before, and on a cold start it means the first real signal of the session
        is the one that discovers you are not logged in. Doing it at boot puts the
        window on screen while nothing is pending, so the login is done by hand at
        leisure and the first signal lands on a page that is already up.

        Best-effort by design: a failure here is logged and nothing else. The gate
        opens the browser itself if this never ran, so a warm-up failure costs the
        start-up time and changes no behaviour.
        """
        if not self.enabled():
            return False
        async with self._lock:
            started = time.time()
            self.set_phase("opening", "pre-warming the browser session")
            try:
                ctx = await self.chat._ensure()
                page = ctx.pages[0] if ctx.pages else await ctx.new_page()
                await self.chat._goto(page, force_new_chat=False)
                loc, sel = await self.chat._composer(page)
                took = time.time() - started
                if loc is None:
                    self.set_phase("error", "chat page loaded but no prompt box - log in")
                    log.warning("LLM pre-warm: page loaded in %.0fs but the prompt box was not "
                                "found - log in once in the browser window", took)
                    return False
                self.set_phase("idle", f"browser ready in {took:.0f}s")
                log.info("LLM pre-warm: chat page ready in %.0fs (composer %s)", took, sel)
                return True
            except Exception as exc:                     # noqa: BLE001 - never block start-up
                self.set_phase("error", f"pre-warm failed: {type(exc).__name__}")
                log.warning("LLM pre-warm failed (the gate will open the browser on the "
                            "first signal instead): %s", exc)
                return False

    async def decide(self, pair: str, side_label: str, snap: dict) -> Decision:
        prompt = build_prompt(pair, side_label, snap)
        started = time.time()
        queued = len(self._lock._waiters or ()) if hasattr(self._lock, "_waiters") else 0
        if queued:
            log.info("%s %s queued behind %d other signal(s) at the chat",
                     pair, side_label, queued)
            self.set_phase("queued", f"behind {queued} other signal(s)", pair, side_label)
        else:
            self.set_phase("asking", "sending to the chat", pair, side_label)
        async with self._lock:
            # One chat, one question at a time - so several pairs closing their
            # bars together queue up here. By the time a late one is asked, the
            # market it describes may be minutes old, and acting on a stale
            # snapshot is worse than not trading.
            waited = time.time() - started
            if S.llm_max_queue_wait_s > 0 and waited > S.llm_max_queue_wait_s:
                log.warning("%s %s dropped: waited %.0fs in the chat queue (limit %.0fs)",
                            pair, side_label, waited, S.llm_max_queue_wait_s)
                decision = Decision("HOLD", 0.0, "signal went stale in the queue",
                                    error=f"waited {waited:.0f}s behind other signals, "
                                          f"above LLM_MAX_QUEUE_WAIT_S={S.llm_max_queue_wait_s:.0f}s")
                decision.latency_s = waited
                self.asked += 1
                self.failed += 1
                self.last = {"pair": pair, "signal": side_label, "ts": time.time(),
                             "prompt": BrowserChat.flatten(prompt)[:1200],
                             "reply": "", **decision.to_dict()}
                self.history.append(self.last)
                del self.history[:-40]
                return decision
            self.set_phase("asking", "sending to the chat", pair, side_label)
            # Astra_Oct_30V1. A browser-side failure (prompt box not found, could
            # not type, nothing submitted, page gone) says nothing about the
            # market - it is a broken session, and the fix is a fresh one. Recycle
            # and ask again instead of throwing the signal away. Only THIS class
            # of failure retries: a slow model and an exhausted budget are both
            # answered by waiting less, not by relaunching more.
            attempts = max(1, S.llm_browser_retries + 1)
            decision = None
            # What actually broke on the last attempt. The budget check below must
            # REPORT this rather than replace it: "no time left" names the symptom,
            # "no send button worked" names the fault worth fixing.
            last_detail = ""
            for attempt in range(1, attempts + 1):
                # Every attempt shares ONE budget. Without this a retry would
                # silently double LLM_TOTAL_TIMEOUT_S and hand the engine an
                # answer about a bar that closed ten minutes ago.
                budget = S.llm_total_timeout_s - (time.time() - started)
                # The floor guards RETRIES only. The first attempt always runs on
                # whatever budget is left, exactly as it did before: a deployment
                # whose LLM_TOTAL_TIMEOUT_S is below the floor must still ask once.
                floor = S.llm_retry_min_budget_s if attempt > 1 else 0.0
                if budget <= floor:
                    why = (f"{last_detail} - and no time left to retry"
                           if last_detail else "no time left to retry")
                    decision = Decision("HOLD", 0.0, "browser gate failed",
                                        error=f"{why} ({budget:.0f}s remained after "
                                              f"{attempt - 1} attempt(s))"[:400])
                    decision.latency_s = time.time() - started
                    log.warning("%s LLM gate out of budget after %d attempt(s)", pair, attempt - 1)
                    break
                try:
                    reply, method = await asyncio.wait_for(self.chat.ask(prompt), timeout=budget)
                    # Oct_27V4: the snapshot price goes in so the parser can check
                    # the decide-mode stop/target geometry before the engine sees it.
                    decision = parse_decision(reply, price=_f((snap or {}).get("price")))
                    decision.latency_s = time.time() - started
                    levels = (f" SL {decision.stop:g} TP {decision.target:g}"
                              if decision.has_levels else "")
                    log.info("%s %s -> LLM %s conf=%.2f%s in %.0fs (sent via %s)",
                             pair, side_label, decision.action, decision.confidence,
                             levels, decision.latency_s, method)
                    break
                except ReplyTimeout as exc:
                    # The model was asked but did not finish in time. The browser
                    # itself is fine, so it is NOT recycled: relaunching costs ~20s
                    # per signal and throws away a warm, logged-in session for a
                    # problem that had nothing to do with it. Nor is it retried -
                    # asking a slow model the same question twice is just slower.
                    decision = Decision("HOLD", 0.0, "no reply in time", error=str(exc)[:400])
                    decision.latency_s = time.time() - started
                    log.warning("%s LLM reply timeout after %.0fs: %s",
                                pair, decision.latency_s, decision.error)
                    break
                except asyncio.TimeoutError:
                    # The OUTER cap. Distinct from ReplyTimeout above, which is why
                    # ReplyTimeout is its own class: 3.11+ aliases TimeoutError to
                    # asyncio.TimeoutError, so a shared class reports the wrong one.
                    decision = Decision("HOLD", 0.0, "gate exceeded its total budget",
                                        error=f"whole round trip exceeded "
                                              f"{S.llm_total_timeout_s:.0f}s (LLM_TOTAL_TIMEOUT_S)")
                    decision.latency_s = time.time() - started
                    log.warning("%s LLM gate exceeded the outer cap", pair)
                    await self._safe_recycle()
                    break
                except Exception as exc:                 # noqa: BLE001 - never crash a bar
                    detail = last_detail = f"{type(exc).__name__}: {exc}"[:300]
                    # Tear the session down either way. _ensure() relaunches on the
                    # next ask, and prompts_this_session resets to 0, so the retry
                    # starts a brand new chat rather than resuming a broken page.
                    await self._safe_recycle()
                    if attempt < attempts:
                        self.browser_retries += 1
                        log.warning("%s LLM browser failure on attempt %d/%d (%s) - "
                                    "relaunching the browser and asking again",
                                    pair, attempt, attempts, detail)
                        self.set_phase("retrying",
                                       f"browser failed ({detail[:60]}) - reopening",
                                       pair, side_label)
                        continue
                    decision = Decision("HOLD", 0.0, "browser gate failed",
                                        error=f"{detail} (after {attempts} attempt(s))")
                    decision.latency_s = time.time() - started
                    log.warning("%s LLM gate failed: %s", pair, decision.error)
                    break
            if decision is None:                         # defensive: loop never ran
                decision = Decision("HOLD", 0.0, "browser gate failed",
                                    error="gate produced no decision")
                decision.latency_s = time.time() - started

        self.asked += 1
        if decision.error:
            self.failed += 1
        self.set_phase("error" if decision.error else "received",
                       decision.error[:120] if decision.error
                       else f"{decision.action} at {decision.confidence:.2f} "
                            f"in {decision.latency_s:.0f}s",
                       pair, side_label)
        self.last = {"pair": pair, "signal": side_label, "ts": time.time(),
                     "prompt": BrowserChat.flatten(prompt)[:1200],
                     "reply": decision.raw[:1200], **decision.to_dict()}
        self.history.append(self.last)
        del self.history[:-40]
        return decision

    async def _safe_recycle(self) -> None:
        try:
            await self.chat.recycle()
        except Exception:                                # noqa: BLE001
            pass

    def note_outcome(self, agreed: bool) -> None:
        if agreed:
            self.agreed += 1
        else:
            self.vetoed += 1

    def note_local_veto(self, pair: str, signal: str, fired: dict[str, str]) -> None:
        """Oct_26V2. Record a deterministic HOLD that never reached the chat.

        Without this the dashboard's LLM panel shows nothing for a signal that was
        dropped before the prompt, and the veto disappears into the activity log.
        Confidence stays 0.0 on purpose: the field is the MODEL's confidence, and
        no model answered. vetoed counts it, asked does not - asked means prompts
        that actually went to the chat, and this never was one.
        """
        self.vetoed += 1
        decision = Decision("HOLD", 0.0, "local pre-veto: " + "; ".join(fired.values()))
        self.last = {"pair": pair, "signal": signal, "ts": time.time(),
                     "prompt": "(not sent - local pre-veto fired)", "reply": "",
                     **decision.to_dict()}
        self.history.append(self.last)
        del self.history[:-40]
        self.set_phase("received", "local pre-veto - chat not asked", pair, signal)

    async def monitor(self, pair: str, pos_snap: dict, market_snap: dict) -> MonitorDecision:
        """Ask ChatGPT to review an open position. Fail-soft to HOLD on any error."""
        if not self.enabled() or not S.llm_monitor_enabled:
            return MonitorDecision("HOLD", 0.0, "monitor disabled")
        prompt = build_monitor_prompt(pair, pos_snap, market_snap)
        started = time.time()
        self.set_phase("asking", "monitor open position", pair, "MONITOR")
        async with self._lock:
            self.set_phase("asking", "monitor open position", pair, "MONITOR")
            budget = max(30.0, min(S.llm_total_timeout_s, 180.0))
            try:
                reply, method = await asyncio.wait_for(self.chat.ask(prompt), timeout=budget)
                decision = parse_monitor_decision(reply)
                decision.latency_s = time.time() - started
                log.info("%s MONITOR -> %s conf=%.2f in %.0fs (%s) | %s",
                         pair, decision.action, decision.confidence,
                         decision.latency_s, method, (decision.reason or "")[:80])
            except Exception as exc:                     # noqa: BLE001 - never break the trade
                decision = MonitorDecision("HOLD", 0.0, "monitor failed",
                                           error=f"{type(exc).__name__}: {exc}"[:200])
                decision.latency_s = time.time() - started
                log.warning("%s MONITOR failed after %.0fs: %s", pair, decision.latency_s, exc)
                self.failed += 1
            self.asked += 1
            self.last = {"pair": pair, "signal": "MONITOR", "ts": time.time(),
                         "prompt": BrowserChat.flatten(prompt)[:800],
                         "reply": (decision.raw or "")[:800], **decision.to_dict()}
            self.history.append(self.last)
            del self.history[:-40]
            self.set_phase("idle", f"monitor {decision.action}", pair, "MONITOR")
            return decision

    async def close(self) -> None:
        await self._safe_recycle()

    def view(self) -> dict:
        return {
            "enabled": self.enabled(),
            "provider": S.llm_provider,
            "url": S.browser_base_url,
            "mode": S.llm_mode,
            "levels_mode": S.llm_levels_mode,
            "monitor": S.llm_monitor_enabled,
            "asked": self.asked,
            "agreed": self.agreed,
            "vetoed": self.vetoed,
            "failed": self.failed,
            "browser_retries": self.browser_retries,
            "session_prompts": f"{self.chat.prompts_this_session}/{S.browser_max_prompts}",
            "sessions": self.chat.sessions_launched,
            "min_confidence": S.llm_min_confidence,
            "on_failure": S.llm_on_failure,
            "status": self.status,
            "waiting": self.status.get("phase") in ("queued", "asking", "opening",
                                                    "typing", "sent", "waiting"),
            "hard_cap_s": S.llm_reply_hard_cap_s,
            "last": self.last,
            "history": self.history[-10:],
        }
