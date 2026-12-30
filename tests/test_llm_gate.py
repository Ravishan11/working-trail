"""
LLM entry gate tests: python -m pytest tests/test_llm_gate.py -q

The browser tests run against a mock chat page served from a temp directory.
It reproduces the exact failure mode seen in the wild: a contenteditable
composer that ignores Enter, where only the send button submits, and where the
user and assistant bubbles share a CSS class so a naive reader picks up its own
prompt.

They are skipped when playwright or its chromium build is unavailable, so the
suite still runs on a machine that has never installed a browser.
"""
import asyncio
import json
import os
import sys
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
os.environ.setdefault("SIM_LATENCY_MS", "0")

from config import settings as S  # noqa: E402
import llm_gate  # noqa: E402
from llm_gate import BrowserChat, Decision, build_prompt, parse_decision  # noqa: E402


# ----------------------------------------------------------------- parsing
def test_parse_clean_json():
    d = parse_decision('{"action":"BUY","confidence":0.72,"reason":"ema stack"}')
    assert (d.action, d.confidence, d.side) == ("BUY", 0.72, 1)


def test_parse_json_in_code_fence_and_prose():
    d = parse_decision('Sure!\n```json\n{"action":"SELL","confidence":0.8,"reason":"rejection"}\n```')
    assert d.action == "SELL" and d.side == -1


def test_parse_prose_without_json():
    assert parse_decision("Given the RSI I would SELL here.").action == "SELL"


def test_parse_long_short_synonyms():
    assert parse_decision('{"action":"LONG","confidence":0.6}').action == "BUY"
    assert parse_decision('{"action":"SHORT","confidence":0.6}').action == "SELL"


def test_parse_conflicting_and_empty_are_hold():
    assert parse_decision("Could BUY, could SELL, hard to say").action == "HOLD"
    assert parse_decision("").action == "HOLD"
    assert parse_decision(None).action == "HOLD"
    assert parse_decision("the weather is nice").action == "HOLD"


def test_confidence_is_clamped():
    assert parse_decision('{"action":"BUY","confidence":5}').confidence == 1.0
    assert parse_decision('{"action":"BUY","confidence":-2}').confidence == 0.0


def test_decision_side_mapping():
    assert Decision("HOLD").side == 0


# ----------------------------------------------------------------- prompting
def test_prompt_states_the_proposed_side_and_hides_risk(monkeypatch):
    monkeypatch.setattr(S, "llm_mode", "agree")
    prompt = build_prompt("B-BTC_USDT", "BUY", {"price": 61000})
    assert "B-BTC_USDT" in prompt and "go LONG now" in prompt
    # agree mode trades only on an exact match, so offering the opposite side
    # offers an answer that cannot change the outcome - only one that can be wrong.
    assert '"action":"BUY|HOLD"' in prompt
    assert "SELL" not in prompt
    # The model must never be invited to set risk geometry.
    lowered = prompt.lower()
    assert "leverage" in lowered and "ignores any suggestion" in lowered
    for forbidden in ("stop_loss", "position_size", "qty"):
        assert forbidden not in lowered


def test_prompt_offers_the_opposite_side_only_in_veto_and_advisory(monkeypatch):
    for mode in ("veto", "advisory"):
        monkeypatch.setattr(S, "llm_mode", mode)
        assert '"action":"BUY|HOLD|SELL"' in build_prompt("B-BTC_USDT", "BUY", {})
    monkeypatch.setattr(S, "llm_mode", "agree")
    assert '"action":"SELL|HOLD"' in build_prompt("B-BTC_USDT", "SELL", {})


def test_prompt_carries_numbered_veto_rules(monkeypatch):
    """The whole point of Oct_20V2. An open question with no criteria gets an
    improvised answer that is different every time; these thresholds are what
    make the verdict reproducible."""
    monkeypatch.setattr(S, "llm_mode", "agree")
    prompt = build_prompt("B-BTC_USDT", "SELL", {})
    for metric in ("last_bar_range_atr", "extension_atr", "rvol",
                   "room_to_swing_atr", "aligned_with_signal"):
        assert metric in prompt
    # Confidence must be anchored or the number means nothing to the gate's
    # LLM_MIN_CONFIDENCE test. (Nov19 softened the anchors from 0.8+ / 0.5)
    assert "0.70+" in prompt and "0.50" in prompt
    # Format hardening - fences were a real source of unparsable replies.
    assert "code fences" in prompt.lower()


# ------------------------------------------------------- Astra_Oct_26V1
def test_reason_is_capped_in_characters_not_words(monkeypatch):
    """A word count is something the model has to estimate while writing; a
    character cap is something the text either fits or does not. The reason
    string is rendered in the dashboard, the activity log and the trade record,
    so a field that quietly runs long shows up in three places."""
    monkeypatch.setattr(S, "llm_mode", "agree")
    prompt = build_prompt("B-BTC_USDT", "SELL", {})
    assert '"reason":"<=120 chars"' in prompt
    assert "120 characters" in prompt
    # The old instruction must be gone, not merely supplemented - two different
    # limits in one prompt is worse than the looser one alone.
    assert "15 words" not in prompt


def test_prompt_states_the_atr_noise_floor(monkeypatch):
    """Every veto rule is written in multiples of ATR, but nothing told the
    model what a SMALL multiple means. Live BNB: price 740.54, ema20 740.56,
    atr 2.31 - a gap of 0.01 ATR that reads as "price is below the EMA" unless
    the prompt says otherwise."""
    monkeypatch.setattr(S, "llm_mode", "agree")
    prompt = build_prompt("B-BTC_USDT", "SELL", {})
    assert "0.5 * atr is noise" in prompt


def test_book_is_dropped_when_it_only_repeats_the_price():
    """{"mark": 740.57} next to "price": 740.54 is two names for one number,
    and the 0.03 between them is a sampling artifact that reads like a signal."""
    snap = llm_gate.market_snapshot("P", 740.54, 2.31, _frame(), {"mark": 740.57},
                                    side=-1)
    assert "book" not in snap
    # None-valued bid/ask - what a quiet depth feed actually sends - must not
    # resurrect it either.
    snap = llm_gate.market_snapshot("P", 740.54, 2.31, _frame(),
                                    {"bid": None, "ask": None, "mark": 740.57}, side=-1)
    assert "book" not in snap


def test_book_goes_out_with_a_derived_spread_when_there_is_one():
    """A real two-sided book IS worth the tokens - and the spread is subtracted
    here rather than left as arithmetic for the model to get wrong."""
    snap = llm_gate.market_snapshot("P", 740.54, 2.0, _frame(),
                                    {"bid": 740.50, "ask": 740.58, "mark": 740.54},
                                    side=-1)
    book = snap["book"]
    assert book["spread"] == pytest.approx(0.08, abs=1e-6)
    assert book["spread_atr"] == pytest.approx(0.04, abs=1e-3)
    assert book["spread_pct"] > 0


# ----------------------------------------------------------------- snapshot
def _frame(n=120, start=80000.0, step=-5.0):
    """A synthetic but WELL-FORMED candle frame: every open equals the previous
    close, so a gap in the output means the snapshot made it, not the fixture."""
    import pandas as pd
    rows, price = [], start
    for i in range(n):
        o = price
        c = o + step
        rows.append({"time": 1_700_000_000_000 + i * 900_000, "open": o,
                     "high": max(o, c) + 20, "low": min(o, c) - 20,
                     "close": c, "volume": 100.0})
        price = c
    df = pd.DataFrame(rows)
    df.index = pd.to_datetime(df["time"], unit="ms", utc=True)
    return df


def test_snapshot_never_leaks_the_wanted_direction(monkeypatch):
    """The Oct19V1 snapshot shipped rule_checks with a "_dir" field holding the
    answer, next to three all-true checks. A reviewer given the verdict up front
    does not review anything, so none of it goes out now."""
    monkeypatch.setattr(S, "llm_send_rule_checks", False)
    checks = {"trend": True, "cross": True, "distance": True, "_dir": "short"}
    snap = llm_gate.market_snapshot("B-BTC_USDT", 79400.0, 150.0, _frame(), None,
                                    checks=checks, source="ut", side=-1)
    blob = json.dumps(snap)
    assert "rule_checks" not in snap
    assert "_dir" not in blob and "short" not in blob


def test_rule_checks_can_be_restored_but_dir_never_is(monkeypatch):
    monkeypatch.setattr(S, "llm_send_rule_checks", True)
    checks = {"trend": True, "cross": True, "distance": True, "_dir": "short"}
    snap = llm_gate.market_snapshot("B-BTC_USDT", 79400.0, 150.0, _frame(), None,
                                    checks=checks, source="ut", side=-1)
    assert snap["rule_checks"] == {"trend": True, "cross": True, "distance": True}
    assert "_dir" not in json.dumps(snap)


def test_snapshot_states_candle_order_and_sends_enough_history(monkeypatch):
    monkeypatch.setattr(S, "llm_candles", 40)
    snap = llm_gate.market_snapshot("B-BTC_USDT", 79400.0, 150.0, _frame(), None, side=-1)
    assert len(snap["candles_ohlcv"]) == 40
    note = snap["candles_note"].upper()
    assert "OLDEST" in note and "NEWEST" in note and "CLOSED" in note
    # Rows must chain: a gap here would mean the snapshot is mixing sources.
    rows = snap["candles_ohlcv"]
    for prev, cur in zip(rows, rows[1:]):
        assert abs(cur[0] - prev[3]) < 1e-6


def test_extension_metric_is_direction_aware():
    """Price far BELOW the mean is extended for a SHORT and not for a LONG. The
    model should never have to work that out for itself."""
    df = _frame(step=-5.0)                      # steady downtrend
    price = float(df["close"].iloc[-1])
    short = llm_gate.market_snapshot("P", price, 50.0, df, None, side=-1)["entry_metrics"]
    long_ = llm_gate.market_snapshot("P", price, 50.0, df, None, side=1)["entry_metrics"]
    assert short["extension_atr"] > 0          # chasing the move down
    assert long_["extension_atr"] < 0          # entering against it, not extended
    assert short["extension_atr"] == -long_["extension_atr"]


def test_room_to_structure_is_direction_aware():
    df = _frame(step=-5.0)
    price = float(df["close"].iloc[-1])
    short = llm_gate.market_snapshot("P", price, 50.0, df, None, side=-1)["entry_metrics"]
    long_ = llm_gate.market_snapshot("P", price, 50.0, df, None, side=1)["entry_metrics"]
    # At the bottom of a downtrend there is little room left below and plenty above.
    assert short["room_to_swing_atr"] < long_["room_to_swing_atr"]
    assert short["swing_low"] <= price <= short["swing_high"]


def test_htf_trend_is_computed_and_flagged_against_the_signal(monkeypatch):
    monkeypatch.setattr(S, "timeframe_min", 15)
    monkeypatch.setattr(S, "llm_htf_multiple", 4)
    df = _frame(n=1000, step=-5.0)             # unambiguous downtrend
    htf = llm_gate.market_snapshot("P", 75000.0, 50.0, df, None, side=-1).get("htf")
    assert htf and htf["tf_min"] == 60 and htf["trend"] == "down"
    assert htf["aligned_with_signal"] is True
    up = llm_gate.market_snapshot("P", 75000.0, 50.0, df, None, side=1)["htf"]
    assert up["aligned_with_signal"] is False


def test_snapshot_survives_a_short_or_broken_frame():
    """A warming-up pair must still produce a prompt, just a thinner one."""
    small = _frame(n=3)
    snap = llm_gate.market_snapshot("P", 79000.0, 150.0, small, None, side=-1)
    assert snap["symbol"] == "P" and snap["candles_ohlcv"]
    assert "htf" not in snap                   # not enough history, not invented
    assert llm_gate.market_snapshot("P", 0.0, 0.0, None, None, side=0)["price"] == 0.0


def test_flatten_makes_one_line():
    # A newline in a contenteditable composer either breaks the message or
    # fires a half-finished submit, so the prompt must go in as one line.
    assert "\n" not in BrowserChat.flatten("a\nb\n\nc")
    assert BrowserChat.flatten("a\nb") == "a | b"


def test_echo_filter_keeps_short_replies_but_drops_the_prompt():
    prompt = BrowserChat.flatten(build_prompt("B-BTC_USDT", "BUY", {"price": 1}))
    # Our own prompt bubble must be recognised...
    assert BrowserChat.is_echo(prompt, prompt) is True
    # ...while a short answer, whose letters all appear inside the prompt,
    # must NOT be mistaken for one. This was a real bug: "B" is a substring
    # of the prompt, and matching it threw the genuine reply away.
    assert BrowserChat.is_echo("B", prompt) is False
    assert BrowserChat.is_echo("BUY", prompt) is False
    assert BrowserChat.is_echo('{"action":"BUY","confidence":0.7}', prompt) is False


# ----------------------------------------------------------------- browser
GROK_STYLE = """<!doctype html><html><body><div id="thread"></div>
<div class="ProseMirror" contenteditable="true" aria-label="Ask anything"></div>
<button id="send" aria-label="Send" disabled>Send</button>
<script>
const box=document.querySelector('.ProseMirror'),send=document.getElementById('send'),
      thread=document.getElementById('thread');
// Enter is swallowed: only the button submits. This is the real-world bug.
box.addEventListener('keydown',e=>{if(e.key==='Enter')e.preventDefault();});
box.addEventListener('input',()=>{send.disabled=box.innerText.trim().length===0;});
send.onclick=()=>{const t=box.innerText.trim();if(!t)return;
 // user and assistant share a class, so a naive reader picks up the echo
 const u=document.createElement('div');u.className='message-bubble';u.innerText=t;
 thread.appendChild(u);box.innerHTML='';send.disabled=true;
 setTimeout(()=>{const a=document.createElement('div');a.className='message-bubble';
  a.innerText='{';thread.appendChild(a);          // streams in, like a real UI
  setTimeout(()=>{a.innerText=REPLY;},300);},300);};
</script></body></html>"""

# Thinks for a while showing a stop button, with NO text at all, then answers.
# This is the production failure: ChatGPT took longer than the reply budget,
# the answer arrived, and the gate had already walked away from it.
SLOW_PAGE = """<!doctype html><html><body><div id="thread"></div>
<div class="ProseMirror" contenteditable="true" aria-label="Ask anything"></div>
<button id="send" aria-label="Send" disabled>Send</button>
<button id="stop" data-testid="stop-button" style="display:none">Stop</button>
<script>
const box=document.querySelector('.ProseMirror'),send=document.getElementById('send'),
      stop=document.getElementById('stop'),th=document.getElementById('thread');
box.addEventListener('keydown',e=>{if(e.key==='Enter')e.preventDefault();});
box.addEventListener('input',()=>{send.disabled=box.innerText.trim().length===0;});
send.onclick=()=>{const t=box.innerText.trim();if(!t)return;
 const u=document.createElement('div');u.className='message-bubble';u.innerText=t;th.appendChild(u);
 box.innerHTML='';send.disabled=true;stop.style.display='';
 setTimeout(()=>{const a=document.createElement('div');a.className='message-bubble';
  a.innerText=REPLY;th.appendChild(a);stop.style.display='none';},6000);};
</script></body></html>"""

# A chat UI whose DOM matches NONE of the reply selectors. Seen live at
# chatgpt.com/uc/..., a different surface from the usual /c/... page: every
# reply selector matched zero elements while the answer sat in plain view.
UNKNOWN_DOM = """<!doctype html><html><body>
<nav><div>New chat</div><div>Settings</div></nav><main id="t"></main>
<div class="ProseMirror" contenteditable="true" aria-label="Ask anything"></div>
<button id="send" aria-label="Send" disabled>Send</button>
<script>
const box=document.querySelector('.ProseMirror'),send=document.getElementById('send'),
      t=document.getElementById('t');
box.addEventListener('keydown',e=>{if(e.key==='Enter')e.preventDefault();});
box.addEventListener('input',()=>{send.disabled=box.innerText.trim().length===0;});
send.onclick=()=>{const v=box.innerText.trim();if(!v)return;
 const u=document.createElement('section');u.innerText=v;t.appendChild(u);
 box.innerHTML='';send.disabled=true;
 setTimeout(()=>{const a=document.createElement('section');a.innerText=REPLY;
  t.appendChild(a);},2000);};
</script></body></html>"""

DEAD_PAGE = """<!doctype html><html><body>
<div class="ProseMirror" contenteditable="true" aria-label="Ask anything"></div>
<script>document.querySelector('.ProseMirror')
  .addEventListener('keydown',e=>{if(e.key==='Enter')e.preventDefault();});</script>
</body></html>"""


def _playwright_ready() -> bool:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return False
    try:
        with sync_playwright() as p:
            p.chromium.launch(headless=True).close()
        return True
    except Exception:                                    # noqa: BLE001
        return False


pytestmark_browser = pytest.mark.skipif(
    not _playwright_ready(), reason="playwright chromium not installed")


@pytest.fixture
def chat_server(tmp_path):
    """Serve the mock chat pages on a free port."""
    def write(name: str, html: str, reply: str = ""):
        (tmp_path / name).write_text(html.replace("REPLY", repr(reply)), encoding="utf-8")

    write("grok.html", GROK_STYLE, '{"action":"BUY","confidence":0.72,"reason":"ema stack"}')
    write("sell.html", GROK_STYLE, "Looking at the structure I would SELL.")
    write("dead.html", DEAD_PAGE)
    write("unknown.html", UNKNOWN_DOM, '{"action":"BUY","confidence":0.72,"reason":"above EMA20 and EMA50"}')
    write("slow.html", SLOW_PAGE, '{"action":"BUY","confidence":0.82,"reason":"breakout"}')
    handler = partial(SimpleHTTPRequestHandler, directory=str(tmp_path))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


@pytest.fixture
def gate_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(S, "llm_enabled", True)
    monkeypatch.setattr(S, "llm_provider", "browser")
    monkeypatch.setattr(S, "browser_headless", True)
    monkeypatch.setattr(S, "browser_max_prompts", 5)
    monkeypatch.setattr(S, "browser_page_settle_s", 0.3)
    monkeypatch.setattr(S, "browser_submit_verify_s", 3.0)
    monkeypatch.setattr(S, "llm_reply_timeout_s", 20.0)
    monkeypatch.setattr(S, "llm_total_timeout_s", 40.0)
    monkeypatch.setattr(S, "browser_profile_dir", str(tmp_path / "profile"))
    return monkeypatch


@pytestmark_browser
def test_prompt_is_really_submitted_and_reply_captured(chat_server, gate_settings):
    """The headline fix: Enter is ignored here, so the send button must be used."""
    gate_settings.setattr(S, "browser_base_url", f"{chat_server}/grok.html")

    async def go():
        gate = llm_gate.LLMGate(S.browser_profile_dir)
        try:
            d = await gate.decide("B-BTC_USDT", "BUY", {"price": 61000})
        finally:
            await gate.close()
        return d

    d = asyncio.run(go())
    assert d.error == "", d.error
    assert d.action == "BUY"
    assert d.confidence == 0.72
    # The reply, not our own prompt, must be what got parsed.
    assert "ema stack" in d.reason


@pytestmark_browser
def test_repeated_identical_answers_are_each_captured(chat_server, gate_settings):
    """Two BUYs in a row must not look like 'nothing new arrived'."""
    gate_settings.setattr(S, "browser_base_url", f"{chat_server}/grok.html")

    async def go():
        gate = llm_gate.LLMGate(S.browser_profile_dir)
        out = []
        try:
            for _ in range(3):
                out.append(await gate.decide("B-BTC_USDT", "BUY", {"price": 61000}))
        finally:
            await gate.close()
        return out

    results = asyncio.run(go())
    assert [d.action for d in results] == ["BUY", "BUY", "BUY"]
    assert all(d.error == "" for d in results)


@pytestmark_browser
def test_long_run_of_identical_answers(chat_server, gate_settings):
    """
    Regression: the 8th identical answer must still be read.

    The count of on-screen messages is what distinguishes a new reply from the
    last one. An earlier build read only a short tail of the thread, so once
    that window filled, the count stopped growing - and with the same answer
    repeating (HOLD, HOLD, HOLD) nothing looked new, so the reply was missed
    and every later signal silently became a skipped trade. Three turns were
    not enough to catch it; this runs long enough to saturate the window.
    """
    gate_settings.setattr(S, "browser_base_url", f"{chat_server}/grok.html")
    gate_settings.setattr(S, "browser_max_prompts", 20)   # no recycle: one long thread

    async def go():
        gate = llm_gate.LLMGate(S.browser_profile_dir)
        try:
            return [await gate.decide("B-BTC_USDT", "BUY", {"price": 61000})
                    for _ in range(8)]
        finally:
            await gate.close()

    results = asyncio.run(go())
    assert [d.action for d in results] == ["BUY"] * 8
    assert all(d.error == "" for d in results), [d.error for d in results if d.error]


@pytestmark_browser
def test_reply_is_read_when_no_selector_matches_the_page(chat_server, gate_settings):
    """
    Regression, seen live: ChatGPT served a surface (chatgpt.com/uc/...) whose
    DOM contained none of the reply selectors. Every selector matched zero
    elements, so a selector-only reader found nothing while the answer was
    plainly on screen, and 100% of signals were skipped as timeouts.

    The page-text fallback must read it anyway. No selector list can be
    complete - products ship more than one chat surface.
    """
    gate_settings.setattr(S, "browser_base_url", f"{chat_server}/unknown.html")
    gate_settings.setattr(S, "llm_reply_timeout_s", 15.0)
    gate_settings.setattr(S, "llm_reply_hard_cap_s", 0.0)
    gate_settings.setattr(S, "llm_total_timeout_s", 60.0)

    async def go():
        gate = llm_gate.LLMGate(S.browser_profile_dir)
        try:
            return await gate.decide("B-XAU_USDT", "BUY", {"price": 4168.24})
        finally:
            await gate.close()

    d = asyncio.run(go())
    assert d.error == "", d.error
    assert d.action == "BUY" and d.confidence == 0.72


@pytestmark_browser
def test_status_phases_are_reported_while_waiting(chat_server, gate_settings):
    """The operator must see progress, not a panel frozen on the last answer."""
    gate_settings.setattr(S, "browser_base_url", f"{chat_server}/unknown.html")
    gate_settings.setattr(S, "llm_reply_timeout_s", 15.0)
    gate_settings.setattr(S, "llm_total_timeout_s", 60.0)

    seen = []

    async def go():
        gate = llm_gate.LLMGate(S.browser_profile_dir)
        gate.on_update = lambda: seen.append(gate.status["phase"])
        try:
            await gate.decide("B-XAU_USDT", "BUY", {"price": 4168.24})
            return gate.view()
        finally:
            await gate.close()

    view = asyncio.run(go())
    for phase in ("asking", "opening", "typing", "sent", "waiting", "received"):
        assert phase in seen, f"{phase} never reported; saw {sorted(set(seen))}"
    # Once finished the gate is no longer flagged as busy.
    assert view["waiting"] is False
    assert view["status"]["phase"] == "received"
    assert view["status"]["pair"] == "B-XAU_USDT"


def test_timeout_message_reports_time_waited_not_the_cap():
    """
    A cap quoted as the elapsed time misleads: a 90s wait was reported as
    "240s", and before that as "180s", each sending debugging after a number
    that never happened.
    """
    import inspect
    src = inspect.getsource(llm_gate.BrowserChat.ask)
    assert "no reply captured after" in src
    assert "llm_reply_hard_cap_s" not in src


def test_page_text_fallback_strips_the_prompt_echo():
    """The diff must not hand back our own question as the answer."""
    chat = llm_gate.BrowserChat("/tmp/astra-test-profile")
    sent = chat.flatten(build_prompt("B-BTC_USDT", "BUY", {"price": 61000}))
    before = "New chat\nSettings\n"
    after = before + sent + "\n" + '{"action":"SELL","confidence":0.6,"reason":"x"}' + "\n"
    fresh = chat._new_text(after, before, sent)
    assert "direction filter" not in fresh
    assert parse_decision(fresh).action == "SELL"


@pytestmark_browser
def test_prose_reply_is_parsed(chat_server, gate_settings):
    gate_settings.setattr(S, "browser_base_url", f"{chat_server}/sell.html")

    async def go():
        gate = llm_gate.LLMGate(S.browser_profile_dir)
        try:
            return await gate.decide("B-ETH_USDT", "SELL", {"price": 3000})
        finally:
            await gate.close()

    d = asyncio.run(go())
    assert d.action == "SELL" and d.error == ""


@pytestmark_browser
def test_slow_answer_is_waited_out_not_abandoned(chat_server, gate_settings):
    """
    Regression, seen in production: the model shows a stop button and thinks
    for 6s with no text, well past the soft reply budget, then answers.

    Two separate bugs made this a skipped trade:
      1. a single fixed budget gave up while the model was visibly still
         working, so the answer landed in the window after we stopped looking;
      2. the loop then checked "is anything happening?" BEFORE reading the
         page, so the instant generation finished it bailed without one final
         read - walking away in the very poll the reply appeared.
    """
    gate_settings.setattr(S, "browser_base_url", f"{chat_server}/slow.html")
    gate_settings.setattr(S, "llm_reply_timeout_s", 2.0)     # far below the 6s wait
    gate_settings.setattr(S, "llm_reply_hard_cap_s", 40.0)
    gate_settings.setattr(S, "llm_total_timeout_s", 60.0)

    async def go():
        gate = llm_gate.LLMGate(S.browser_profile_dir)
        try:
            return await gate.decide("B-BTC_USDT", "BUY", {"price": 81700})
        finally:
            await gate.close()

    d = asyncio.run(go())
    assert d.error == "", d.error
    assert d.action == "BUY" and d.confidence == 0.82


@pytestmark_browser
def test_timeout_reports_the_inner_cause_and_what_was_on_the_page(chat_server, gate_settings):
    """
    A reply timeout must name the reply budget, not the outer one.

    Python 3.11+ aliases TimeoutError to asyncio.TimeoutError, so an inner
    timeout raised as a plain TimeoutError got caught by the OUTER handler and
    logged with the wrong number - a 90s reply wait reported as "timed out
    after 180s", which sent debugging in entirely the wrong direction.
    """
    gate_settings.setattr(S, "browser_base_url", f"{chat_server}/dead.html")
    gate_settings.setattr(S, "browser_submit_verify_s", 1.0)
    gate_settings.setattr(S, "llm_reply_timeout_s", 2.0)
    gate_settings.setattr(S, "llm_reply_hard_cap_s", 4.0)
    gate_settings.setattr(S, "llm_total_timeout_s", 60.0)

    async def go():
        gate = llm_gate.LLMGate(S.browser_profile_dir)
        try:
            return await gate.decide("B-BTC_USDT", "BUY", {"price": 81700})
        finally:
            await gate.close()

    d = asyncio.run(go())
    assert d.action == "HOLD"
    # This page cannot even submit, so that is what must be reported.
    assert "not submitted" in d.error
    assert "180" not in d.error and "LLM_TOTAL_TIMEOUT_S" not in d.error


@pytestmark_browser
def test_unsubmittable_page_is_a_clean_hold(chat_server, gate_settings):
    """No send button and Enter ignored: say so, never invent a signal."""
    gate_settings.setattr(S, "browser_base_url", f"{chat_server}/dead.html")
    gate_settings.setattr(S, "browser_submit_verify_s", 1.0)

    async def go():
        gate = llm_gate.LLMGate(S.browser_profile_dir)
        try:
            return await gate.decide("B-BTC_USDT", "BUY", {"price": 61000})
        finally:
            await gate.close()

    d = asyncio.run(go())
    assert d.action == "HOLD"
    assert d.side == 0
    assert "not submitted" in d.error


@pytestmark_browser
def test_session_recycles_at_the_prompt_cap(chat_server, gate_settings):
    gate_settings.setattr(S, "browser_base_url", f"{chat_server}/grok.html")
    gate_settings.setattr(S, "browser_max_prompts", 2)

    async def go():
        gate = llm_gate.LLMGate(S.browser_profile_dir)
        try:
            for _ in range(3):
                await gate.decide("B-BTC_USDT", "BUY", {"price": 61000})
            return gate.chat.sessions_launched, gate.chat.prompts_this_session
        finally:
            await gate.close()

    sessions, in_session = asyncio.run(go())
    assert sessions == 2            # recycled once after the second prompt
    assert in_session == 1          # third prompt opened a fresh session


# ----------------------------------------------------------------- policy
class _StubGate(llm_gate.LLMGate):
    """Engine-level policy tests: no browser, just a canned decision."""

    def __init__(self, decision: Decision):
        super().__init__(profile_dir="/tmp/astra-test-profile")
        self._decision = decision

    def enabled(self) -> bool:
        return True

    async def decide(self, pair, side_label, snap):  # noqa: D102
        self.asked += 1
        self.last = {"pair": pair, "signal": side_label, **self._decision.to_dict()}
        return self._decision


def _engine_with(decision: Decision, monkeypatch):
    import tempfile
    from engine import Engine
    from market_data import CandleBuilder, PairState
    from storage import Store

    INST = {"taker_fee": 0.075, "maker_fee": 0.025, "max_leverage_long": 20,
            "max_leverage_short": 20, "price_increment": 0.1,
            "quantity_increment": 0.001, "min_quantity": 0.001}

    monkeypatch.setattr(S, "account_currency", "USDT")
    monkeypatch.setattr(S, "llm_enabled", True)
    monkeypatch.setattr(S, "llm_max_price_drift_pct", 0.0)   # price is static here

    tmp = tempfile.mkdtemp()

    class FakeClient:
        async def candles(self, *a, **k):
            return []

        async def open(self):
            return None

        async def close(self):
            return None

    eng = Engine(client=FakeClient(), store=Store(os.path.join(tmp, "g.db")))
    eng.llm = _StubGate(decision)
    eng.wallet_inr, eng.rate = 1000.0, 1.0
    st = PairState(pair="B-BTC_USDT", candles=CandleBuilder(15), instrument=dict(INST))
    st.book.apply({"vs": 1, "asks": {"100.01": "999"}, "bids": {"99.99": "999"}}, snapshot=True)
    st.ltp = 100.0
    eng.pairs[st.pair] = st
    return eng, st


@pytest.mark.parametrize("mode,action,should_trade", [
    # agree: only an exact match opens the trade
    ("agree", "BUY", True),
    ("agree", "HOLD", False),
    ("agree", "SELL", False),
    # veto: only the opposite side blocks it
    ("veto", "BUY", True),
    ("veto", "HOLD", True),
    ("veto", "SELL", False),
    # advisory: the reply never changes the outcome
    ("advisory", "BUY", True),
    ("advisory", "HOLD", True),
    ("advisory", "SELL", True),
])
def test_llm_mode_policies(monkeypatch, mode, action, should_trade):
    monkeypatch.setattr(S, "llm_mode", mode)
    eng, st = _engine_with(Decision(action, 0.9, "test"), monkeypatch)
    asyncio.run(eng._try_enter(st, 1, 0.5, "pine", "BUY"))
    assert (st.pair in eng.positions) is should_trade
    eng.store.close()


def test_low_confidence_agreement_is_skipped(monkeypatch):
    monkeypatch.setattr(S, "llm_mode", "agree")
    monkeypatch.setattr(S, "llm_min_confidence", 0.6)
    # Nov23: BUY uses llm_min_confidence_long; keep floors aligned for this test
    monkeypatch.setattr(S, "llm_min_confidence_long", 0.6)
    eng, st = _engine_with(Decision("BUY", 0.4, "unsure"), monkeypatch)
    asyncio.run(eng._try_enter(st, 1, 0.5, "pine", "BUY"))
    assert st.pair not in eng.positions
    assert any("below 0.6" in l["msg"] for l in eng.logs)
    eng.store.close()


def test_gate_failure_skips_by_default(monkeypatch):
    monkeypatch.setattr(S, "llm_mode", "agree")
    monkeypatch.setattr(S, "llm_on_failure", "skip")
    eng, st = _engine_with(Decision("HOLD", 0.0, "x", error="browser closed"), monkeypatch)
    asyncio.run(eng._try_enter(st, 1, 0.5, "pine", "BUY"))
    assert st.pair not in eng.positions
    assert any("LLM gate unavailable" in l["msg"] for l in eng.logs)
    eng.store.close()


def test_gate_failure_can_fall_back_to_local_signal(monkeypatch):
    monkeypatch.setattr(S, "llm_mode", "agree")
    monkeypatch.setattr(S, "llm_on_failure", "trade")
    eng, st = _engine_with(Decision("HOLD", 0.0, "x", error="browser closed"), monkeypatch)
    asyncio.run(eng._try_enter(st, 1, 0.5, "pine", "BUY"))
    assert st.pair in eng.positions
    eng.store.close()


def test_disabled_gate_never_asks(monkeypatch):
    monkeypatch.setattr(S, "llm_mode", "agree")
    eng, st = _engine_with(Decision("SELL", 0.9, "would block"), monkeypatch)
    monkeypatch.setattr(S, "llm_enabled", False)
    eng.llm.enabled = lambda: False
    asyncio.run(eng._try_enter(st, 1, 0.5, "pine", "BUY"))
    assert st.pair in eng.positions          # local signal alone
    assert eng.llm.asked == 0
    eng.store.close()


def test_price_drift_during_the_wait_abandons_the_entry(monkeypatch):
    monkeypatch.setattr(S, "llm_mode", "agree")
    eng, st = _engine_with(Decision("BUY", 0.9, "ok"), monkeypatch)
    monkeypatch.setattr(S, "llm_max_price_drift_pct", 0.1)

    class DriftingGate(_StubGate):
        async def decide(self, pair, side_label, snap):
            st.ltp = 105.0                   # price ran away while "thinking"
            return await super().decide(pair, side_label, snap)

    eng.llm = DriftingGate(Decision("BUY", 0.9, "ok"))
    asyncio.run(eng._try_enter(st, 1, 0.5, "pine", "BUY"))
    assert st.pair not in eng.positions
    assert any("price moved" in l["msg"] for l in eng.logs)
    eng.store.close()


def test_local_blockers_run_before_the_llm_is_asked(monkeypatch):
    """A doomed entry must never spend a prompt from the session budget."""
    monkeypatch.setattr(S, "llm_mode", "agree")
    eng, st = _engine_with(Decision("BUY", 0.9, "ok"), monkeypatch)
    eng.paused = True
    asyncio.run(eng._try_enter(st, 1, 0.5, "pine", "BUY"))
    assert st.pair not in eng.positions
    assert eng.llm.asked == 0
    eng.store.close()


# ============================================== Astra_Oct_26V2 - local pre-veto
def test_local_vetoes_fire_on_the_oct26_cl_snapshot():
    """The live B-CL_USDT snapshot that prompted this change: three of the five
    checks had already fired before the model saw it. The chat call was a
    guaranteed HOLD, and a model misreading 2.05 against a 2.0 threshold was the
    only thing that could have turned it into an entry."""
    snap = {"symbol": "B-CL_USDT", "price": 101.4, "atr": 0.24,
            "entry_metrics": {"last_bar_range_atr": 2.05, "close_pos_in_bar": 0.7,
                              "last_bar_body_atr": 1.31, "extension_atr": 0.55,
                              "rvol": 3.26, "swing_high": 101.79, "swing_low": 100.79,
                              "swing_lookback": 20, "room_to_swing_atr": 1.6,
                              "atr_pct_of_price": 0.241},
            "htf": {"tf_min": 60, "trend": "down", "ema20": 102.06, "ema50": 102.43,
                    "aligned_with_signal": False}}
    fired = llm_gate.local_vetoes(snap)
    assert set(fired) == {"bar_range", "rvol_exhaustion", "htf_against"}
    assert "2.05" in fired["bar_range"] and "3.26" in fired["rvol_exhaustion"]


def test_local_vetoes_stay_quiet_on_a_clean_snapshot():
    snap = {"entry_metrics": {"last_bar_range_atr": 1.2, "extension_atr": 0.4,
                              "rvol": 1.8, "room_to_swing_atr": 1.1},
            "htf": {"tf_min": 60, "trend": "up", "aligned_with_signal": True}}
    assert llm_gate.local_vetoes(snap) == {}


def test_local_vetoes_treat_missing_metrics_as_not_fired():
    """Same rule the prompt gives the model: a missing metric is not a veto."""
    assert llm_gate.local_vetoes({}) == {}
    assert llm_gate.local_vetoes({"entry_metrics": {}, "htf": {}}) == {}
    # aligned_with_signal absent (HTF context failed to compute) must not veto...
    assert llm_gate.local_vetoes({"htf": {"tf_min": 60, "trend": "up"}}) == {}
    # ...but an explicit False must.
    fired = llm_gate.local_vetoes({"htf": {"tf_min": 60, "trend": "down",
                                           "aligned_with_signal": False}})
    assert set(fired) == {"htf_against"}


def test_pre_veto_skips_the_prompt_and_the_trade(monkeypatch):
    monkeypatch.setattr(S, "llm_mode", "agree")
    monkeypatch.setattr(S, "llm_local_preveto", True)
    eng, st = _engine_with(Decision("BUY", 0.9, "would trade"), monkeypatch)
    snap = {"price": 100.0,
            "entry_metrics": {"last_bar_range_atr": 2.05, "extension_atr": 0.55,
                              "rvol": 3.26, "room_to_swing_atr": 1.6},
            "htf": {"tf_min": 60, "trend": "down", "aligned_with_signal": False}}
    monkeypatch.setattr(llm_gate, "market_snapshot", lambda *a, **k: snap)
    asked_before = eng.llm.asked
    asyncio.run(eng._try_enter(st, 1, 0.5, "pine", "BUY"))
    assert st.pair not in eng.positions
    assert eng.llm.asked == asked_before, "a fired veto must never spend a prompt"
    assert any("local pre-veto" in l["msg"] for l in eng.logs)
    eng.store.close()


def test_pre_veto_leaves_a_clean_snapshot_alone(monkeypatch):
    monkeypatch.setattr(S, "llm_mode", "agree")
    monkeypatch.setattr(S, "llm_local_preveto", True)
    eng, st = _engine_with(Decision("BUY", 0.9, "clean"), monkeypatch)
    snap = {"price": 100.0,
            "entry_metrics": {"last_bar_range_atr": 1.2, "extension_atr": 0.4,
                              "rvol": 1.8, "room_to_swing_atr": 1.1},
            "htf": {"tf_min": 60, "trend": "up", "aligned_with_signal": True}}
    monkeypatch.setattr(llm_gate, "market_snapshot", lambda *a, **k: snap)
    asyncio.run(eng._try_enter(st, 1, 0.5, "pine", "BUY"))
    assert st.pair in eng.positions
    eng.store.close()


def test_pre_veto_only_advises_in_advisory_mode(monkeypatch):
    monkeypatch.setattr(S, "llm_mode", "advisory")
    monkeypatch.setattr(S, "llm_local_preveto", True)
    eng, st = _engine_with(Decision("BUY", 0.9, "observe the model"), monkeypatch)
    snap = {"price": 100.0,
            "entry_metrics": {"last_bar_range_atr": 2.05, "extension_atr": 0.55,
                              "rvol": 3.26, "room_to_swing_atr": 1.6},
            "htf": {"tf_min": 60, "trend": "down", "aligned_with_signal": False}}
    monkeypatch.setattr(llm_gate, "market_snapshot", lambda *a, **k: snap)
    asked_before = eng.llm.asked
    asyncio.run(eng._try_enter(st, 1, 0.5, "pine", "BUY"))
    assert st.pair in eng.positions, "advisory mode observes; it does not enforce"
    assert eng.llm.asked == asked_before + 1, "the chat must still be asked"
    assert any("asking the chat anyway" in l["msg"] for l in eng.logs)
    eng.store.close()


def test_pre_veto_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(S, "llm_mode", "agree")
    monkeypatch.setattr(S, "llm_local_preveto", False)
    eng, st = _engine_with(Decision("BUY", 0.9, "old behaviour"), monkeypatch)
    snap = {"price": 100.0,
            "entry_metrics": {"last_bar_range_atr": 2.05, "extension_atr": 0.55,
                              "rvol": 3.26, "room_to_swing_atr": 1.6},
            "htf": {"tf_min": 60, "trend": "down", "aligned_with_signal": False}}
    monkeypatch.setattr(llm_gate, "market_snapshot", lambda *a, **k: snap)
    asked_before = eng.llm.asked
    asyncio.run(eng._try_enter(st, 1, 0.5, "pine", "BUY"))
    assert st.pair in eng.positions
    assert eng.llm.asked == asked_before + 1
    eng.store.close()


def test_a_local_veto_shows_up_in_the_gate_panel(monkeypatch):
    monkeypatch.setattr(S, "llm_mode", "agree")
    eng, st = _engine_with(Decision("BUY", 0.9, "x"), monkeypatch)
    eng.llm.note_local_veto(st.pair, "BUY", {"htf_against": "60m trend is down"})
    assert eng.llm.vetoed == 1
    assert eng.llm.last["action"] == "HOLD"
    assert "local pre-veto" in eng.llm.last["reason"]
    eng.store.close()


def test_a_cleared_hold_is_dropped_when_price_drifted_away(monkeypatch):
    """The chat cleared a BUY at 100.0; by the time a slot frees, price is 0.6%
    higher. Entering there is a chase the live gate would never have allowed -
    the same drift budget must apply to a reused answer."""
    monkeypatch.setattr(S, "llm_mode", "agree")
    monkeypatch.setattr(S, "pending_signals_enabled", True)
    eng, st = _engine_with(Decision("BUY", 0.9, "ok"), monkeypatch)
    # AFTER _engine_with: it pins the drift budget to 0 for its own policy tests.
    monkeypatch.setattr(S, "llm_max_price_drift_pct", 0.35)
    eng.pending[st.pair] = {"pair": st.pair, "side": 1, "atr": 0.5, "mode": "pine",
                            "label": "BUY", "signal_bar": 0,
                            "at": time.time() - 60, "llm_cleared": True,
                            "price_at_signal": 100.0}
    st.ltp = 100.6                       # +0.6% against the 0.35% budget
    asyncio.run(eng._release_pending())
    assert st.pair not in eng.pending
    assert st.pair not in eng.positions
    assert any("since the chat cleared it" in l["msg"] for l in eng.logs)
    eng.store.close()


def test_a_cleared_hold_within_the_drift_budget_still_opens(monkeypatch):
    monkeypatch.setattr(S, "llm_mode", "agree")
    monkeypatch.setattr(S, "pending_signals_enabled", True)
    eng, st = _engine_with(Decision("BUY", 0.9, "ok"), monkeypatch)
    # AFTER _engine_with: it pins the drift budget to 0 for its own policy tests.
    monkeypatch.setattr(S, "llm_max_price_drift_pct", 0.35)
    eng.pending[st.pair] = {"pair": st.pair, "side": 1, "atr": 0.5, "mode": "pine",
                            "label": "BUY", "signal_bar": 0,
                            "at": time.time() - 60, "llm_cleared": True,
                            "price_at_signal": 100.0}
    st.ltp = 100.2                       # +0.2% - inside the budget
    asyncio.run(eng._release_pending())
    assert st.pair in eng.positions
    assert st.pair not in eng.pending
    eng.store.close()


# ============================================== Astra_Oct_26V2 - prompt contract
def test_prompt_check6_judges_the_signal_bar_itself(monkeypatch):
    """The snapshot's NEWEST bar IS the signal bar, so 'price has already reversed
    and is closing below the signal bar's range' referred to candles that do not
    exist yet - check 6 could never fire. It now reads the close location and the
    wick of the bar that actually generated the signal."""
    monkeypatch.setattr(S, "llm_mode", "agree")
    long_p = build_prompt("B-BTC_USDT", "BUY", {})
    assert "close_pos_in_bar < 0.4" in long_p
    assert "NEWEST (last) candle" in long_p
    assert "already reversed" not in long_p          # the dead wording is gone
    short_p = build_prompt("B-BTC_USDT", "SELL", {})
    assert "close_pos_in_bar > 0.6" in short_p
    assert "NEWEST (last) candle" in short_p


def test_prompt_thresholds_match_the_local_veto_constants(monkeypatch):
    """One source of truth: the numbers the model reads are the numbers the bot
    enforces. A threshold changed in only one of the two places is either a veto
    the prompt never mentions or a promise the bot does not keep."""
    monkeypatch.setattr(S, "llm_mode", "agree")
    p = build_prompt("B-BTC_USDT", "SELL", {})
    assert f"last_bar_range_atr > {llm_gate.VETO_BAR_RANGE_ATR:g}" in p
    assert f"extension_atr > {llm_gate.VETO_EXTENSION_ATR:g}" in p
    assert f"rvol > {llm_gate.VETO_RVOL:g} AND last_bar_range_atr > {llm_gate.VETO_RVOL_BAR_RANGE_ATR:g}" in p
    assert f"room_to_swing_atr < {llm_gate.VETO_ROOM_ATR:g}" in p


def test_prompt_confidence_anchors_are_not_circular(monkeypatch):
    monkeypatch.setattr(S, "llm_mode", "agree")
    p = build_prompt("B-BTC_USDT", "BUY", {})
    # Nov19 softened the anchors (0.70+ / 0.50–0.65) and allows weak agreement.
    assert "0.70+" in p and "0.50" in p
    # The old wording told the model to answer BUY with <0.4 confidence exactly
    # when it should have answered HOLD - an instruction to hedge in place.
    assert "should have answered HOLD instead" not in p
    # Softened language still reserves HOLD for clear vetoes rather than
    # forcing it on every mixed case.
    assert "reserve HOLD mainly for clear vetoes" in p or "Weak agreement" in p


# ============================================== Astra_Oct_26V2 - parser safety
def test_a_prose_veto_that_names_the_other_side_stays_hold():
    """'I answer HOLD, not BUY' contains both words, and the old keyword scan
    read the BUY. Ambiguity resolves to the safe side."""
    for reply in ("Check 5 fires, so I answer HOLD, not BUY.",
                  "HOLD - the bar already ran (confidence 0.85), do not BUY",
                  "HOLD. SELL would chase the same move.",
                  "Given the HTF trend I would HOLD rather than go LONG"):
        d = parse_decision(reply)
        assert d.action == "HOLD", reply


def test_prose_with_one_action_still_parses():
    assert parse_decision("No check fires, I would BUY here.").action == "BUY"
    assert parse_decision("The move is exhausted, answer is HOLD").action == "HOLD"


# ============================================== Astra_Oct_27V4 - decide mode
def test_decide_prompt_is_direction_neutral(monkeypatch):
    """The whole point of decide mode: the model picks the side, so the prompt
    must not hint at one. The local signal appears only as signal_source."""
    monkeypatch.setattr(S, "llm_mode", "decide")
    prompt = build_prompt("B-BTC_USDT", "BUY", {"price": 61000, "signal_source": "pine"})
    assert "B-BTC_USDT" in prompt
    # No wanted direction anywhere - not the reviewer wording, not an action menu.
    assert "wants to go" not in prompt
    assert '"action":"BUY|HOLD"' not in prompt
    assert '"action":"SELL|HOLD"' not in prompt
    # The new contract: the model decides AND quotes levels.
    assert '"action":"BUY|SELL|HOLD"' in prompt
    assert '"stop_loss":' in prompt and '"target":' in prompt
    # The reviewer prompt must not leak through either.
    assert "You do not generate signals" not in prompt
    assert "direction engine" in prompt


def test_decide_prompt_anchors_levels_to_snapshot_structure(monkeypatch):
    monkeypatch.setattr(S, "llm_mode", "decide")
    prompt = build_prompt("B-BTC_USDT", "SELL", {"price": 100.0})
    assert "swing_high" in prompt and "swing_low" in prompt
    assert "1.5x your stop distance" in prompt
    assert "absolute prices" in prompt


def test_parse_reads_decide_levels_and_aliases():
    d = parse_decision('{"action":"BUY","confidence":0.8,'
                       '"stop_loss":99.5,"target":104.0,"reason":"uptrend"}', price=100.0)
    assert d.action == "BUY" and d.stop == 99.5 and d.target == 104.0
    assert d.has_levels
    # The common aliases, because chat models drift off the contract.
    d = parse_decision('{"action":"SELL","confidence":0.9,"sl":101.5,"tp":98.0}', price=100.0)
    assert d.action == "SELL" and d.stop == 101.5 and d.target == 98.0


def test_parse_drops_levels_that_contradict_the_action():
    """A BUY whose stop sits ABOVE the entry is a typo, not a plan - keep the
    action, drop the geometry, let the engine fall back."""
    d = parse_decision('{"action":"BUY","confidence":0.8,'
                       '"stop_loss":105.0,"target":104.0}', price=100.0)
    assert d.action == "BUY" and not d.has_levels
    assert "contradicted" in d.reason
    d = parse_decision('{"action":"SELL","confidence":0.8,'
                       '"stop_loss":95.0,"target":110.0}', price=100.0)
    assert d.action == "SELL" and not d.has_levels


def test_parse_hold_reply_has_no_levels():
    d = parse_decision('{"action":"HOLD","confidence":0.6,'
                       '"stop_loss":0,"target":0,"reason":"chop"}', price=100.0)
    assert d.action == "HOLD" and not d.has_levels


def test_prose_reply_still_parses_without_levels():
    d = parse_decision("Momentum is strong, I would BUY here.", price=100.0)
    assert d.action == "BUY" and not d.has_levels


def test_decision_to_dict_carries_levels_only_when_present():
    assert "stop_loss" not in Decision("HOLD", 0.5).to_dict()
    out = Decision("BUY", 0.8, stop=99.0, target=104.0).to_dict()
    assert out["stop_loss"] == 99.0 and out["target"] == 104.0


# ------------------------------------------------- resolve_levels guardrails
def test_resolve_levels_clamped_keeps_in_band_levels(monkeypatch):
    monkeypatch.setattr(S, "llm_levels_mode", "clamped")
    # stop 1% below, target 4% above a 100 ref: in band, target clears fees.
    status, sd, td, note = llm_gate.resolve_levels(1, 100.0, 100.0, 99.0, 104.0)
    assert status == "ok"
    assert abs(sd - 1.0) < 0.01 or "fee floor" in note   # fee floor may widen
    assert abs(td - 4.0) < 1e-9


def test_resolve_levels_clamps_wild_stop_and_rejects_distant_target(monkeypatch):
    monkeypatch.setattr(S, "llm_levels_mode", "clamped")
    # stop 5% away -> clamped down to MAX_STOP_PCT (3%); target still fine.
    status, sd, td, note = llm_gate.resolve_levels(1, 100.0, 100.0, 95.0, 104.0)
    assert status == "ok" and abs(sd - 3.0) < 0.01 and "clamped down" in note
    # target 15% away is beyond LLM_MAX_TARGET_PCT -> fallback.
    status, sd, td, note = llm_gate.resolve_levels(1, 100.0, 100.0, 98.0, 115.0)
    assert status == "fallback" and "LLM_MAX_TARGET_PCT" in note


def test_resolve_levels_rejects_wrong_side_levels():
    """Sided-ness must be checked BEFORE distances are taken - abs() would
    silently accept a stop above the entry for a BUY."""
    status, sd, td, note = llm_gate.resolve_levels(1, 100.0, 100.0, 104.0, 99.0)
    assert status == "fallback" and "wrong sides" in note
    status, _, _, _ = llm_gate.resolve_levels(-1, 100.0, 100.0, 96.0, 105.0)
    assert status == "fallback"


def test_resolve_levels_falls_back_on_missing_levels():
    status, sd, td, note = llm_gate.resolve_levels(1, 100.0, 100.0, 0.0, 0.0)
    assert status == "fallback" and "no usable stop/target" in note
    status, sd, td, note = llm_gate.resolve_levels(0, 100.0, 100.0, 99.0, 104.0)
    assert status == "fallback"


def test_resolve_levels_target_below_fee_multiple_falls_back(monkeypatch):
    monkeypatch.setattr(S, "llm_levels_mode", "clamped")
    # stop 0.5% (above the fee floor), target 0.6% away - under 4x fees.
    status, sd, td, note = llm_gate.resolve_levels(1, 100.0, 100.0, 99.5, 100.6,
                                                   fee_rate=0.000885)
    assert status == "fallback" and "round-trip fees" in note


def test_resolve_levels_exact_mode_trusts_the_numbers(monkeypatch):
    monkeypatch.setattr(S, "llm_levels_mode", "exact")
    status, sd, td, note = llm_gate.resolve_levels(-1, 100.0, 100.2, 103.0, 95.0)
    assert status == "ok" and abs(sd - 3.0) < 1e-9 and abs(td - 5.0) < 1e-9
    # ...but geometry is still checked in exact mode.
    status, _, _, note = llm_gate.resolve_levels(1, 100.0, 100.0, 104.0, 99.0)
    assert status == "fallback" and "wrong sides" in note


# ------------------------------------------------- neutral decide snapshot
def test_snapshot_side_zero_is_neutral_but_carries_structure():
    import pandas as pd
    n = 120
    base = pd.DataFrame({
        "open": [100.0] * n, "high": [101.0] * n, "low": [99.0] * n,
        "close": [100.5] * n, "volume": [10.0] * n})
    snap = llm_gate.market_snapshot("B-BTC_USDT", 100.5, 1.5, base, None, side=0)
    em = snap.get("entry_metrics") or {}
    # Direction-aware metrics are not computed without a side.
    for absent in ("extension_atr", "room_to_swing_atr"):
        assert absent not in em
    assert "aligned_with_signal" not in (snap.get("htf") or {})
    # ...but the structure the decide prompt anchors stops to IS there.
    assert em.get("swing_high") == 101.0 and em.get("swing_low") == 99.0


# ------------------------------------------------- engine decide flow
@pytest.mark.parametrize("action,side_arg,should_trade", [
    ("BUY", 1, True),      # chat agrees with the trigger
    ("SELL", 1, True),     # chat REVERSES the trigger - that is decide mode
    ("SELL", -1, True),    # chat agrees with a SELL trigger
    ("HOLD", 1, False),    # no trade
])
def test_decide_mode_takes_the_chat_side(monkeypatch, action, side_arg, should_trade):
    monkeypatch.setattr(S, "llm_mode", "decide")
    levels = {"stop": 99.0, "target": 104.0} if action != "HOLD" else {}
    d = Decision(action, 0.9, "chat call", **levels)
    eng, st = _engine_with(d, monkeypatch)
    asyncio.run(eng._try_enter(st, side_arg, 0.5, "pine", "BUY" if side_arg > 0 else "SELL"))
    assert (st.pair in eng.positions) is should_trade
    if should_trade:
        pos = eng.positions[st.pair]
        assert pos.side == d.side
        if d.has_levels:
            # The model's geometry survived: a BUY has the stop below and the
            # target above, a SELL the mirror - regardless of the trigger side.
            if d.side > 0:
                assert pos.stop < pos.entry < pos.tp1
            else:
                assert pos.tp1 < pos.entry < pos.stop
    eng.store.close()


def test_decide_mode_reversal_is_logged(monkeypatch):
    monkeypatch.setattr(S, "llm_mode", "decide")
    d = Decision("SELL", 0.9, "exhausted", stop=101.5, target=96.0)
    eng, st = _engine_with(d, monkeypatch)
    asyncio.run(eng._try_enter(st, 1, 0.5, "pine", "BUY"))
    assert any("REVERSES" in l["msg"] for l in eng.logs)
    eng.store.close()


def test_decide_mode_low_confidence_is_skipped(monkeypatch):
    monkeypatch.setattr(S, "llm_mode", "decide")
    monkeypatch.setattr(S, "llm_min_confidence", 0.6)
    # Nov23: BUY uses llm_min_confidence_long; keep floors aligned for this test
    monkeypatch.setattr(S, "llm_min_confidence_long", 0.6)
    eng, st = _engine_with(Decision("BUY", 0.4, "hedging"), monkeypatch)
    asyncio.run(eng._try_enter(st, 1, 0.5, "pine", "BUY"))
    assert st.pair not in eng.positions
    assert any("below 0.6" in l["msg"] for l in eng.logs)
    eng.store.close()


def test_decide_mode_missing_levels_fall_back_to_atr(monkeypatch):
    monkeypatch.setattr(S, "llm_mode", "decide")
    monkeypatch.setattr(S, "llm_fallback_levels", True)
    eng, st = _engine_with(Decision("BUY", 0.9, "no levels quoted"), monkeypatch)
    asyncio.run(eng._try_enter(st, 1, 0.5, "pine", "BUY"))
    assert st.pair in eng.positions
    assert any("local ATR levels" in l["msg"] for l in eng.logs)
    eng.store.close()


def test_decide_mode_missing_levels_skip_when_fallback_disabled(monkeypatch):
    monkeypatch.setattr(S, "llm_mode", "decide")
    monkeypatch.setattr(S, "llm_fallback_levels", False)
    eng, st = _engine_with(Decision("BUY", 0.9, "no levels quoted"), monkeypatch)
    asyncio.run(eng._try_enter(st, 1, 0.5, "pine", "BUY"))
    assert st.pair not in eng.positions
    assert any("LLM_FALLBACK_LEVELS=false" in l["msg"] for l in eng.logs)
    eng.store.close()


def test_decide_mode_unusable_levels_fall_back(monkeypatch):
    """Levels that contradict the action were already dropped by the parser;
    resolve_levels then rejects what is left (here: wrong-sided raw numbers)
    and the engine falls back to the ATR geometry instead of trading nonsense."""
    monkeypatch.setattr(S, "llm_mode", "decide")
    monkeypatch.setattr(S, "llm_levels_mode", "clamped")
    d = Decision("BUY", 0.9, "nonsense levels")   # no levels -> engine fallback
    eng, st = _engine_with(d, monkeypatch)
    # Feed the engine raw unusable levels directly, bypassing the parser.
    asyncio.run(eng._open(st, 1, 0.5, mode="pine",
                          llm_levels={"stop": 200.0, "target": 1.0, "ref": 100.0}))
    assert st.pair in eng.positions
    pos = eng.positions[st.pair]
    assert pos.stop < pos.entry < pos.tp1      # ATR geometry, not the junk sent
    assert any("LLM levels unusable" in l["msg"] for l in eng.logs)
    eng.store.close()


def test_decide_mode_preveto_switch_filters_before_the_chat(monkeypatch):
    """The dashboard Pre-veto switch, ON: a snapshot that fails the numeric
    checks is skipped without a prompt, on the LOCAL trigger side."""
    monkeypatch.setattr(S, "llm_mode", "decide")
    monkeypatch.setattr(S, "llm_local_preveto", True)
    # bar range 2.5 ATR > the 2.0 veto bar
    eng, st = _engine_with(Decision("SELL", 0.95, "would trade"), monkeypatch)
    snap = {"entry_metrics": {"last_bar_range_atr": 2.5}}
    fired = llm_gate.local_vetoes(snap)
    assert fired and "bar_range" in fired
    eng.llm.note_local_veto(st.pair, "BUY", fired)
    assert eng.llm.vetoed == 1
    eng.store.close()
