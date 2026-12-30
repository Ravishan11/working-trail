"""Position state and exit rules (pure logic, no I/O, easy to test).

Lifecycle:
  entry  -> stop at entry -/+ 1.5 ATR, TP1 at 1.5R
  TP1    -> close 50%, stop moves to breakeven + round-trip fee buffer
  after  -> remaining 50% trails at peak -/+ 2.0 ATR (ratchets only)
  always -> exit on closed bar beyond EMA50 (structural reversal),
            liquidation check on mark price

Astra_CNov10 adds mode "llm": the trade is managed by the PLAN the chat model
sent with its BUY/SELL (stop_loss, target, optional partial take-profit,
breakeven trigger, ATR trail and time stop). See _llm_exit_checks. Which of the
bot's own protections still run on top of that plan is LLM_PLAN_PROTECTIONS.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field, fields

from config import settings as S


@dataclass
class Position:
    pair: str
    side: int                 # +1 long, -1 short
    entry: float
    qty: float
    stop: float
    tp1: float
    atr: float
    leverage: int
    margin_inr: float
    liq_price: float
    risk_inr: float
    rate_at_entry: float
    fee_rate: float
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    initial_qty: float = 0.0
    initial_stop: float = 0.0
    tp1_done: bool = False
    peak: float = 0.0
    opened_at: float = field(default_factory=time.time)
    realized_inr: float = 0.0
    fees_inr: float = 0.0
    funding_inr: float = 0.0
    exit_value_usdt: float = 0.0   # sum(exit_price * qty) for avg exit
    closing: bool = False
    last_funding_slot: int = 0
    notes: list = field(default_factory=list)
    # "builtin" (TP1 50% + trail), or a chart-script mode managed as one full target
    # with a breakeven step at +1R: "pine" (EMA20/50 + RSI) or "ut" (UT Bot).
    # The mode is recorded at entry and NEVER changes. If SIGNAL_SOURCE is switched
    # while this position is open, it keeps being managed by the rules it was opened
    # under - see Engine._finalize_bar.
    mode: str = "builtin"
    be_trigger: float = 0.0        # chart modes: price at which the stop moves to breakeven
    be_done: bool = False
    signal_bar: int = 0            # bar open time (ms) of the signal that opened it
    lock_active: bool = False      # trailing profit lock armed
    # Nov25. size_mult scales EVERY fixed-dollar protection for this position (see
    # usd()): a trade sized 2x by LLM_SIZING=apply gets a 2x dollar stop, lock and
    # trail, so it makes the same decisions at the same prices as a 1x trade.
    size_mult: float = 1.0
    # Nov25: equity at entry / PROTECTION_REF_WALLET. The dollar protections are
    # written for a $100 reference wallet; this keeps them the same fraction of 1R
    # whatever the real balance is ($63 after losses, $250 after a top-up).
    # Fixed at entry so a running trade's protections never shift.
    wallet_scale: float = 1.0
    confidence: float = 0.0        # the model's confidence when the trade was opened
    llm_size: dict = field(default_factory=dict)   # ChatGPT's sizing suggestion + what it would have meant
    net_be_active: bool = False    # Nov25 breakeven step armed (stop at ~net breakeven)
    net_be_reported: bool = False
    locked_profit: float = 0.0     # net profit the current stop guarantees (approx., before slippage)
    locked_reported: float = 0.0   # last locked amount written to disk/log
    max_pnl: float = 0.0           # best whole-trade net P&L seen while open (after exit fee)
    min_pnl: float = 0.0           # worst whole-trade net P&L seen while open
    # Oct06 NullTradeFix. max_pnl/min_pnl used to start at 0.0 and only ever widen, so a
    # trade that was never net-positive still reported a best of exactly 0.0 - a value it
    # never actually had. They are now seeded from the first tick instead.
    pnl_seeded: bool = False
    loss_cap_active: bool = False
    dollar_stop_active: bool = False   # hard loss cap has tightened the physical stop
    # Price excursion since entry, in quote units, independent of fees. This is what the
    # early guard judges: fees are the cost of opening the trade, not evidence about it.
    max_fav_excursion: float = 0.0
    max_adv_excursion: float = 0.0
    # Oct19V1 exit quality. A stop is only worth the price it actually fills at, and
    # the difference between the two was invisible in the trade record: a -$3.00 cap
    # settling at -$4.95 looked identical to a stop that had simply been set wrong.
    # exit_slip_pct is signed so positive always means "worse than the trigger".
    exit_trigger_price: float = 0.0
    exit_slip_pct: float = 0.0
    exit_slip_cost_inr: float = 0.0
    # Astra_CNov10. The LLM trade plan (mode "llm" only; inert for every other mode).
    # tp1 above holds the plan's FINAL target and be_trigger its breakeven level, so
    # everything that already reads those two fields keeps working unchanged.
    partial_tp: float = 0.0        # price of the optional partial take-profit (0 = none)
    partial_frac: float = 0.0      # share of the position closed there (0..1)
    partial_done: bool = False
    trail_atr_mult: float = 0.0    # ATR trail distance once the trade has proved itself (0 = none)
    trail_active: bool = False
    max_hold_bars: int = 0         # time stop, in bars of TIMEFRAME_MIN (0 = none)
    trigger_source: str = ""       # local signal that paid for the prompt (pine / ut / builtin)
    plan_note: str = ""            # guardrail notes from llm_gate.resolve_plan, for the record
    # Nov25_fix: LLM live monitor state
    monitor_bars: int = 0          # closed bars seen while open
    monitor_last_at: float = 0.0   # last monitor ask timestamp
    monitor_count: int = 0         # how many times the LLM was asked on this trade
    monitor_note: str = ""         # last monitor reason / action
    monitor_giveback_peak: float = 0.0   # peak already asked about, so one give-back = one ask

    def __post_init__(self):
        if not self.initial_qty:
            self.initial_qty = self.qty
        if not self.initial_stop:
            self.initial_stop = self.stop
        if not self.peak:
            self.peak = self.entry

    @property
    def side_str(self) -> str:
        return "LONG" if self.side > 0 else "SHORT"

    def unrealized_usdt(self, price: float) -> float:
        return self.side * (price - self.entry) * self.qty

    def r_multiple(self) -> float:
        return self.realized_inr / self.risk_inr if self.risk_inr else 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Position":
        # Drop unknown keys so a database written by a newer/older build still loads.
        allowed = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in allowed})

    # ---------------------------------------------------------------- Oct06 helpers
    def stop_distance(self) -> float:
        """Original structural risk distance in price units (never zero)."""
        d = abs(self.entry - (self.initial_stop or self.stop))
        return d if d > 0 else abs(self.entry) * S.min_stop_pct / 100.0

    def round_trip_fee(self) -> float:
        """Approximate entry+exit fee for the position, in account currency."""
        rate = self.rate_at_entry or 1.0
        return 2 * self.entry * (self.initial_qty or self.qty) * self.fee_rate * rate

    def excursion(self, price: float) -> float:
        """Signed price movement in the trade's favour, in quote units."""
        return self.side * (price - self.entry)


# Modes managed as ONE full target with a breakeven step at +1R, as opposed to the
# built-in mode's partial-at-TP1-then-trail. Chart-script sources share this geometry:
# the signal decides direction and timing, the ATR stop/target decide the money.
SINGLE_TARGET_MODES = frozenset({"pine", "ut"})


def single_target(mode: str) -> bool:
    return mode in SINGLE_TARGET_MODES


# Astra_CNov10. Trades whose exits come from the LLM's own plan.
LLM_PLAN_MODE = "llm"


def llm_plan(mode: str) -> bool:
    return mode == LLM_PLAN_MODE


# Which bot-side protections run on an LLM-planned trade, by LLM_PLAN_PROTECTIONS.
# Liquidation is not in here: it is a fact of the exchange, not a setting, and it
# always fires.
_PLAN_PROTECTIONS = {
    "none": frozenset(),
    "safety": frozenset({"dollar_stop"}),
    # Nov24: the default. The Nov23 profit-lock tightening only reaches LLM-planned
    # trades if the lock actually runs on them; under "safety" it never did, which
    # is why just one trade ever closed as profit_lock_stop. The loss cap and the
    # failed-entry cut stay off: they would close the trade inside the model's own
    # stop, whereas the lock only acts once the trade is already in profit.
    "lock": frozenset({"dollar_stop", "profit_lock", "breakeven"}),
    "all": frozenset({"dollar_stop", "loss_cap", "profit_lock", "early_cut", "breakeven"}),
}


def protection_on(p: "Position", name: str) -> bool:
    """Is bot-side protection ``name`` live for this position?

    Every non-LLM mode keeps every protection exactly as before. An LLM-planned
    trade runs only the set chosen by LLM_PLAN_PROTECTIONS, because each of these
    can close or move the trade somewhere the plan did not put it:

      dollar_stop  hard -$X net ceiling            (in "lock", "safety" and "all")
      loss_cap     never-positive loss cap
      profit_lock  ratcheting net-profit lock      (in "lock", the Nov24 default, and "all")
      early_cut    failed-entry cut
    """
    if not llm_plan(p.mode):
        return True
    return name in _PLAN_PROTECTIONS.get(S.llm_plan_protections, _PLAN_PROTECTIONS["lock"])


def tp1_price(entry: float, stop: float, side: int) -> float:
    return entry + side * S.tp1_r * abs(entry - stop)


def breakeven_price(entry: float, side: int, fee_rate: float) -> float:
    """Entry shifted by round-trip fees so a stop-out here nets ~zero."""
    return entry * (1 + side * 2 * fee_rate * 1.05)


def net_profit_at(p: Position, price: float) -> float:
    """Whole-trade net P&L (account currency) if the rest were closed at `price`:
    realized so far (entry fee, partials, funding) + open P&L - exit fee."""
    rate = p.rate_at_entry or 1.0
    return p.realized_inr + (p.side * (price - p.entry) * p.qty - price * p.qty * p.fee_rate) * rate


def price_for_net(p: Position, net: float) -> float:
    """Exit price at which the whole trade nets exactly `net` after the exit fee."""
    rate = p.rate_at_entry or 1.0
    target = (net - p.realized_inr) / rate          # needed from the open part, in USDT
    return (p.side * target + p.entry * p.qty) / (p.qty * (1 - p.side * p.fee_rate))


def usd(p: Position, value: float) -> float:
    """A fixed-dollar setting, scaled to this position's size and wallet (Nov25).

    The dollar protections were tuned for a normal-size trade. A position sized
    k times bigger moves k times as many dollars per tick, so its stop, lock,
    trail and caps must be k times bigger too, or a 2x trade would hit the same
    -$0.30 after half the price move. With size_mult = 1 nothing changes."""
    m = p.size_mult if p.size_mult and p.size_mult > 0 else 1.0
    w = p.wallet_scale if p.wallet_scale and p.wallet_scale > 0 else 1.0
    return value * m * w


def lock_levels(p: Position) -> tuple[float, float]:
    """Effective (activation level, trail gap) in account currency.

    Oct06 NullTradeFix. The configured fixed dollars are a FLOOR, not the whole story:

      activation = max(PROFIT_LOCK_MIN,
                       PROFIT_LOCK_MIN_R    x planned risk,
                       PROFIT_LOCK_FEE_MULT x round-trip fee)
      gap        = max(PROFIT_LOCK_TRAIL_GAP, PROFIT_LOCK_TRAIL_GAP_R x planned risk)

    The fee term is what stops the bot banking +$0.75 winners on an instrument whose
    round trip costs $2.16. The risk term is what keeps the lock meaningful when the
    wallet grows, since a fixed $1 is 0.1R at $1,000 and 0.01R at $10,000.
    """
    if S.protection_dollar_mode:
        # Oct12_V3. The panel is labelled in dollars, so the dollars are the setting.
        # Nothing scales them.
        return usd(p, S.profit_lock_min), usd(p, S.profit_lock_gap)
    risk = abs(p.risk_inr) or 0.0
    fee = p.round_trip_fee()
    activation = max(usd(p, S.profit_lock_min),
                     S.profit_lock_min_r * risk,
                     S.profit_lock_fee_mult * fee)
    gap = max(usd(p, S.profit_lock_gap), S.profit_lock_gap_r * risk)
    return activation, gap


def protection_balance(risk: float, fee: float) -> dict:
    """What the protection settings imply about the win rate you need.

    The first thing the profit lock ever protects, against the worst an unproven
    trade can lose, gives the break-even win rate:

        required = worst_loss / (worst_loss + protected)

    In dollar mode both sides are literal settings, so this is exact. In R mode the
    early cut is a fraction of stop distance, so risk is used as the stand-in.

    A protected amount far below the max loss needs a win rate no 15-minute signal
    reaches. This is the arithmetic behind the Oct06 "reward and risk are symmetric"
    test, surfaced so it can be shown live instead of only failing in CI.
    """
    if S.protection_dollar_mode:
        protected = S.profit_lock_min
        worst = abs(S.early_loss_cut_net) if S.early_loss_guard_enabled else abs(S.loss_cap_net)
    else:
        protected = max(S.profit_lock_min, S.profit_lock_min_r * risk, S.profit_lock_fee_mult * fee)
        worst = (S.early_cut_r * risk) + fee if S.early_loss_guard_enabled else abs(S.loss_cap_net)
    total = worst + protected
    return {"protected": protected, "worst_loss": worst,
            "required_win_rate": (worst / total) if total > 0 else 0.0}


def update_profit_lock(p: Position) -> bool:
    """Ratchet NET-profit protection without turning the lock into a TP.

    Fix1 semantics:
    * ``profit_lock_min`` is now the activation/protected-profit level the dashboard
      promises. As soon as best NET reaches it, protection starts.
    * A small 25% headroom (capped by the configured trail gap) prevents an instant
      same-tick exit at the exact activation price. As the trade earns that headroom,
      the full configured minimum becomes protected.
    * At ``profit_lock_min + profit_lock_gap`` the normal best-minus-gap trail takes
      over. Stops only tighten; they never loosen.
    """
    if not S.profit_lock_enabled or p.qty <= 0 or not protection_on(p, "profit_lock"):
        return False
    best = net_profit_at(p, p.peak)
    activation, gap = lock_levels(p)

    if S.protection_dollar_mode:
        # Oct19V1. The Oct18 rule was "protected = best - gap, and only once that
        # reaches activation", so the lock did not arm until best covered
        # activation + gap. With the shipped $1.00 / $1.50 that meant nothing was
        # protected below +$2.50: a live BTC short peaked at +$1.90 with no lock
        # armed and was closed at -$0.78. The dashboard said "$1.00 initial
        # protected NET" and the trade proved it was not.
        #
        # Now the arming test is activation + a small buffer, and the first thing
        # ever protected is still exactly activation. The buffer is only there so
        # the lock cannot arm at the current price and stop the trade out on the
        # same tick - that would make it a take-profit, not a lock. Above
        # activation + gap the ordinary best-minus-gap trail takes over, so the
        # behaviour for large winners is unchanged.
        #
        #   min $1.00, gap $0.50, buffer $0.25
        #     best 1.20 -> not armed
        #     best 1.25 -> protects 1.00
        #     best 1.60 -> protects 1.10
        #     best 3.84 -> protects 3.34   (was 2.34 with the Oct18 gap of 1.50)
        buffer = min(max(0.0, usd(p, S.profit_lock_arm_buffer)), max(0.0, gap))
        # Tolerance, not cosmetics: net_profit_at(price_for_net(x)) can land ~1e-15
        # below x, so an exact >= comparison refuses to arm at precisely the
        # threshold. Caught by auditing a long, where the rounding fell the wrong
        # way; the short armed fine, which is why a one-sided test missed it.
        if best < activation + buffer - 1e-9:
            return False
        lock = max(best - gap, activation)
        new_stop = price_for_net(p, lock)
        if not (new_stop > p.stop if p.side > 0 else new_stop < p.stop):
            return False
        p.stop, p.lock_active, p.locked_profit = new_stop, True, lock
        return True

    candidates = []

    # Start protection at the effective activation level instead of waiting for
    # activation + gap. A small headroom stops the activation price from becoming an
    # instant same-tick take-profit; as the trade earns that headroom the full level
    # is protected.
    if best >= activation:
        headroom = min(max(0.0, gap), max(0.05, activation * 0.25))
        candidates.append(max(0.0, min(activation, best - headroom)))

    # Keep the Sept29 floor as a compatibility backstop for unusual custom settings.
    if best >= usd(p, S.profit_floor_trigger_net):
        candidates.append(max(0.0, usd(p, S.profit_floor_net)))

    # Dynamic trail takes over once the winner has enough room.
    if best >= activation + gap:
        candidates.append(best - gap)
    if not candidates:
        return False

    lock = max(candidates)
    new_stop = price_for_net(p, lock)
    tighter = new_stop > p.stop if p.side > 0 else new_stop < p.stop
    if not tighter:
        return False
    p.stop = new_stop
    p.lock_active = True
    p.locked_profit = lock
    return True


def loss_cap_applies(p: Position) -> bool:
    """Is the hard loss cap live for this trade right now?

    Only while the trade has NEVER been net-positive. ``max_pnl`` is whole-trade net
    P&L after both fees, so it starts out slightly negative (the round trip is sunk at
    entry) and only crosses zero once price has paid for the trade. A trade that has
    been above water at least once has proved something, and is handed back to the
    normal stop / breakeven / profit-lock machinery untouched.
    """
    if not S.loss_cap_enabled or p.qty <= 0 or S.loss_cap_net <= 0:
        return False
    if not protection_on(p, "loss_cap"):
        return False
    # Currency/size sanity. The cap is an absolute amount in account currency; if it is
    # a negligible fraction of this position's planned risk it is not a cap at all, it
    # is a hair-trigger that would close the trade on noise. Stand down instead.
    risk = abs(p.risk_inr)
    if risk > 0 and S.loss_cap_min_r > 0 and usd(p, S.loss_cap_net) < S.loss_cap_min_r * risk:
        return False
    return p.max_pnl < 0.0


def dollar_stop_price(p: Position) -> float:
    """Price at which whole-trade NET equals exactly -STOP_LOSS_NET."""
    return price_for_net(p, -abs(usd(p, S.stop_loss_net)))


def apply_dollar_stop(p: Position) -> bool:
    """Pull the resting stop in to the dollar stop, if that is the tighter of the two.

    Same reasoning as the loss cap: moving the real stop - not just watching ticks -
    is what makes the limit hold through a gap, a dropped feed or a restart, because
    the level is persisted with the position and honoured by the reconciler.

    Unlike the cap this has no "never been positive" condition. A $3 stop means the
    trade cannot settle worse than -$3 net at any point in its life.
    """
    if not S.stop_loss_net_enabled or p.closing or p.qty <= 0:
        return False
    if not protection_on(p, "dollar_stop"):
        return False
    new_stop = dollar_stop_price(p)
    tighter = new_stop > p.stop if p.side > 0 else new_stop < p.stop
    if not tighter:
        return False
    p.stop = new_stop
    p.dollar_stop_active = True
    return True


def dollar_stop_triggered(p: Position, now_net: float) -> bool:
    """True once whole-trade NET has reached -STOP_LOSS_NET.

    Oct19V1: the comparison carries the same 1e-9 tolerance the profit lock has.
    ``apply_dollar_stop`` parks the resting stop at exactly ``price_for_net(-X)``,
    and ``net_profit_at`` of that price can land a float hair ABOVE -X. A bare
    ``<=`` then reads false on the very tick the stop price is touched, so
    ``_exit_checks`` picks the trade up instead and files it as a plain
    ``stop_loss``. The money was identical, but the trade log named the wrong
    rule - which is exactly what made a live CL short look like a structural
    stop-out when the dollar stop was what actually fired.
    """
    if not S.stop_loss_net_enabled or not protection_on(p, "dollar_stop"):
        return False
    return now_net <= -abs(usd(p, S.stop_loss_net)) + 1e-9


def apply_loss_cap(p: Position) -> bool:
    """Tighten the physical stop to the price that nets exactly -LOSS_CAP_NET.

    Moving the real stop (rather than only watching ticks) is what makes the cap hold
    through a gap or a dropped feed: the level is persisted with the position and is
    honoured by the restart reconciler too. Stops only ever tighten, so if the trade's
    own structural stop already risks less than the cap, nothing happens.
    """
    if not loss_cap_applies(p):
        return False
    new_stop = price_for_net(p, -abs(usd(p, S.loss_cap_net)))
    tighter = new_stop > p.stop if p.side > 0 else new_stop < p.stop
    if not tighter:
        return False
    p.stop = new_stop
    p.loss_cap_active = True
    return True


def loss_cap_triggered(p: Position, now_net: float) -> bool:
    """True when a never-positive trade has reached the capped loss, charges included."""
    if not loss_cap_applies(p):
        return False
    return now_net <= -abs(usd(p, S.loss_cap_net)) + 1e-9   # see dollar_stop_triggered


def early_cut_triggered(p: Position, ltp: float, now_net: float) -> bool:
    """Cut only entries that never showed any sign of working.

    Oct06 NullTradeFix. The Oct05 version compared whole-trade NET P&L (fees included)
    against a fixed dollar amount. Because the round-trip fee was already sunk the
    moment the position opened, most of that budget was gone before price moved:
    a $3.00 cut against a $2.16 fee left $0.84 of price room on a stop worth ~$10,
    so trades were closed after 20 seconds having moved 0.05% - noise, not a failed
    thesis. Seven consecutive losses in the Oct06 session were this and nothing else.

    The default mode now measures ADVERSE PRICE EXCURSION as a fraction of the trade's
    own stop distance, and proof-of-life as favourable excursion on the same scale, so
    the guard is immune to the fee schedule and to account size. Grace is counted in
    bars as well as seconds, because a 15-minute strategy says nothing in 20 seconds.
    """
    if not S.early_loss_guard_enabled or not protection_on(p, "early_cut"):
        return False
    if max(0.0, time.time() - p.opened_at) < S.early_grace_sec:
        return False

    if S.protection_dollar_mode or S.early_cut_mode == "net":
        # Dollar mode: the panel says "cut near -$3.00" and "proved after +$0.50",
        # so those are compared against whole-trade NET, exactly as written.
        # Read the warning in the docstring above before lowering the cut figure:
        # the round-trip fee is sunk at entry and comes out of this budget.
        return p.max_pnl < usd(p, S.early_proof_net) and now_net <= -abs(usd(p, S.early_loss_cut_net))

    dist = p.stop_distance()
    proved = p.max_fav_excursion >= S.early_proof_r * dist
    failing = p.max_adv_excursion >= S.early_cut_r * dist
    return (not proved) and failing


def update_net_breakeven(p: Position) -> bool:
    """Nov25 breakeven step (BREAKEVEN_STEP_ENABLED, off by default).

    The Nov24 live day had two losers that reached +$0.088 and +$0.074 - just
    short of the profit lock arming at +$0.092 - and then rode all the way to the
    -$0.30 dollar stop. Between "slightly green" and "lock armed" nothing
    protected a trade. This step closes that gap: once best NET reaches
    BREAKEVEN_TRIGGER_NET, the stop moves to the price that nets
    BREAKEVEN_LOCK_NET (0 = all fees paid, nothing gained).

    Same contract as the lock: the stop only ever tightens, and the trigger sits
    above the lock level so arming can never exit on the same tick. Once the
    profit lock arms above it, the lock owns the stop. Returns True when it
    first arms (so the engine saves the moved stop).
    """
    if not S.breakeven_step_enabled or p.qty <= 0 or p.net_be_active or p.lock_active:
        return False
    if not protection_on(p, "breakeven"):
        return False
    best = net_profit_at(p, p.peak)
    if best < usd(p, S.breakeven_trigger_net) - 1e-9:
        return False
    new_stop = price_for_net(p, usd(p, S.breakeven_lock_net))
    if not (new_stop > p.stop if p.side > 0 else new_stop < p.stop):
        return False                   # the trade's own stop is already at least this good
    p.stop, p.net_be_active = new_stop, True
    return True


def check_tick(p: Position, ltp: float, mark: float) -> str | None:
    """Called on every live trade. Returns an action or None."""
    if p.closing or ltp <= 0:
        return None
    if p.side > 0:
        p.peak = max(p.peak, ltp)
    else:
        p.peak = min(p.peak, ltp)
    now_net = net_profit_at(p, ltp)
    # Seed from the first observed value so a trade that was never net-positive does
    # not report a best of exactly 0.0 (an excursion it never actually made).
    if not p.pnl_seeded:
        p.max_pnl = p.min_pnl = now_net
        p.pnl_seeded = True
    p.max_pnl = max(p.max_pnl, now_net)
    p.min_pnl = min(p.min_pnl, now_net)
    exc = p.excursion(ltp)
    p.max_fav_excursion = max(p.max_fav_excursion, exc)
    p.max_adv_excursion = max(p.max_adv_excursion, -exc)
    m = mark or ltp
    if (p.side > 0 and m <= p.liq_price) or (p.side < 0 and m >= p.liq_price):
        return "liquidation"

    # Hard dollar stop. First of all the exits: it is the outer limit on the trade and
    # nothing may settle worse than it. Also pushed into the resting stop price.
    apply_dollar_stop(p)
    if dollar_stop_triggered(p, now_net):
        return "stop_loss_net"

    # Hard loss cap. Evaluated before every other exit so a never-positive trade can
    # never settle worse than LOSS_CAP_NET. apply_loss_cap also tightens the resting
    # stop, so the cap survives a restart or a lost tick stream.
    apply_loss_cap(p)
    if loss_cap_triggered(p, now_net):
        return "loss_cap"

    update_profit_lock(p)
    if p.lock_active and ((p.side > 0 and ltp <= p.stop) or (p.side < 0 and ltp >= p.stop)):
        return "profit_lock_stop"

    update_net_breakeven(p)
    if p.net_be_active and ((p.side > 0 and ltp <= p.stop) or (p.side < 0 and ltp >= p.stop)):
        return "breakeven_net_stop"

    if early_cut_triggered(p, ltp, now_net):
        return "failed_entry_cut"

    action = _exit_checks(p, ltp)
    if p.lock_active and action == "breakeven":
        p.be_done = True               # lock already sits above breakeven
        action = None
    # Nov24: the step was a hard-coded $0.25, sized for a $1,000 wallet. On $100 the
    # lock arms at $0.08 and rarely moves $0.25, so a locked stop was never saved and
    # a restart lost it. The FIRST arming is now always reported, and later moves are
    # throttled to LOCK_REPORT_STEP_NET (scaled with the wallet like every $ value).
    if action is None and p.net_be_active and not p.net_be_reported and not p.lock_active:
        p.net_be_reported = True
        return "lock_moved"            # engine saves the breakeven stop
    if action is None and p.lock_active and (
            (p.locked_reported == 0 and p.locked_profit > 0)
            or p.locked_profit - p.locked_reported >= max(0.0, usd(p, S.lock_report_step_net))):
        return "lock_moved"            # engine logs + saves (throttled to the step)
    return action


def _exit_checks(p: Position, ltp: float) -> str | None:
    if llm_plan(p.mode):
        return _llm_exit_checks(p, ltp)
    if single_target(p.mode):
        if (p.side > 0 and ltp <= p.stop) or (p.side < 0 and ltp >= p.stop):
            return "breakeven_stop" if p.be_done else "stop_loss"
        if (p.side > 0 and ltp >= p.tp1) or (p.side < 0 and ltp <= p.tp1):
            return "target"
        if not p.be_done and p.be_trigger and ((p.side > 0 and ltp >= p.be_trigger) or
                                               (p.side < 0 and ltp <= p.be_trigger)):
            return "breakeven"
        return None
    if (p.side > 0 and ltp <= p.stop) or (p.side < 0 and ltp >= p.stop):
        if not p.tp1_done:
            return "stop_loss"
        be = breakeven_price(p.entry, p.side, p.fee_rate)
        return "trailing_stop" if p.side * (p.stop - be) > 1e-12 else "breakeven_stop"
    if not p.tp1_done and ((p.side > 0 and ltp >= p.tp1) or (p.side < 0 and ltp <= p.tp1)):
        return "tp1"
    return None


def on_tp1_filled(p: Position) -> None:  # stop only ever tightens (max/min below)
    p.tp1_done = True
    be = breakeven_price(p.entry, p.side, p.fee_rate)
    p.stop = max(p.stop, be) if p.side > 0 else min(p.stop, be)


def update_trail(p: Position, atr_value: float) -> bool:
    """Ratchet the trailing stop on bar close. Returns True if it moved."""
    if atr_value > 0:
        p.atr = atr_value
    if not p.tp1_done:
        return False
    cand = p.peak - p.side * S.trail_atr_mult * p.atr
    new = max(p.stop, cand) if p.side > 0 else min(p.stop, cand)
    if new != p.stop:
        p.stop = new
        return True
    return False


# ---------------------------------------------------------------- Astra_CNov10 LLM plan
def _hit(p: Position, ltp: float, level: float) -> bool:
    """Price has reached a FAVOURABLE level (target, partial, breakeven trigger)."""
    return level > 0 and ((p.side > 0 and ltp >= level) or (p.side < 0 and ltp <= level))


def _stop_hit(p: Position, ltp: float) -> bool:
    return (p.side > 0 and ltp <= p.stop) or (p.side < 0 and ltp >= p.stop)


def plan_expired(p: Position, now: float | None = None) -> bool:
    """The plan's time stop: max_hold_bars bars of TIMEFRAME_MIN since entry.

    Measured in wall-clock time from opened_at rather than counted bar by bar, so
    it survives a restart and a dropped feed without any extra state.
    """
    if p.max_hold_bars <= 0:
        return False
    held = (now if now is not None else time.time()) - p.opened_at
    return held >= p.max_hold_bars * S.timeframe_min * 60


def _llm_exit_checks(p: Position, ltp: float) -> str | None:
    """Exit rules for a trade opened on the LLM's plan. Order matters:

      1. stop        - the plan's stop, or wherever breakeven / the trail moved it
      2. target      - the plan's final target, closes everything left
      3. partial     - the optional partial take-profit (engine closes partial_frac)
      4. breakeven   - the plan's breakeven trigger (engine moves the stop)
      5. time stop   - the plan's max_hold_bars
    """
    if _stop_hit(p, ltp):
        be = breakeven_price(p.entry, p.side, p.fee_rate)
        beyond_be = p.side * (p.stop - be) > 1e-12
        if p.trail_active and beyond_be:
            return "trailing_stop"
        if p.be_done or beyond_be:
            return "breakeven_stop"
        return "stop_loss"
    if _hit(p, ltp, p.tp1):
        return "target"
    if not p.partial_done and p.partial_frac > 0 and _hit(p, ltp, p.partial_tp):
        return "tp1"
    if not p.be_done and _hit(p, ltp, p.be_trigger):
        return "breakeven"
    if plan_expired(p):
        return "time_stop"
    return None


def trail_armed(p: Position) -> bool:
    """The plan's ATR trail starts once the trade has proved itself: after the
    partial fills or the stop has gone to breakeven. A plan with neither step
    trails from entry, because the trail is then the only management it asked for."""
    if p.trail_atr_mult <= 0:
        return False
    if p.partial_frac <= 0 and p.be_trigger <= 0:
        return True
    return p.partial_done or p.be_done


def on_partial_filled(p: Position) -> None:
    """Partial take-profit done. The stop is NOT moved here: if the plan wanted
    breakeven at that point it says so with breakeven_at, and is followed as sent."""
    p.partial_done = True
    if trail_armed(p):
        p.trail_active = True


def update_plan_trail(p: Position, atr_value: float) -> bool:
    """Ratchet the plan's ATR trail on bar close. Stops only ever tighten."""
    if atr_value > 0:
        p.atr = atr_value
    if not trail_armed(p) or p.atr <= 0:
        return False
    p.trail_active = True
    cand = p.peak - p.side * p.trail_atr_mult * p.atr
    new = max(p.stop, cand) if p.side > 0 else min(p.stop, cand)
    if new != p.stop:
        p.stop = new
        return True
    return False


def plan_summary(p: Position) -> str:
    """One line for the OPEN log and the trade record."""
    parts = [f"SL {p.stop:.6g}", f"Target {p.tp1:.6g}"]
    if p.partial_frac > 0 and p.partial_tp > 0:
        parts.append(f"partial {p.partial_frac * 100:.0f}% @ {p.partial_tp:.6g}")
    if p.be_trigger > 0:
        parts.append(f"BE at {p.be_trigger:.6g}")
    if p.trail_atr_mult > 0:
        parts.append(f"trail {p.trail_atr_mult:g} ATR")
    if p.max_hold_bars > 0:
        parts.append(f"time stop {p.max_hold_bars} bars")
    return " | ".join(parts)


# ---------------------------------------------------------------- Nov25_fix: dynamic levels + monitor

def stop_on_safe_side(p: Position, stop: float, ltp: float) -> bool:
    """A resting stop must be below price for a long and above it for a short.
    Anything else is an immediate market exit. No known price means not safe."""
    return ltp > 0 and p.side * (ltp - stop) > 0


def structure_stop_candidate(p: Position, swing_hi: float, swing_lo: float,
                             atr: float, buffer_atr: float = 0.15,
                             ltp: float | None = None) -> float | None:
    """Propose a tighter stop behind the newest favourable swing.

    Longs: stop just under swing_lo. Shorts: just over swing_hi.
    Returns None when the candidate is not tighter than the current stop or
    when price has not yet moved enough in favour (DYNAMIC_STRUCTURE_MIN_R).
    Fix3: a stop beyond entry is allowed - that is what locks in profit. What it
    may not do is sit at or through the current price (ltp, when given).
    """
    if not S.dynamic_structure_stop or p.qty <= 0:
        return None
    risk = abs(p.entry - (p.initial_stop or p.stop))
    if risk <= 0:
        return None
    fav = p.side * (p.peak - p.entry)
    if fav < S.dynamic_structure_min_r * risk:
        return None
    buf = max(0.0, atr) * buffer_atr
    if p.side > 0:
        if swing_lo <= 0:
            return None
        cand = swing_lo - buf
    else:
        if swing_hi <= 0:
            return None
        cand = swing_hi + buf
    if ltp is not None and not stop_on_safe_side(p, cand, ltp):
        return None
    return cand if p.side * (cand - p.stop) > 0 else None


def apply_structure_stop(p: Position, swing_hi: float, swing_lo: float,
                         atr: float, ltp: float | None = None) -> bool:
    """Tighten stop from structure when allowed. Stops only tighten."""
    cand = structure_stop_candidate(p, swing_hi, swing_lo, atr, ltp=ltp)
    if cand is None:
        return False
    p.stop = cand
    p.notes.append(f"structure_stop→{cand:.6g}")
    return True


def apply_monitor_adjustment(p: Position, action: str, *,
                             new_stop: float = 0.0,
                             new_target: float = 0.0,
                             partial_pct: float = 0.0,
                             reason: str = "",
                             ltp: float | None = None) -> str | None:
    """Apply a ChatGPT monitor decision under hard safety rules.

    Allowed actions (case-insensitive):
      HOLD          - no change
      TIGHTEN_STOP  - move stop only if tighter, and only if it stays on the
                      safe side of the current price (ltp; the engine passes it)
      MOVE_TARGET   - move target further in favour only (never closer)
      PARTIAL       - request a partial close of partial_pct (10-90); engine executes
      EXIT          - request full close; engine executes as monitor_exit

    Returns an engine action string ("partial_monitor", "monitor_exit",
    "lock_moved") or None when only the resting levels changed / HOLD.
    """
    act = (action or "HOLD").strip().upper()
    p.monitor_count += 1
    p.monitor_last_at = time.time()
    p.monitor_note = (reason or act)[:200]

    if act in ("HOLD", "NONE", ""):
        return None

    if act == "EXIT":
        return "monitor_exit"

    if act == "PARTIAL":
        pct = partial_pct if partial_pct > 0 else 50.0
        if pct <= 1.0:
            pct *= 100.0
        pct = min(max(pct, 10.0), 90.0)
        # Stash the requested share on the position for the engine to read.
        p.partial_frac = pct / 100.0
        p.partial_tp = p.peak if p.peak else p.entry   # fill at market via engine
        p.partial_done = False
        return "partial_monitor"

    if act == "TIGHTEN_STOP" and new_stop > 0:
        tighter = (new_stop > p.stop) if p.side > 0 else (new_stop < p.stop)
        # A stop at or through the current price would be a disguised market exit;
        # the model has EXIT for that, so such a level is ignored.
        if tighter and (ltp is None or stop_on_safe_side(p, new_stop, ltp)):
            p.stop = new_stop
            p.notes.append(f"monitor_stop→{new_stop:.6g}")
            return "lock_moved"
        return None

    if act == "MOVE_TARGET" and new_target > 0:
        # Only extend the target in the trade's favour (further from entry).
        further = (new_target > p.tp1) if p.side > 0 else (new_target < p.tp1)
        if further and p.side * (new_target - p.entry) > 0:
            p.tp1 = new_target
            p.notes.append(f"monitor_target→{new_target:.6g}")
            return "lock_moved"
        return None

    return None


def monitor_due(p: Position, adverse_r_now: float = 0.0) -> bool:
    """Should the LLM be asked about this open position right now?"""
    if not S.llm_monitor_enabled or p.qty <= 0 or p.closing:
        return False
    # Rate limit
    if p.monitor_last_at and (time.time() - p.monitor_last_at) < S.llm_monitor_min_sec:
        return False
    # Bar cadence
    if p.monitor_bars > 0 and p.monitor_bars % max(1, S.llm_monitor_every_bars) == 0:
        return True
    # Adverse give-back from peak
    if S.llm_monitor_adverse_r > 0 and adverse_r_now >= S.llm_monitor_adverse_r:
        return True
    return False


def giveback_due(p: Position, ltp: float) -> bool:
    """Between bars: has the trade just given back LLM_MONITOR_ADVERSE_R from its peak?
    Asked once per peak, or a trade sitting below it would spend a prompt every 90s."""
    if not S.llm_monitor_enabled or S.llm_monitor_adverse_r <= 0 or p.qty <= 0 or p.closing or ltp <= 0:
        return False
    if p.monitor_giveback_peak == p.peak or time.time() - p.monitor_last_at < S.llm_monitor_min_sec:
        return False
    return adverse_r_from_peak(p, ltp) >= S.llm_monitor_adverse_r


def adverse_r_from_peak(p: Position, ltp: float) -> float:
    """How much of the original risk has been given back from the peak, in R."""
    risk = abs(p.entry - (p.initial_stop or p.stop))
    if risk <= 0:
        return 0.0
    peak_fav = p.side * (p.peak - p.entry)
    now_fav = p.side * (ltp - p.entry)
    giveback = max(0.0, peak_fav - now_fav)
    return giveback / risk
