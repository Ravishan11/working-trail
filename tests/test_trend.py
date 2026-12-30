import asyncio, json, sys                                            # noqa: E401
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bot as B, trend_core as T                                     # noqa: E401,E402
RULE = {"min_notional": 6.0, "step": 0.1, "min_qty": 0.1, "fee": 0.059}
D = 20000
wob = lambda n, base=100: [base + (i % 2) for i in range(n)]         # noqa: E731
def hist(cl, last=D): return [(last - len(cl) + 1 + i, float(x)) for i, x in enumerate(cl)]
TS = (D + 1) * 86400 + 300


@pytest.fixture(autouse=True)
def small_positions(monkeypatch, request):
    """One calm test coin would otherwise ask for more than the whole wallet."""
    if "minimum_order" not in request.node.name: monkeypatch.setattr(T, "RISK", 0.05)


def test_signals():
    assert T.signal(wob(40) + [105], False) == "buy" and T.signal(wob(40) + [100.5], False) == ""
    assert T.signal(wob(40) + [95], True) == "sell" and T.signal(wob(40) + [105], True) == ""
    assert T.signal(wob(20) + [105], False) == ""                    # not enough history to size it


def test_round_trip_money_adds_up():
    b = T.Book(1000); r = {"X": RULE}
    b.on_day(D, {"X": hist(wob(40) + [105])}, {"X": 105.0}, r, TS)
    assert "X" in b.positions; b.funding("X", 0.0001)
    b.on_day(D + 1, {"X": hist(wob(40) + [105, 95], D + 1)}, {"X": 95.0}, r, TS + 86400)
    assert not b.positions and b.trades[0]["net"] < 0 and b.equity() == pytest.approx(1000 + b.trades[0]["net"])


def test_same_day_never_runs_twice():
    b = T.Book(1000); h = {"X": hist(wob(40) + [105])}
    assert b.on_day(D, h, {"X": 105.0}, {"X": RULE}, TS) and b.on_day(D, h, {"X": 105.0}, {"X": RULE}, TS + 9) == []


def test_exit_missed_while_off_is_taken_later():
    b = T.Book(1000); r = {"X": RULE}
    b.on_day(D, {"X": hist(wob(40) + [105])}, {"X": 105.0}, r, TS)
    b.on_day(D + 2, {"X": hist(wob(40) + [105, 95, 101], D + 2)}, {"X": 101.0}, r, TS + 2 * 86400)
    assert not b.positions


def test_exit_checked_later_when_one_coin_had_no_data():
    b = T.Book(1000); r = {"X": RULE, "Y": RULE}
    b.on_day(D, {"X": hist(wob(40) + [105]), "Y": hist(wob(41))}, {"X": 105.0, "Y": 100.0}, r, TS)
    b.on_day(D + 1, {"X": hist(wob(40) + [105]), "Y": hist(wob(42), D + 1)}, {"X": 95.0, "Y": 100.0}, r, TS + 86400)
    assert "X" in b.positions
    b.on_day(D + 2, {"X": hist(wob(40) + [105, 95, 101], D + 2), "Y": hist(wob(43), D + 2)}, {"X": 101.0, "Y": 100.0}, r, TS + 2 * 86400)
    assert "X" not in b.positions


def test_late_or_paused_buys_are_skipped_but_exits_are_not():
    b = T.Book(1000)
    assert "SKIP" in b.on_day(D, {"X": hist(wob(40) + [105])}, {"X": 105.0}, {"X": RULE}, TS, allow_buy=False)[0] and not b.positions


def test_minimum_order_and_cash_limits():
    b = T.Book(100)
    assert b.size(100, 0.8, 20, RULE)[0] == 0 and b.size(100, 0.8, 5, RULE)[0] == pytest.approx(0.1)
    assert T.Book(100).size(100, 0.1, 1, RULE)[1] == "not enough free cash"


class Fake:
    def __init__(s): s.px, s.k, s.fail = 105.0, wob(40) + [105], False
    async def current_prices(s):
        if s.fail: raise RuntimeError("offline")
        return {"B-X_USDT": {"ls": s.px, "fr": 0.0001}}
    async def active_instruments(s, m): raise RuntimeError("list offline")
    async def instrument(s, p, m): return {"funding_frequency": s.every}
    every = 8
    async def candles(s, pair, a, b, res):
        return [{"time": d * 86400000, "close": c} for d, c in hist(s.k) + [(D + 1, 1.0)]]   # last one is today's, unfinished


def make(tmp, t, f=None):
    clock = type("C", (), {"t": t, "__call__": lambda s: s.t})(); f = f or Fake()
    return B.Bot(f, {"X": dict(RULE)}, tmp / "state.json", clock), clock, f


def test_live_bot_waits_then_buys_saves_and_restarts(tmp_path):
    b, clock, f = make(tmp_path, (D + 1) * 86400 + 30)
    asyncio.run(b.step()); assert not b.book.positions               # candle not settled yet
    clock.t += 200; asyncio.run(b.step()); assert b.book.positions["X"]["price"] == 105
    again, *_ = make(tmp_path, clock.t, f)
    assert again.book == b.book; asyncio.run(again.step()); assert len(again.book.positions) == 1 and again.book.cash == b.book.cash


def test_funding_every_8_hours_and_offline_is_safe(tmp_path):
    b, clock, f = make(tmp_path, TS); asyncio.run(b.step()); cash = b.book.cash
    clock.t = (D + 1) * 86400 + 2 * 28800 + 5; asyncio.run(b.step())
    assert cash - b.book.cash == pytest.approx(b.book.positions["X"]["qty"] * 105 * 0.0002)
    f.fail = True
    with pytest.raises(RuntimeError): asyncio.run(b.step())
    assert b.snapshot()["positions"]


def test_first_start_late_in_the_day_does_not_chase(tmp_path):
    b, *_ = make(tmp_path, (D + 1) * 86400 + 10 * 3600); asyncio.run(b.step()); assert not b.book.positions and b.book.last_day == D


def test_damaged_state_is_not_reset(tmp_path):
    (tmp_path / "state.json").write_text("{oops")
    with pytest.raises(json.JSONDecodeError): make(tmp_path, TS)


def test_no_order_placement_code():
    root = Path(B.__file__).parent
    for f in ("bot.py", "trend_core.py", "coindcx_client.py"): assert "orders/create" not in (root / f).read_text(encoding="utf-8")


def test_pick_coins_rules():
    h = {f"C{i}": [(D - 60 + d, 1.0, 100.0 + i) for d in range(61)] for i in range(30)}
    h["USDC"] = [(D - 60 + d, 1.0, 1e9) for d in range(61)]; h["NEW"] = [(D - 9 + d, 1.0, 1e9) for d in range(10)]; h["DEAD"] = [(D - 70 + d, 1.0, 1e9) for d in range(61)]
    assert T.pick_coins(h, D) == [f"C{i}" for i in range(29, 9, -1)]


def test_coin_off_the_list_is_kept_until_its_exit_but_not_bought():
    b = T.Book(1000); r = {"X": RULE, "Y": RULE}; h = {"X": hist(wob(40) + [105]), "Y": hist(wob(41))}
    b.on_day(D, h, {"X": 105.0, "Y": 100.0}, r, TS, buyable=["Y"]); assert not b.positions
    b.buy("X", 0.2, 105.0, 0.059, TS); b.on_day(D + 1, {"X": hist(wob(40) + [105, 95], D + 1)}, {"X": 95.0}, r, TS + 86400, buyable=["Y"]); assert not b.positions


class Market(Fake):
    """25 coins; X (held) is no longer traded much."""
    names = [f"C{i}" for i in range(25)] + ["X"]
    async def active_instruments(s, m): return [f"B-{c}_USDT" for c in s.names]
    async def current_prices(s): return {f"B-{c}_USDT": {"ls": 100.0, "v": 1 if c == "X" else 50 + i, "fr": 0} for i, c in enumerate(s.names)}
    async def instrument(s, p, m): return {"min_notional": 6, "quantity_increment": 0.1, "min_quantity": 0.1, "taker_fee": 0.059}
    async def candles(s, pair, a, b, res):
        i = s.names.index(pair[2:-5]); return [{"time": (D - 69 + d) * 86400000, "close": 100.0 + d % 2, "volume": 0.1 if pair == "B-X_USDT" else 10 + i} for d in range(70)]


def test_monthly_refresh_keeps_held_coin_and_survives_restart(tmp_path):
    b, clock, f = make(tmp_path, TS, Market()); b.book.buy("X", 0.2, 100.0, 0.059, TS - 86400); asyncio.run(b.step())
    assert len(b.coins) == 20 and "X" not in b.coins and "X" in b.rules and "X" in b.book.positions and "C24" in b.coins
    again, *_ = make(tmp_path, clock.t, f); assert again.coins == b.coins and again.rules == b.rules and again.month == b.month


def test_refresh_failure_keeps_old_list_and_still_trades(tmp_path):
    b, *_ = make(tmp_path, TS); asyncio.run(b.step()); assert b.coins == ["X"] and "X" in b.book.positions


def test_delisted_coin_is_written_off_after_three_days():
    b = T.Book(1000); r = {"X": RULE, "Y": RULE}; b.buy("X", 0.2, 100.0, 0.059, TS)
    for i in range(1, 4): b.on_day(D + i, {"X": [], "Y": hist(wob(41), D + i)}, {"Y": 100.0}, r, TS + i * 86400); assert ("X" in b.positions) == (i < 3)
    assert b.trades[0]["exit"] == pytest.approx(95, rel=1e-3)


def test_highest_point_is_kept_and_does_not_change_trades():
    b = T.Book(1000); b.buy("X", 1.0, 100.0, 0.059, TS)
    for x in (110.0, 104.0): b.mark({"X": x})
    p = b.positions["X"]; assert p["high"] == 110 and T.best_result(p) == pytest.approx(110 - p["entry"] - p["fees"])
    t = b.sell("X", 104.0, 0.059, TS + 9, "x"); assert t["high"] == 110 and t["best"] > t["net"]


def test_highs_missed_while_off_are_looked_up(tmp_path):
    b, clock, f = make(tmp_path, TS); asyncio.run(b.step()); del b.book.positions["X"]["high"]; b.save()      # as saved by the previous version
    async def rng(pair, a, z, res): return [{"time": (TS - 100) * 1000, "high": 999.0}, {"time": (TS + 300) * 1000, "high": 120.0}]
    f.candles_range = rng; again, clock2, _ = make(tmp_path, TS + 4000, f); asyncio.run(again.step()); assert again.book.positions["X"]["high"] == 120


@pytest.mark.parametrize("every,times", [(1, 16), (4, 4), (8, 2)])
def test_each_coin_pays_funding_on_its_own_hours(tmp_path, every, times):
    f = Fake(); f.every = every; b, clock, _ = make(tmp_path, TS, f); asyncio.run(b.step()); cash = b.book.cash
    clock.t = (D + 1) * 86400 + 16 * 3600 + 5; asyncio.run(b.step()); asyncio.run(b.step())
    assert cash - b.book.cash == pytest.approx(b.book.positions["X"]["qty"] * 105 * 0.0001 * times)


def test_old_saved_funding_clock_is_converted_without_a_charge(tmp_path):
    b, clock, f = make(tmp_path, TS); asyncio.run(b.step()); cash = b.book.cash
    b.last_funding = int(clock.t // 28800); b.charge_funding(); assert b.book.cash == cash and b.last_funding == int(clock.t // 3600)


class Patchy(Market):
    good = 5
    async def active_instruments(s, m): raise RuntimeError("off")
    async def candles(s, pair, a, b, res):
        k = await Market.candles(s, pair, a, b, res); i = s.names.index(pair[2:-5]); return k if i < s.good else k[:-1]


def test_waits_for_most_coins_then_acts(tmp_path):
    f = Patchy(); clock = type("C", (), {"t": TS, "__call__": lambda s: s.t})(); b = B.Bot(f, {f"C{i}": dict(RULE) for i in range(20)}, tmp_path / "s.json", clock)
    asyncio.run(b.step()); clock.t += 3600; asyncio.run(b.step()); assert b.book.last_day == 0        # 5 of 20 is not enough
    f.good = 17; clock.t += 61; asyncio.run(b.step()); assert b.book.last_day == D


def test_new_month_list_loads_before_that_mornings_buys(tmp_path):
    b, clock, f = make(tmp_path, (D + 1) * 86400 + 10, Market()); asyncio.run(b.step()); assert b.month == ""
    clock.t += 200; asyncio.run(b.step()); assert b.month and b.book.last_day == D and len(b.coins) == 20
