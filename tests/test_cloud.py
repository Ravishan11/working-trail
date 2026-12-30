import asyncio, json, sys                                             # noqa: E401
from pathlib import Path
import pytest
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).parent)]
import report, run_once                                               # noqa: E401,E402
import test_trend                                                    # noqa: E402
from test_trend import D, TS, Fake, hist, make, small_positions      # noqa: E402,F401


def go(b, clock, **k):
    async def sleep(s): clock.t += s
    return asyncio.run(run_once.run(b, sleep, **k))


def test_second_run_same_morning_changes_nothing(tmp_path):
    b, clock, f = make(tmp_path, TS); assert go(b, clock); b.save(); report.write(b, tmp_path, True); cash = b.book.cash
    clock.t += 1800; again, c2, _ = make(tmp_path, clock.t, f); assert go(again, c2) and again.book.cash == cash and len(again.book.positions) == 1
    t = (tmp_path / "README.md").read_text(encoding="utf-8"); assert "BUY X" in t and "| X |" in t and (tmp_path / "charts/X.svg").exists()


def test_offline_gives_up_and_a_later_run_recovers(tmp_path):
    f = Fake(); f.fail = True; b, clock, _ = make(tmp_path, TS, f); assert not go(b, clock, wait=100); b.save(); report.write(b, tmp_path, False)
    assert "Problem" in (tmp_path / "README.md").read_text(encoding="utf-8"); f.fail = False; again, c2, _ = make(tmp_path, clock.t + 3600, f); assert go(again, c2) and again.book.positions


def test_days_missed_are_caught_up(tmp_path, monkeypatch):
    """No run for two days; the coin fell below its 10-day low on the first of them and must still be sold."""
    b, clock, f = make(tmp_path, TS); assert go(b, clock) and b.book.positions; b.save(); f.k = f.k + [90, 101]
    monkeypatch.setattr(test_trend, "D", D + 2); monkeypatch.setattr(test_trend, "hist", lambda cl, last=D + 2: hist(cl, last))
    again, c2, _ = make(tmp_path, TS + 2 * 86400 + 60, f); assert go(again, c2) and again.book.last_day == D + 2 and not again.book.positions
