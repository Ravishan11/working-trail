"""One cloud run: do today's check if it is still due, save the wallet, rewrite the report. PAPER only.
    python run_once.py --check    only test that CoinDCX answers from here; changes nothing"""
import asyncio, json, logging, sys, time                              # noqa: E401
from pathlib import Path
import report
from bot import BUY_WINDOW, SETTLE, Bot
from coindcx_client import CoinDCXClient
HERE = Path(__file__).resolve().parent
WAIT = 8 * 60                    # give up after this; the next scheduled run tries again


async def check(client, rules):
    px = await client.current_prices(); now = int(time.time()); ok = 0
    for c in list(rules)[:5]:
        k = await client.candles(f"B-{c}_USDT", now - 60 * 86400, now, "1D"); i = await client.instrument(f"B-{c}_USDT", "USDT"); ok += len(k) > 50 and bool(i.get("taker_fee"))
    live = await client.active_instruments("USDT")
    print(f"CoinDCX answers from here: {len(px)} prices, {len(live)} markets, {ok} of 5 coins with full history"); return ok == 5


async def run(bot, sleep=asyncio.sleep, wait=WAIT) -> bool:
    """True when the newest closed day has been acted on."""
    end = bot.clock() + wait
    while True:
        try:
            await bot.step(); bot.error = ""
        except Exception as e:                                    # noqa: BLE001 - retry until the time is up
            bot.error = repr(e); logging.warning("update failed: %r", e)
        done = bot.book.last_day >= int(bot.clock() // 86400) - 1
        if done and not bot.error or bot.clock() >= end:
            return done and not bot.error
        await sleep(20)


async def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
    rules = json.loads((HERE / "exchange_rules.json").read_text())
    async with CoinDCXClient(timeout=20) as client:
        if "--check" in sys.argv: return 0 if await check(client, rules) else 1
        if not (HERE / "data/state.json").exists():               # never start a fresh wallet by accident
            print("data/state.json is missing"); return 1
        bot = Bot(client, rules); ok = await run(bot); bot.save(); report.write(bot, HERE, ok)
    late = bot.clock() % 86400 > BUY_WINDOW - 3600                # early runs may fail quietly: later ones retry
    return 0 if ok or not late else 1                             # a failed run makes GitHub send an e-mail


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
