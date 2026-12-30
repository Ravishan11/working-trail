"""README.md (the project's front page) and one small price chart per coin that is held or close to a buy."""
import time
import trend_core as T
IST = lambda t: time.strftime("%d %b %Y, %I:%M %p", time.gmtime(t + 19800)) + " India time"      # noqa: E731
usd = lambda v, s=False: ("−" if v < 0 else "+" if s else "") + f"${abs(v):,.2f}"                 # noqa: E731
px = lambda v: "–" if v is None else f"{v:,.6g}"                                                  # noqa: E731
NEAR = 4


def chart(coin, closes, price, entry=None) -> str:
    """60 days of closes. Dashed: where it buys (20-day high) or sells (10-day low) at the next close."""
    s = closes[-59:] + [price]; line, what = (min(closes[-9:]), "sells at") if entry else (max(closes[-19:]), "buys at")
    lo, hi = min(s + [line]), max(s + [line]); pad = (hi - lo) * .08 or 1; lo -= pad; hi += pad; L, R, TOP, BOT = 12, 500, 44, 196
    X = lambda i: L + (R - L) * i / (len(s) - 1); Y = lambda v: BOT - (BOT - TOP) * (v - lo) / (hi - lo)                       # noqa: E731,E702
    pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(s)); a, b = Y(price), Y(line)
    if abs(a - b) < 32: m = (a + b) / 2; a, b = (m - 16, m + 16) if a <= b else (m + 16, m - 16)
    a, b = (min(max(v, TOP + 4), BOT - 4) for v in (a, b))
    lab = lambda y, t, v: f'<text x="{R + 10}" y="{y - 2:.1f}" class="m">{t}</text><text x="{R + 10}" y="{y + 13:.1f}" class="t">{v}</text>'   # noqa: E731
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 222" role="img" aria-label="{coin}: now {px(price)}, {what} {px(line)}"><style>'
            '.s{fill:#ffffff}.t{fill:#191919;font:600 13px system-ui,sans-serif}.m{fill:#666666;font:12px system-ui,sans-serif}.p{stroke:#257de0}.d{fill:#257de0;stroke:#ffffff}.r{stroke:#666666}.g{stroke:#e7e7e7}'
            '@media(prefers-color-scheme:dark){.s{fill:#191919}.t{fill:#efefef}.m{fill:#9c9c9c}.p{stroke:#338ced}.d{fill:#338ced;stroke:#191919}.r{stroke:#9c9c9c}.g{stroke:#303030}}</style>'
            f'<rect class="s" width="600" height="222" rx="6"/><text x="{L}" y="24" class="t">{coin}</text><text x="{L + 14 + 9 * len(coin)}" y="24" class="m">daily close, last 60 days{" (held)" if entry else ""}</text>'
            f'<line class="g" x1="{L}" x2="{R}" y1="{BOT}" y2="{BOT}"/><line class="r" x1="{L}" x2="{R}" y1="{Y(line):.1f}" y2="{Y(line):.1f}" stroke-dasharray="5 4"/>'
            f'<polyline class="p" fill="none" stroke-width="2" stroke-linejoin="round" points="{pts}"/><circle class="d" cx="{X(len(s) - 1):.1f}" cy="{Y(price):.1f}" r="4" stroke-width="2"/>'
            + lab(a, "now", px(price)) + lab(b, what, px(line)) + f'<text x="{L}" y="214" class="m">60 days ago</text><text x="{R}" y="214" class="m" text-anchor="end">now</text></svg>')


def table(head, rows, none):
    if not rows: return none + "\n"
    return "\n".join(["| " + " | ".join(r) + " |" for r in [head, ["---"] + ["---:"] * (len(head) - 1)] + rows]) + "\n"


def write(bot, root, ok):
    d = bot.snapshot(); folder = root / "charts"; folder.mkdir(exist_ok=True); [f.unlink() for f in folder.glob("*.svg")]
    info = {c["coin"]: c for c in d["coins"]}; hist = {c: [x for _, x in h] for c, h in bot.history.items()}
    watch = sorted((c for c in d["coins"] if c["listed"] and not c["held"] and c["high20"] and c["price"]), key=lambda c: c["high20"] / c["price"]); pics = []
    for c, e in [(p["coin"], p["entry"]) for p in d["positions"]] + [(c["coin"], None) for c in watch[:NEAR]]:
        if len(hist.get(c, [])) >= T.NEED_DAYS and info[c]["price"]:
            (folder / f"{c}.svg").write_text(chart(c, hist[c], info[c]["price"], e), encoding="utf-8"); pics.append(f"![{c}](charts/{c}.svg)")
    day = time.strftime("%d %b", time.gmtime(bot.book.last_day * 86400)); g = d["wallet"] / d["start"] - 1
    out = ["# Astra Trend (paper only)\n", f"Updated {IST(d['now'])}. " + (f"Daily check done for the {day} close." if ok else f"**Problem: today's check is not finished.** Last finished: {day}. {bot.error}") + "\n",
           table(["Wallet", "Result", "If you had just held all coins", "In coins", "Trades won"], [[usd(d["wallet"]), f"{g:+.1%}", "–" if d["hold"] is None else f"{d['hold']:+.1%}", usd(d["invested"]), f"{d['wins']} of {d['closed']}" if d["closed"] else "none yet"]], ""),
           "## Coins held\n", table(["Coin", "Value", "Bought at", "Now", "Highest price", "Best result", "Sells if day closes at or below", "Result"],
           [[p["coin"], usd(p["qty"] * p["price"]), px(p["entry"]), px(p["price"]), px(p["high"]), usd(p["best"], 1), px(info.get(p["coin"], {}).get("low10")), usd(p["net"], 1)] for p in d["positions"]], "None."),
           "## Charts\n\nCoins held, then the ones closest to a buy.\n", "\n".join(pics) + "\n",
           "## Coins being watched\n", table(["Coin", "Now", "Buys if day closes at or above", "Still to rise"], [[c["coin"], px(c["price"]), px(c["high20"]), "above it now" if c["price"] >= c["high20"] else f"{c['high20'] / c['price'] - 1:.1%}"] for c in watch], "None."),
           "## Finished trades\n", table(["Coin", "Bought", "Sold", "Best result", "Days", "Result"], [[t["coin"], px(t["entry"]), px(t["exit"]), usd(t["best"], 1) if "best" in t else "–", f"{(t['closed'] - t['opened']) / 86400:.1f}", usd(t["net"], 1)] for t in d["trades"][:50]], "None yet."),
           "## Activity\n", "\n".join(f"- {IST(e['at'])}: {e['text'].replace('$', chr(92) + '$')}" for e in d["events"][:25]) + "\n",
           "---\nAn experiment, not a proven money-maker: in testing it made nothing in 2025 and 2026. No real orders are ever sent. Rules: `trend_core.py`.\n"]
    (root / "README.md").write_text("\n".join(out), encoding="utf-8", newline="\n")
