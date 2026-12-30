"""Manual layout regression check - NOT part of the pytest suite.

    python tests/render_layout.py dashboard/static/index.html

Needs playwright + chromium (pip install playwright && python -m playwright
install chromium). Exits non-zero if any two panels overlap, if a panel paints
past the right edge, or if the page scrolls sideways at any of five widths.

Render the dashboard offline and assert no two panels overlap.

The page normally fills itself over a websocket. Here it is loaded with the
network blocked, then the panels are stuffed with deliberately hostile content -
a long unbroken string, which is exactly what a model reason or a pasted URL
looks like and exactly what used to push a panel past its column.
"""
import asyncio
import pathlib
import sys

from playwright.async_api import async_playwright

PAGE = pathlib.Path(sys.argv[1]).resolve()
WIDTHS = [(1847, 1010), (1440, 900), (1100, 900), (760, 1000), (390, 844)]

HOSTILE = """
  document.getElementById('pendbox').style.display = '';
  document.getElementById('llmSummary').textContent =
    'B-BNB_USDT SELL - HOLD at 0.99 - htf.aligned_with_signal is false; ' +
    'higher timeframe uptrend conflicts with the short';
  document.getElementById('llmPrompt').textContent =
    'https://chatgpt.com/c/0123456789abcdef0123456789abcdef-NO-SPACES-ANYWHERE-IN-THIS-STRING-AT-ALL';
  document.getElementById('pendSummary').textContent =
    'ETHUSDTLONGheldnofreeslotwaitingforacloseaveryveryverylongunbrokenstring';
  document.getElementById('utSummary').textContent =
    'Trading the UT Bot ATR-trail flip. The five entry gates are bypassed.';
  document.getElementById('lpSummary').textContent =
    'Profit lock arms at NET $1.00 and trails $1.25 behind the best NET reached.';
  for (const id of ['slNetV','lpMinV','lpGapV','egCutV','egProofV'])
    document.getElementById(id).textContent = '-$3.00';
"""

CHECK = """
() => {
  const ids = ['llmbox','pendbox','utbox','lockpanel'];
  const boxes = ids.map(id => {
    const el = document.getElementById(id);
    const r = el.getBoundingClientRect();
    return {id, x:r.x, y:r.y, w:r.width, h:r.height, right:r.right, bottom:r.bottom};
  });
  const bad = [];
  for (let i=0;i<boxes.length;i++)
    for (let j=i+1;j<boxes.length;j++) {
      const a=boxes[i], b=boxes[j];
      const ox = Math.min(a.right,b.right) - Math.max(a.x,b.x);
      const oy = Math.min(a.bottom,b.bottom) - Math.max(a.y,b.y);
      if (ox > 1 && oy > 1) bad.push(`${a.id} overlaps ${b.id} by ${ox.toFixed(0)}x${oy.toFixed(0)}px`);
    }
  // Nothing may paint outside the document width either.
  const docW = document.documentElement.clientWidth;
  for (const b of boxes)
    if (b.right > docW + 1) bad.push(`${b.id} runs ${(b.right-docW).toFixed(0)}px past the right edge`);
  // Horizontal page scroll means something is too wide.
  const sideScroll = document.documentElement.scrollWidth - docW;
  return {boxes, bad, sideScroll};
}
"""


async def main():
    async with async_playwright() as pw:
        browser = await pw.chromium.launch()
        failed = False
        for w, h in WIDTHS:
            page = await browser.new_page(viewport={"width": w, "height": h})
            await page.route("**/*", lambda route: (
                route.continue_() if route.request.url.startswith("file:") else route.abort()))
            await page.goto(PAGE.as_uri())
            await page.wait_for_timeout(400)
            await page.evaluate(HOSTILE)
            await page.wait_for_timeout(200)
            res = await page.evaluate(CHECK)
            print(f"\n=== {w}x{h} ===")
            for b in res["boxes"]:
                print(f"  {b['id']:<10} x={b['x']:7.0f} y={b['y']:7.0f} "
                      f"w={b['w']:6.0f} h={b['h']:6.0f}")
            print(f"  horizontal page scroll: {res['sideScroll']}px")
            if res["bad"] or res["sideScroll"] > 1:
                failed = True
                for msg in res["bad"]:
                    print("  FAIL:", msg)
                if res["sideScroll"] > 1:
                    print(f"  FAIL: page scrolls sideways by {res['sideScroll']}px")
            else:
                print("  OK: no overlap, nothing past the edge")
            if w == 1847:
                await page.screenshot(path="layout_1847.png", full_page=True)
            await page.close()
        await browser.close()
        return 1 if failed else 0


raise SystemExit(asyncio.run(main()))
