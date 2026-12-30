"""Astra_Dec28 - scan bots: who watches which coin, and which signals reach the LLM.

Pure functions; engine.py does the I/O. The chat answers one question at a time,
so scanning wide only helps if each bot sends its best pick and the rest are dropped.
"""
from __future__ import annotations


def deal(ranked_pairs: list[str], bots: int) -> list[list[str]]:
    """Split coins (best turnover first) between bots like dealing cards: no coin is
    in two hands, and every bot gets a similar mix of large and small coins."""
    return [ranked_pairs[i::bots] for i in range(bots)] if bots > 0 else []


def score(check: dict) -> float:
    """0..3 from evidence the entry gates already computed. Missing evidence scores
    0: unknown is never treated as good. A ranking aid, not a proven edge."""
    eq, conf = check.get("entry_quality") or {}, check.get("confirmation") or {}

    def share(d: dict) -> float:
        top = float(d.get("max_score") or 0)
        return float(d.get("score") or 0) / top if top > 0 else 0.0
    rvol = float((conf.get("values") or {}).get("relative_volume") or 0)
    return share(eq) + share(conf) + min(max(rvol, 0.0), 3.0) / 3.0


def shortlist(candidates: list[dict], limit: int) -> list[dict]:
    """Best pick of each bot, then the best of those, at most ``limit``."""
    best: dict[int, dict] = {}
    for c in candidates:
        cur = best.get(c["bot"])
        if cur is None or (c["score"], c["turnover"]) > (cur["score"], cur["turnover"]):
            best[c["bot"]] = c
    return sorted(best.values(), key=lambda c: (c["score"], c["turnover"]), reverse=True)[:max(0, limit)]
