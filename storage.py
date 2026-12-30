"""SQLite persistence so the paper account survives restarts."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path


class Store:
    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT);
        CREATE TABLE IF NOT EXISTS positions (id TEXT PRIMARY KEY, data TEXT);
        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT, position_id TEXT, pair TEXT, side TEXT,
            entry REAL, exit REAL, qty REAL, pnl_inr REAL, fees_inr REAL, funding_inr REAL,
            r_multiple REAL, reason TEXT, opened_at REAL, closed_at REAL,
            max_pnl REAL, min_pnl REAL,
            exit_slip_pct REAL, trigger_price REAL, slip_cost_inr REAL);
        CREATE TABLE IF NOT EXISTS ledger (ts REAL, kind TEXT, pair TEXT, amount_inr REAL, note TEXT);
        CREATE TABLE IF NOT EXISTS equity (ts REAL, equity REAL);
        CREATE INDEX IF NOT EXISTS ledger_ts ON ledger(ts);
        """)
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(trades)")}
        # Upgrade databases created by older versions. Oct19V1 adds the three exit
        # quality columns: without them a stop that triggered at the right price but
        # filled a fifth of a percent away is indistinguishable, after the fact,
        # from a stop that was set wrong.
        # Nov25: confidence, sizing and the normal-vs-ChatGPT-size P&L comparison.
        for c in ("max_pnl", "min_pnl", "exit_slip_pct", "trigger_price", "slip_cost_inr",
                  "confidence", "size_mult", "llm_size_mult", "llm_leverage",
                  "pnl_normal_inr", "pnl_llm_inr"):
            if c not in cols:
                self.db.execute(f"ALTER TABLE trades ADD COLUMN {c} REAL")
        self.db.commit()

    def close(self) -> None:
        try:
            self.db.commit()
            self.db.close()
        except Exception:
            pass

    # key/value
    def get(self, k: str, default=None):
        row = self.db.execute("SELECT v FROM kv WHERE k=?", (k,)).fetchone()
        return json.loads(row[0]) if row else default

    def set(self, k: str, v) -> None:
        self.db.execute("INSERT OR REPLACE INTO kv VALUES (?,?)", (k, json.dumps(v)))
        self.db.commit()

    # positions
    def save_position(self, pid: str, data: dict) -> None:
        self.db.execute("INSERT OR REPLACE INTO positions VALUES (?,?)", (pid, json.dumps(data)))
        self.db.commit()

    def delete_position(self, pid: str) -> None:
        self.db.execute("DELETE FROM positions WHERE id=?", (pid,))
        self.db.commit()

    def load_positions(self) -> list[dict]:
        return [json.loads(r[0]) for r in self.db.execute("SELECT data FROM positions")]

    # trades / ledger
    def add_trade(self, t: dict) -> None:
        cols = ["position_id", "pair", "side", "entry", "exit", "qty", "pnl_inr", "fees_inr",
                "funding_inr", "r_multiple", "reason", "opened_at", "closed_at", "max_pnl", "min_pnl",
                "exit_slip_pct", "trigger_price", "slip_cost_inr",
                "confidence", "size_mult", "llm_size_mult", "llm_leverage",
                "pnl_normal_inr", "pnl_llm_inr"]
        self.db.execute(f"INSERT INTO trades ({','.join(cols)}) VALUES ({','.join('?'*len(cols))})",
                        [t.get(c) for c in cols])
        self.db.commit()

    def all_trades(self) -> list[dict]:
        """Every closed trade, oldest first - the export order people expect."""
        cur = self.db.execute("SELECT * FROM trades ORDER BY id ASC")
        names = [d[0] for d in cur.description]
        return [dict(zip(names, r)) for r in cur.fetchall()]

    def trades(self, limit: int = 200) -> list[dict]:
        cur = self.db.execute("SELECT * FROM trades ORDER BY id DESC LIMIT ?", (limit,))
        names = [d[0] for d in cur.description]
        return [dict(zip(names, r)) for r in cur.fetchall()]

    def ledger(self, kind: str, pair: str, amount: float, note: str = "") -> None:
        self.db.execute("INSERT INTO ledger VALUES (?,?,?,?,?)", (time.time(), kind, pair, amount, note))
        self.db.commit()

    def realized_since(self, ts: float) -> float:
        row = self.db.execute("SELECT COALESCE(SUM(amount_inr),0) FROM ledger WHERE ts>=?", (ts,)).fetchone()
        return float(row[0])

    def snapshot_equity(self, equity: float) -> None:
        self.db.execute("INSERT INTO equity VALUES (?,?)", (time.time(), equity))
        self.db.commit()

    def equity_curve(self, since: float) -> list[tuple[float, float]]:
        return list(self.db.execute("SELECT ts, equity FROM equity WHERE ts>=? ORDER BY ts", (since,)))
