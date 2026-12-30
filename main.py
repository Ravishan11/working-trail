"""Start the paper-trading engine and the live dashboard.

    python main.py            -> dashboard at http://127.0.0.1:8000
"""
from __future__ import annotations

import asyncio
import logging
import socket
import sys
import webbrowser
from logging.handlers import RotatingFileHandler, QueueHandler, QueueListener
import atexit
import queue
import time

import uvicorn
from colorama import Fore, Style, init as colorama_init

from config import VERSION, settings as S
from dashboard.server import create_app
from engine import Engine

COLORS = {"DEBUG": Fore.WHITE, "INFO": Fore.CYAN, "WARNING": Fore.YELLOW, "ERROR": Fore.RED, "CRITICAL": Fore.RED}


class ColorFormatter(logging.Formatter):
    def format(self, record):
        msg = super().format(record)
        if record.getMessage().startswith(("OPEN", "TP1", "STOP", "TRAIL", "BREAKEVEN", "TREND", "MANUAL", "LIQ")):
            return Fore.GREEN + Style.BRIGHT + msg + Style.RESET_ALL
        return COLORS.get(record.levelname, "") + msg + Style.RESET_ALL


class DedupeFilter(logging.Filter):
    """Collapse an identical message repeated inside LOG_DEDUPE_SEC.

    Per-tick messages (lock moved, signal skipped, confirmation scores) can repeat
    many times a second on a busy basket. The console is the scarce resource, so the
    first one goes through and the repeats are dropped until the window expires.
    """
    def __init__(self, window: float):
        super().__init__()
        self.window, self._seen = window, {}

    def filter(self, record):
        if self.window <= 0:
            return True
        key = (record.name, record.levelno, record.getMessage())
        now, last = time.time(), self._seen.get(key, 0.0)
        if now - last < self.window:
            return False
        self._seen[key] = now
        if len(self._seen) > 2000:                     # bounded; drop the oldest half
            for k in sorted(self._seen, key=self._seen.get)[:1000]:
                self._seen.pop(k, None)
        return True


def setup_logging():
    """Console writes NEVER block the trading loop.

    A Windows console in QuickEdit mode suspends the writing process the moment the
    user clicks in the window - the click selects text and stdout blocks until Enter
    or Esc. With a plain StreamHandler that write happens on the asyncio loop, so the
    whole bot freezes: no ticks, no exits, no protection. That is a stuck terminal
    taking the trading engine down with it.

    So all handlers sit behind a QueueHandler. The loop only ever appends to an
    in-process queue; a background thread does the actual writing and is the only
    thing that can block. The queue is bounded, and overflow drops the oldest console
    lines rather than applying back-pressure to the engine.

    LOG_CONSOLE_LEVEL (default INFO) can be raised to WARNING to quieten the terminal
    without losing anything - the rotating file keeps every line either way.
    """
    colorama_init()
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    fmt = "%(asctime)s %(levelname)-7s %(name)-7s %(message)s"

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(ColorFormatter(fmt, "%H:%M:%S"))
    sh.setLevel(getattr(logging, S.log_console_level, logging.INFO))
    sh.addFilter(DedupeFilter(S.log_dedupe_sec))
    fh = RotatingFileHandler(S.log_path, maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(logging.Formatter(fmt))

    class DroppingQueue(queue.Queue):
        def put_nowait(self, item):               # never raise, never block the loop
            try:
                super().put_nowait(item)
            except queue.Full:
                try:
                    self.get_nowait()             # drop the oldest, keep the newest
                    super().put_nowait(item)
                except Exception:
                    pass

    q = DroppingQueue(maxsize=10_000)
    listener = QueueListener(q, sh, fh, respect_handler_level=True)
    listener.daemon = True
    listener.start()
    atexit.register(listener.stop)
    root.handlers = [QueueHandler(q)]
    for noisy in ("uvicorn.access", "socketio", "engineio", "aiohttp"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def pick_address(host: str, preferred: int, tries: int = 20) -> tuple[str, int, socket.socket]:
    """Bind the dashboard socket. Uses `preferred` if free, otherwise the next free
    port above it, otherwise any free port the OS assigns. Host "auto" binds to
    this PC's current LAN IP (so phones on the same Wi-Fi can open it)."""
    if host.lower() == "auto":
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect(("8.8.8.8", 80))  # no packet is sent; just reads the route's local IP
                host = s.getsockname()[0]
        except OSError:
            host = "127.0.0.1"
    candidates = ([preferred + i for i in range(tries)] if preferred else []) + [0]
    for port in candidates:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if sys.platform == "win32":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            sock.bind((host, port))
            return host, sock.getsockname()[1], sock
        except OSError:
            sock.close()
    raise RuntimeError(f"No free port available on {host}")


async def run():
    setup_logging()
    log = logging.getLogger("main")
    log.info("CoinDCX Paper Bot version %s", VERSION)
    log.info("Starting in PAPER mode: live CoinDCX data, simulated orders. No orders reach the exchange.")
    engine = Engine()
    host, port, sock = pick_address(S.dashboard_host, S.dashboard_port)
    if S.dashboard_port and port != S.dashboard_port:
        log.warning("Port %s is in use; dashboard moved to port %s.", S.dashboard_port, port)
    server = uvicorn.Server(uvicorn.Config(create_app(engine), log_level="warning", lifespan="off"))
    server_task = asyncio.create_task(server.serve(sockets=[sock]))
    try:
        await engine.start()
        shown = "127.0.0.1" if host in ("0.0.0.0", "") else host
        url = f"http://{shown}:{port}"
        log.info("Dashboard: %s", url)
        try:
            with open(S.log_path.replace("bot.log", "dashboard_url.txt"), "w") as f:
                f.write(url)
        except OSError:
            pass
        if S.open_browser:
            webbrowser.open(url)
        await server_task
    finally:
        log.info("Shutting down…")
        server.should_exit = True
        await engine.stop()


if __name__ == "__main__":
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        print("\nStopped. Paper account and open positions are saved and will resume next start.")
