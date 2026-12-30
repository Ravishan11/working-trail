"""Indicator math implemented directly (no pandas_ta dependency).
RSI and ATR use Wilder's smoothing, matching TradingView / most exchanges."""
from __future__ import annotations

import pandas as pd


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = gain / loss.replace(0, float("nan"))
    out = 100 - 100 / (1 + rs)
    return out.where(loss != 0, 100.0)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    prev = close.shift(1)
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def resample(df: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """Aggregate an OHLCV frame (index = bar open time, UTC) into `minutes` bars.
    Incomplete trailing buckets are dropped."""
    if df.empty:
        return df
    rule = f"{minutes}min"
    g = df.resample(rule, label="left", closed="left", origin="epoch")
    out = pd.DataFrame({
        "open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
        "close": g["close"].last(), "volume": g["volume"].sum(),
    }).dropna()
    src_min = int(df.index.to_series().diff().dropna().min().total_seconds() // 60) if len(df) > 1 else minutes
    data_end = df.index[-1] + pd.Timedelta(minutes=src_min)
    return out[out.index + pd.Timedelta(minutes=minutes) <= data_end]
