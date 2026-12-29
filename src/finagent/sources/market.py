"""Prices and company profile from Yahoo Finance (delayed, unofficial, personal use only)."""

import threading
import time

import pandas as pd
import yfinance as yf

_lock = threading.Lock()  # yfinance shares global state between downloads and is not thread-safe
_cache: dict[tuple, tuple[float, object]] = {}
_TTL = 900


def _cached(key: tuple, load):
    with _lock:
        hit = _cache.get(key)
        if hit and time.monotonic() - hit[0] < _TTL:
            return hit[1]
        value = load()
        _cache[key] = (time.monotonic(), value)
        return value


def prices(tickers: list[str], period: str = "5y") -> pd.DataFrame:
    """Daily closes adjusted for splits and dividends, one column per ticker."""
    symbols = tuple(dict.fromkeys(tickers))

    def load() -> pd.DataFrame:
        frame = yf.download(list(symbols), period=period, auto_adjust=True, progress=False, threads=False)
        if frame is None or frame.empty:
            raise RuntimeError(f"No price data returned for {', '.join(symbols)}")
        close = frame["Close"]
        close = close.to_frame(symbols[0]) if isinstance(close, pd.Series) else close
        missing = [s for s in symbols if s not in close or close[s].dropna().empty]
        if missing:
            raise RuntimeError(f"No price data returned for {', '.join(missing)}")
        close.index = pd.DatetimeIndex(close.index).tz_localize(None)
        return close[list(symbols)].dropna(how="all")

    return _cached(("prices", symbols, period), load).copy()


def profile(ticker: str) -> dict:
    def load() -> dict:
        info = yf.Ticker(ticker).info or {}
        keys = ("marketCap", "currentPrice", "sector", "industry", "sharesOutstanding", "currency")
        return {k: info.get(k) for k in keys}

    return dict(_cached(("profile", ticker), load))


def headlines(ticker: str, limit: int = 8) -> list[dict]:
    items = []
    for raw in yf.Ticker(ticker).news or []:
        content = raw.get("content") or {}
        link = (content.get("canonicalUrl") or {}).get("url")
        if content.get("title") and link:
            items.append(
                {
                    "title": content["title"],
                    "summary": content.get("summary") or "",
                    "url": link,
                    "publisher": (content.get("provider") or {}).get("displayName") or "Yahoo Finance",
                    "published": (content.get("pubDate") or "")[:10] or None,
                }
            )
    return items[:limit]
