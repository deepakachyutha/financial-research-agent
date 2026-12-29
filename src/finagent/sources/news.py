"""Recent news from Tavily when a key is set, otherwise Yahoo Finance headlines."""

import re

from ..config import get_settings
from . import market


def recent(ticker: str, company: str, limit: int = 8) -> list[dict]:
    key = get_settings().tavily_api_key
    if not key:
        # Yahoo's feed mixes in stories about other companies, so keep those that name this one.
        name = re.split(r"[\s,.]", company)[0]
        mentions = re.compile(rf"\b({re.escape(name)}|{re.escape(ticker)})\b", re.I)
        items = market.headlines(ticker, limit=30)
        return [n for n in items if mentions.search(f"{n['title']} {n['summary']}")][:limit]
    from tavily import TavilyClient

    found = TavilyClient(api_key=key.get_secret_value()).search(
        f"{company} ({ticker}) stock news", topic="news", days=30, max_results=limit
    )
    return [
        {
            "title": r["title"],
            "summary": r.get("content") or "",
            "url": r["url"],
            "publisher": r["url"].split("/")[2],
            "published": None,
        }
        for r in found.get("results", [])
    ]
