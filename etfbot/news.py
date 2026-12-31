"""Daily market news mood from free RSS headlines (Google News searches and ET Markets).

Each headline gets a simple score from finance words (rally, surge... vs crash, sell-off...).
The average is the day's mood, from -1 (very negative) to +1 (very positive). The bot uses it only as a
safety brake: a very negative day pauses new pick buys and dip top-ups. Headlines can't be backtested,
so they never decide what to buy.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus

FEEDS = [
    ("Google News", "https://news.google.com/rss/search?q=" + quote_plus("Sensex OR Nifty when:1d") + "&hl=en-IN&gl=IN&ceid=IN:en"),
    ("Google News", "https://news.google.com/rss/search?q=" + quote_plus("Indian stock market when:1d") + "&hl=en-IN&gl=IN&ceid=IN:en"),
    ("Google News", "https://news.google.com/rss/search?q=" + quote_plus("RBI OR rupee OR inflation India when:1d") + "&hl=en-IN&gl=IN&ceid=IN:en"),
    ("Google News", "https://news.google.com/rss/search?q=" + quote_plus("global markets OR Wall Street OR crude oil when:1d") + "&hl=en-IN&gl=IN&ceid=IN:en"),
    ("ET Markets", "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms"),
]

POSITIVE = {
    "rally": 1, "rallies": 1, "rallied": 1, "surge": 1, "surges": 1, "surged": 1, "soar": 1, "soars": 1, "jump": .8, "jumps": .8,
    "gain": .7, "gains": .7, "rise": .6, "rises": .6, "climbs": .7, "record high": 1, "all-time high": 1, "lifetime high": 1,
    "upbeat": .8, "bullish": 1, "rebound": .8, "rebounds": .8, "recovery": .6, "recovers": .7, "inflows": .6, "rate cut": .7,
    "cuts rates": .7, "easing": .5, "optimism": .8, "boost": .6, "boosts": .6, "upgrade": .8, "upgrades": .8, "beats estimates": .8,
    "outperform": .6, "strong": .4, "higher": .4, "green": .4, "buying": .4, "ceasefire": .6, "deal": .3,
}
NEGATIVE = {
    "fall": .7, "falls": .7, "fell": .7, "drop": .7, "drops": .7, "slump": 1, "slumps": 1, "plunge": 1, "plunges": 1, "crash": 1.2,
    "crashes": 1.2, "tumble": 1, "tumbles": 1, "slide": .7, "slides": .7, "decline": .6, "declines": .6, "loss": .5, "losses": .6,
    "weak": .5, "sell-off": 1, "selloff": 1, "bearish": 1, "downgrade": .8, "downgrades": .8, "fear": .7, "fears": .7, "war": 1,
    "tension": .7, "tensions": .7, "recession": 1, "outflows": .7, "rate hike": .8, "hikes rates": .8, "worst": .8, "panic": 1,
    "misses estimates": .8, "crisis": 1, "sanctions": .7, "tariff": .5, "tariffs": .5, "lower": .4, "red": .4, "selling": .4,
    "volatile": .4, "slowdown": .8, "default": .8, "attack": .8, "bloodbath": 1.2,
}
SECTORS = {
    "Banks": ["bank", "banks", "banking", "lender", "nbfc"], "IT": ["infosys", "tcs", "wipro", "it stocks", "tech"],
    "Pharma": ["pharma", "drug", "healthcare"], "Auto": ["auto", "car sales", "two-wheeler"], "Metals": ["metal", "steel", "aluminium", "copper"],
    "Oil & gas": ["crude", "oil", "gas", "opec"], "Gold & silver": ["gold", "silver", "bullion"], "US markets": ["wall street", "nasdaq", "dow", "s&p", "fed"],
    "Rates & rupee": ["rbi", "repo", "rupee", "inflation", "bond yield"],
}


def score_headline(title: str) -> float:
    t = " " + re.sub(r"[^a-z0-9&+\-' ]", " ", title.lower()) + " "
    pos = sum(w for k, w in POSITIVE.items() if f" {k} " in t)
    neg = sum(w for k, w in NEGATIVE.items() if f" {k} " in t)
    if pos == neg == 0:
        return 0.0
    return round(max(-1.0, min(1.0, (pos - neg) / (pos + neg))), 2)


def tags_for(title: str) -> list[str]:
    t = " " + title.lower() + " "
    return [name for name, words in SECTORS.items() if any(f" {w}" in t for w in words)]


def parse_feed(xml_text: str, source: str) -> list[dict]:
    out = []
    root = ET.fromstring(xml_text)
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        if not title:
            continue
        src = item.find("source")
        pub = item.findtext("pubDate")
        try:
            when = parsedate_to_datetime(pub) if pub else None
            if when and when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
        except (TypeError, ValueError):
            when = None
        out.append({"title": re.sub(r"\s+-\s+[^-]+$", "", title) if src is not None else title,
                    "source": (src.text if src is not None and src.text else source),
                    "link": (item.findtext("link") or "").strip(), "time": when})
    return out


def mood(items: list[dict], now: datetime, brake_score: float, min_headlines: int, hours: int = 36) -> dict:
    cutoff = now - timedelta(hours=hours)
    seen, fresh = set(), []
    for it in items:
        key = re.sub(r"\W+", " ", it["title"].lower()).strip()[:90]
        if key in seen or (it["time"] and it["time"] < cutoff):
            continue
        seen.add(key)
        fresh.append({**it, "score": score_headline(it["title"]), "tags": tags_for(it["title"])})
    scored = [h for h in fresh if h["score"] != 0]
    value = round(sum(h["score"] for h in scored) / len(scored), 2) if scored else 0.0
    usable = len(fresh) >= min_headlines
    fresh.sort(key=lambda h: (abs(h["score"]), h["time"] or cutoff), reverse=True)
    label = "Very negative" if value <= brake_score else "Negative" if value < -0.1 else "Positive" if value > 0.1 else "Mixed"
    return {"score": value, "label": label if usable else "Not enough news", "count": len(fresh), "scored": len(scored),
            "usable": usable, "brake": usable and value <= brake_score,
            "headlines": [{**h, "time": h["time"].isoformat(timespec="minutes") if h["time"] else None} for h in fresh[:15]]}


def fetch(now: datetime, brake_score: float = -0.35, min_headlines: int = 8) -> dict:
    import requests
    items, errors = [], []
    for source, url in FEEDS:
        try:
            r = requests.get(url, timeout=12, headers={"User-Agent": "Mozilla/5.0 (etf-bot; personal use)"})
            r.raise_for_status()
            items += parse_feed(r.text, source)
        except Exception as exc:
            errors.append(f"{source}: {type(exc).__name__}")
    result = mood(items, now, brake_score, min_headlines)
    result["errors"] = errors
    return result
