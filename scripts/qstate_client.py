"""Shared Q-State data client for Phase1 challenger experiments.

Phase1 must not build a second production provider stack. This module reads the
same canonical Deno market/research service used by Q-State Unified.
"""
from __future__ import annotations

import argparse
import math
import re
import time
from http.client import HTTPException
import json
import os
import urllib.parse
import urllib.request

DEFAULT_BASE = "https://stock-truth-v2.samin110597.deno.net"


def _get(url: str, timeout: int = 30) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "Phase1-QState-Challenger/1.0", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def api_base() -> str:
    return os.environ.get("QSTATE_API_BASE", DEFAULT_BASE).rstrip("/")


def health() -> dict:
    return _get(api_base() + "/health", 20)


def market(symbol: str, timeframe: str = "1D") -> dict:
    q = urllib.parse.urlencode({"symbol": symbol.upper().strip(), "timeframe": timeframe.upper().strip()})
    return _get(api_base() + "/v1/market?" + q, 45)


def research(symbol: str) -> dict:
    q = urllib.parse.urlencode({"symbol": symbol.upper().strip()})
    try:
        return _get(api_base() + "/v1/research?" + q, 30)
    except Exception as exc:
        return {"status": "UNAVAILABLE", "reason": str(exc)[:240]}


PAGES = "https://samin110597-create.github.io/stock-truth-v2"


def _safe_read(url: str) -> dict:
    try:
        data = _get(url, 10)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError, TimeoutError, HTTPException):
        return {}


def usable_frame(data: dict, symbol: str, timeframe: str, now: float) -> bool:
    """Validate one complete provider series. Never join two histories."""
    if data.get("symbol") != symbol or data.get("requested_timeframe") != timeframe:
        return False
    frame = data.get("primary")
    if not isinstance(frame, dict) or frame.get("quality") == "REVIEW" or frame.get("status") in ("STALE", "REVIEW", "UNAVAILABLE"):
        return False
    bars = frame.get("bars")
    if not isinstance(bars, list) or len(bars) < 80:
        return False
    end = 0
    for bar in bars:
        if not isinstance(bar, dict) or bar.get("complete") is not True:
            return False
        values = [bar.get(k) for k in ("ts", "end_ts", "open", "high", "low", "close")]
        if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in values):
            return False
        start, close_time, o, h, low, c = values
        if not end <= start < close_time <= now or not low <= min(o, c) <= max(o, c) <= h:
            return False
        end = close_time
    return True


def _read_quote(symbol: str, now: float, saved: dict) -> dict:
    url = api_base() + "/v1/quote?" + urllib.parse.urlencode({"symbol": symbol})
    choices = []
    for source, item in (("Q-State API", _safe_read(url)), ("Q-State saved", saved.get("quote"))):
        # Some published snapshots identify the instrument only on the envelope.
        if source.endswith("saved") and saved.get("symbol") == symbol and isinstance(item, dict):
            item = {"symbol": symbol, **item}
        if not isinstance(item, dict) or item.get("symbol") != symbol:
            continue
        check = item.get("cross_validation")
        if isinstance(check, dict) and check.get("status") in ("DISAGREE", "WARN"):
            continue
        t, price = item.get("as_of"), item.get("price")
        if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in (price, t)):
            continue
        if t <= now and item.get("source_symbol", symbol) == symbol:
            choices.append({"as_of": t, "price": price, "provider": item.get("provider"),
                            "source": source, "status": "ARCHIVED" if source.endswith("saved")
                            else "RECENT" if now-t <= 90 else "OLDER"})
    return max(choices, key=lambda x: x["as_of"], default={"status": "UNAVAILABLE"})


def canonical_snapshot(symbol: str, timeframe: str = "1D") -> dict:
    symbol, timeframe = symbol.strip().upper(), timeframe.strip().upper()
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9.^=-]{0,19}", symbol) or timeframe not in {"15M", "1H", "4H", "1D"}:
        raise ValueError("Invalid ticker or timeframe")
    h = _safe_read(api_base() + "/health")
    query = urllib.parse.urlencode({"symbol": symbol, "timeframe": timeframe})
    raw = _safe_read(api_base() + "/v1/market?" + query) if h.get("status") == "OK" else {}
    saved = {}
    origin = "Q-State Unified API"
    if not usable_frame(raw, symbol, timeframe, time.time()):
        origin = "Q-State saved research"
        saved = _safe_read(PAGES + "/data/raw/" + urllib.parse.quote(symbol, safe="") + ".json")
        if saved.get("symbol") != symbol:
            saved = {}
        frames = saved.get("timeframes")
        frame = frames.get(timeframe) if isinstance(frames, dict) else None
        raw = {"symbol": symbol, "requested_timeframe": timeframe, "primary": frame}
    quote = _read_quote(symbol, time.time(), saved)
    now = time.time()
    usable = usable_frame(raw, symbol, timeframe, now)
    archived = origin == "Q-State saved research"
    status = ("ARCHIVED" if archived else "API_SERIES") if usable else "UNAVAILABLE"
    if not usable:
        raw = {"symbol": symbol, "requested_timeframe": timeframe, "primary": None}
    elif archived:
        raw["primary"] = {**raw["primary"], "status": "ARCHIVED"}
    return {
        "source": origin, "status": status, "checked_at": int(now),
        "health": h or {"status": "UNAVAILABLE"},
        "market": raw, "reference_quote": quote,
        "last_bar_end": raw["primary"]["bars"][-1]["end_ts"] if usable else None,
        "research": research(symbol) if h.get("status") == "OK" else {"status": "UNAVAILABLE"},
        "production_weight": 0,
        "policy": "Research only. Preserve timestamps. Never feed the reference quote into historical model inputs.",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("symbol")
    ap.add_argument("--timeframe", default="1D")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        h = health()
        m = market(args.symbol, args.timeframe)
        bars = ((m.get("primary") or {}).get("bars") or [])
        if h.get("status") != "OK" or len(bars) < 80:
            raise SystemExit("Q-State canonical source smoke check failed")
        print(json.dumps({
            "status": "PASS",
            "service": h.get("service"),
            "canonical_model": h.get("canonical_model") or "Q-State Unified",
            "symbol": args.symbol.upper(),
            "timeframe": args.timeframe.upper(),
            "bars": len(bars),
            "provider": (m.get("primary") or {}).get("provider"),
        }, indent=2))
        return

    print(json.dumps(canonical_snapshot(args.symbol, args.timeframe), indent=2))


if __name__ == "__main__":
    main()
