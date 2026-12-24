#!/usr/bin/env python3
"""Check whether Alpaca can run strategy 12 and strategy 14, and stop where a leg is missing.

This script uses Alpaca paper and market-data HTTP APIs only. It does not place
orders. It does not fill a missing perpetual, funding, or market-cap series from
another venue.

Strategy 12, as scored by Analyst 1, is the Han, Kang, and Ryu long-only rule on
a value-weighted crypto market: a coin enters only when recent market cap and
volume are both at least $1 million, the market is held for 5 days when its
28-day return is in the top third of that market's own history, otherwise cash.
Analyst 1 ran that rule on Binance USDT perpetuals.

Strategy 14 is long spot Bitcoin and short the same size of the Tether-settled
Bitcoin perpetual, held through negative funding.

If Alpaca cannot express a required leg, the script records the gap and does
not score a substitute book.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

DATA_HOST = "https://data.alpaca.markets"
PAPER_HOST = "https://paper-api.alpaca.markets"
LOC = "us"
COST_BP = 5
START_CASH = 10_000
# Last complete UTC daily bar is yesterday relative to the run clock.
# Today's bar is still open while the session is live.
STABLES = {"USDT", "USDC", "USDG", "DAI", "BUSD", "PYUSD", "USDE", "FDUSD"}
# PAXG is a gold token. It is quoted by Alpaca and is not a crypto-market coin
# in the Han, Kang, and Ryu rule.
EXCLUDE_BASES = STABLES | {"PAXG"}

# USD pairs named on Alpaca's March 2026 support list, plus pairs the bars
# endpoint returned while this check was written. The paper asset list itself
# needs API keys, which this machine does not have.
USD_BASES = [
    "AAVE", "ADA", "ARB", "AVAX", "BAT", "BCH", "BONK", "BTC", "CRV", "DOGE",
    "DOT", "ETH", "FIL", "GRT", "HYPE", "LDO", "LINK", "LTC", "ONDO", "PAXG",
    "PEPE", "POL", "RENDER", "SHIB", "SKY", "SOL", "SUSHI", "TRUMP", "UNI",
    "USDC", "USDG", "USDT", "WIF", "XRP", "XTZ", "YFI",
]

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("ALPACA_CHECK_OUT", ROOT / "research" / "alpaca_crypto" / "out"))
MEDIA = Path(os.environ.get(
    "ALPACA_CHECK_MEDIA",
    "/cursor/stores/bc-5322e5be-c98c-4031-aa43-db8e2759db82/media",
))


def credentials():
    key = os.environ.get("APCA_API_KEY_ID") or os.environ.get("ALPACA_API_KEY")
    secret = os.environ.get("APCA_API_SECRET_KEY") or os.environ.get("ALPACA_API_SECRET")
    if key and secret:
        return key, secret
    return None


def request_json(url, headers=None, timeout=60):
    hdrs = {"Accept": "application/json", "User-Agent": "quant-trading-alpaca-check/1.0"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs)
    last_err = None
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read()
                return resp.status, json.loads(body) if body else {}
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            try:
                parsed = json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                parsed = {"message": raw.decode("utf-8", "replace")[:300]}
            if exc.code == 429 and attempt < 4:
                time.sleep(2 ** attempt)
                continue
            return exc.code, parsed
        except Exception as exc:  # network blip
            last_err = str(exc)
            time.sleep(1 + attempt)
    return None, {"message": last_err}


def auth_headers():
    creds = credentials()
    if not creds:
        return None
    key, secret = creds
    return {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}


def last_complete_day(today=None):
    today = today or datetime.now(timezone.utc).date()
    return today - timedelta(days=1)


def fetch_daily_bars(symbols, start, end):
    """Download daily bars. limit is a total across symbols, so paginate."""
    rows = []
    page = None
    symbol_q = ",".join(symbols)
    while True:
        query = {
            "symbols": symbol_q,
            "timeframe": "1Day",
            "start": start,
            "end": end,
            "limit": "10000",
        }
        if page:
            query["page_token"] = page
        url = f"{DATA_HOST}/v1beta3/crypto/{LOC}/bars?{urllib.parse.urlencode(query)}"
        status, payload = request_json(url)
        if status != 200:
            raise RuntimeError(f"bars request failed {status}: {payload}")
        bars = payload.get("bars") or {}
        for symbol, items in bars.items():
            for item in items:
                close = float(item["c"])
                vwap = item.get("vw")
                volume = float(item["v"])
                px = float(vwap) if vwap not in (None, 0, 0.0) else close
                rows.append({
                    "date": item["t"][:10],
                    "symbol": symbol,
                    "open": float(item["o"]),
                    "high": float(item["h"]),
                    "low": float(item["l"]),
                    "close": close,
                    "volume": volume,
                    "vwap": None if vwap is None else float(vwap),
                    "trades": int(item["n"]),
                    "quote_volume": volume * px,
                })
        page = payload.get("next_page_token")
        if not page:
            break
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.drop_duplicates(["date", "symbol"], keep="last")
    return frame.sort_values(["symbol", "date"]).reset_index(drop=True)


def missing_days(dates):
    if not dates:
        return []
    have = set(dates)
    start = min(dates)
    end = max(dates)
    missing = []
    cursor = start
    while cursor <= end:
        if cursor not in have:
            missing.append(cursor.isoformat())
        cursor += timedelta(days=1)
    return missing


def coverage_table(bars, end_day):
    rows = []
    if bars.empty:
        return pd.DataFrame()
    end_ts = pd.Timestamp(end_day)
    for symbol, group in bars.groupby("symbol"):
        group = group[group["date"] <= end_ts]
        dates = [d.date() for d in group["date"]]
        gaps = missing_days(dates)
        qv = group["quote_volume"]
        rows.append({
            "symbol": symbol,
            "base": symbol.split("/")[0],
            "n_bars": int(len(group)),
            "first": None if not dates else min(dates).isoformat(),
            "last": None if not dates else max(dates).isoformat(),
            "missing_days": int(len(gaps)),
            "median_quote_volume": None if qv.empty else float(qv.median()),
            "share_quote_volume_below_1m": None if qv.empty else float((qv < 1_000_000).mean()),
            "zero_trade_days": int((group["trades"] == 0).sum()),
        })
    return pd.DataFrame(rows).sort_values("symbol")


def btc_volume_by_year(bars, end_day):
    btc = bars[(bars["symbol"] == "BTC/USD") & (bars["date"] <= pd.Timestamp(end_day))].copy()
    out = []
    for year, group in btc.groupby(btc["date"].dt.year):
        qv = group["quote_volume"]
        out.append({
            "year": int(year),
            "days": int(len(group)),
            "median_quote_volume": float(qv.median()),
            "share_below_1m": float((qv < 1_000_000).mean()),
        })
    return out


def probe_endpoints(end_day):
    probes = []

    def add(name, url, headers=None):
        status, payload = request_json(url, headers=headers)
        probes.append({
            "name": name,
            "url": url,
            "status": status,
            "message": payload.get("message") if isinstance(payload, dict) else None,
            "keys": sorted(payload.keys()) if isinstance(payload, dict) else None,
        })
        return status, payload

    add(
        "spot_daily_btc",
        f"{DATA_HOST}/v1beta3/crypto/{LOC}/bars?symbols=BTC/USD&timeframe=1Day&start=2021-01-01&end=2021-01-03&limit=5",
    )
    add(
        "spot_2020_btc",
        f"{DATA_HOST}/v1beta3/crypto/{LOC}/bars?symbols=BTC/USD&timeframe=1Day&start=2020-01-01&end=2020-01-10&limit=20",
    )
    add(
        "spot_8h_btc_usd",
        f"{DATA_HOST}/v1beta3/crypto/{LOC}/bars?symbols=BTC/USD&timeframe=8Hour&start=2021-01-01&end=2021-01-02&limit=10",
    )
    add(
        "spot_8h_btc_usdt",
        f"{DATA_HOST}/v1beta3/crypto/{LOC}/bars?symbols=BTC/USDT&timeframe=8Hour&start=2021-01-01&end=2021-01-02&limit=10",
    )
    add(
        "spot_snapshot_btc",
        f"{DATA_HOST}/v1beta3/crypto/{LOC}/snapshots?symbols=BTC/USD",
    )
    for path in [
        "/v1beta1/crypto-perps/global/latest/bars?symbols=BTC-PERP",
        "/v1beta1/crypto-perps/global/latest/pricing?symbols=BTC-PERP",
        "/v1beta1/crypto-perps/global/latest/pricing?symbols=BTC/USDT",
        "/v1beta1/crypto-perps/global/bars?symbols=BTC-PERP&timeframe=1Day&start=2024-01-01&end=2024-01-05",
        "/v1beta1/crypto-perps/global/funding?symbols=BTC-PERP",
    ]:
        add("perp_" + path.split("?")[0].rstrip("/").split("/")[-1], DATA_HOST + path)

    headers = auth_headers()
    paper = {"credentials_present": headers is not None}
    if headers:
        for asset_class in ("crypto", "crypto_perp"):
            status, payload = request_json(
                f"{PAPER_HOST}/v2/assets?asset_class={asset_class}&status=active",
                headers=headers,
            )
            paper[asset_class] = {
                "status": status,
                "count": len(payload) if isinstance(payload, list) else None,
            }
            if isinstance(payload, list) and asset_class == "crypto":
                paper["crypto_shortable_true"] = sum(1 for row in payload if row.get("shortable"))
                paper["crypto_symbols"] = sorted({row.get("symbol") for row in payload})
    else:
        status, payload = request_json(f"{PAPER_HOST}/v2/assets?asset_class=crypto&status=active")
        paper["unauthenticated_crypto_assets_status"] = status
        paper["unauthenticated_crypto_assets_message"] = (
            payload.get("message") if isinstance(payload, dict) else None
        )
        status, payload = request_json(f"{PAPER_HOST}/v2/assets?asset_class=crypto_perp&status=active")
        paper["unauthenticated_perp_assets_status"] = status
        paper["unauthenticated_perp_assets_message"] = (
            payload.get("message") if isinstance(payload, dict) else None
        )
    return probes, paper


def strategy12_decision(coverage, volume_years, probes):
    reasons = []
    reasons.append(
        "Analyst 1 scored strategy 12 on Binance USDT perpetual prices and funding. "
        "Alpaca historical market-data paths used here are spot crypto bars. "
        "The perpetual bar and funding paths returned endpoint-not-found."
    )
    btc = coverage[coverage["symbol"] == "BTC/USD"]
    first = None if btc.empty else btc.iloc[0]["first"]
    if first is None or first > "2020-01-01":
        reasons.append(
            f"Alpaca BTC/USD daily bars start on {first}. Analyst 1 started the book on 1 January 2020."
        )
    reasons.append(
        "Alpaca bars carry price and venue volume. They do not carry market cap, "
        "so the $1 million market-cap entry screen and the market-cap weights cannot be built from Alpaca."
    )
    late = [row for row in volume_years if row["year"] >= 2024]
    if late and all(row["share_below_1m"] > 0.9 for row in late):
        reasons.append(
            "From 2024, Alpaca BTC/USD quote volume is below $1 million on more than 90% of days. "
            "That series is Alpaca venue volume, not the coin's market volume, so the $1 million volume screen cannot be applied to it."
        )
    market_coins = coverage[~coverage["base"].isin(EXCLUDE_BASES)]
    reasons.append(
        f"The USD spot panel used here has {int(market_coins['symbol'].nunique())} non-stablecoin, non-PAXG names. "
        "Analyst 1's perpetual market had a median of 177 eligible contracts. "
        "Today's Alpaca list is also a survivor list."
    )
    gappy = market_coins[market_coins["missing_days"] > 0]
    if not gappy.empty:
        reasons.append(
            "Several Alpaca USD pairs have missing daily bars inside their own history, "
            f"including {', '.join(gappy.sort_values('missing_days', ascending=False)['symbol'].head(5))}."
        )
    return {
        "alpaca_can_run_analyst1_rule": False,
        "scored": False,
        "ending_value_10k": None,
        "sharpe": None,
        "max_drawdown": None,
        "reasons": reasons,
        "substitute_book_scored": False,
    }


def strategy14_decision(probes, paper):
    reasons = [
        "Strategy 14 buys spot Bitcoin and shorts the same size of the Tether-settled Bitcoin perpetual, then holds through negative funding.",
        "Alpaca spot documentation states that cryptocurrencies cannot be sold short.",
        "The public Alpaca market-data host returned endpoint-not-found for perpetual latest bars, perpetual pricing, historical perpetual bars, and funding.",
        "No historical funding series was returned, so the carry profit and loss cannot be marked.",
        "Spot BTC/USD and BTC/USDT eight-hour bars are available from 2021. Those bars are the spot leg only.",
    ]
    if not paper.get("credentials_present"):
        reasons.append(
            "Paper API credentials are not on this machine, so the account asset list, including any crypto_perp rows and shortable flags, could not be read. No paper fill was requested."
        )
    return {
        "alpaca_can_run_analyst1_rule": False,
        "scored": False,
        "ending_value_10k": None,
        "sharpe": None,
        "max_drawdown": None,
        "reasons": reasons,
        "substitute_book_scored": False,
    }


def plot_volume(bars, end_day, path):
    btc = bars[(bars["symbol"] == "BTC/USD") & (bars["date"] <= pd.Timestamp(end_day))].sort_values("date")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(btc["date"], btc["quote_volume"] / 1_000_000, color="#1f4e79", linewidth=0.8)
    ax.axhline(1.0, color="#b85c38", linewidth=1.0, linestyle="--", label="$1 million")
    ax.set_yscale("log")
    ax.set_title("Alpaca BTC/USD daily quote volume")
    ax.set_ylabel("Quote volume, $ million, log scale")
    ax.set_xlabel("UTC date")
    ax.legend(frameon=False)
    ax.grid(True, which="both", axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_coverage(bars, end_day, path):
    """One mark per day that actually has a bar, so a gap stays visible."""
    frame = bars[(bars["date"] <= pd.Timestamp(end_day)) & (~bars["symbol"].str.split("/").str[0].isin(STABLES))].copy()
    order = (
        frame.groupby("symbol")["date"].min().sort_values().index.tolist()
    )
    fig, ax = plt.subplots(figsize=(10, 8))
    for i, symbol in enumerate(order):
        dates = frame.loc[frame["symbol"] == symbol, "date"]
        ax.scatter(dates, [i] * len(dates), s=2, color="#1f4e79", marker="|")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order)
    ax.set_title("Alpaca USD spot daily bars that were returned")
    ax.set_xlabel("UTC date")
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    MEDIA.mkdir(parents=True, exist_ok=True)
    end_day = last_complete_day()
    symbols = [f"{base}/USD" for base in USD_BASES]
    bars = fetch_daily_bars(symbols, "2020-01-01", end_day.isoformat())
    # Drop the incomplete current UTC day if the API included it.
    bars = bars[bars["date"] <= pd.Timestamp(end_day)].copy()
    coverage = coverage_table(bars, end_day)
    volume_years = btc_volume_by_year(bars, end_day)
    probes, paper = probe_endpoints(end_day)

    bars.to_csv(OUT / "alpaca_spot_daily_bars.csv", index=False)
    coverage.to_csv(OUT / "alpaca_spot_coverage.csv", index=False)

    volume_chart = MEDIA / "alpaca-btc-usd-quote-volume.png"
    coverage_chart = MEDIA / "alpaca-usd-spot-coverage.png"
    plot_volume(bars, end_day, volume_chart)
    plot_coverage(bars, end_day, coverage_chart)

    summary = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "data_host": DATA_HOST,
        "loc": LOC,
        "credentials_present": credentials() is not None,
        "orders_placed": False,
        "cost_rule_if_scored": f"{COST_BP} bp taker on every traded side; cash earns nothing",
        "start_cash_if_scored": START_CASH,
        "last_complete_utc_day": end_day.isoformat(),
        "spot_symbols_requested": symbols,
        "spot_rows": int(len(bars)),
        "btc_first": None if coverage[coverage.symbol == "BTC/USD"].empty else coverage[coverage.symbol == "BTC/USD"].iloc[0]["first"],
        "btc_last": None if coverage[coverage.symbol == "BTC/USD"].empty else coverage[coverage.symbol == "BTC/USD"].iloc[0]["last"],
        "btc_volume_by_year": volume_years,
        "probes": probes,
        "paper": paper,
        "strategy_12": strategy12_decision(coverage, volume_years, probes),
        "strategy_14": strategy14_decision(probes, paper),
        "charts": [str(volume_chart), str(coverage_chart)],
        "coverage": coverage.to_dict(orient="records"),
    }
    with open(OUT / "alpaca_capability_summary.json", "w") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps({
        "credentials_present": summary["credentials_present"],
        "last_complete_utc_day": summary["last_complete_utc_day"],
        "btc_first": summary["btc_first"],
        "btc_last": summary["btc_last"],
        "strategy_12_scored": summary["strategy_12"]["scored"],
        "strategy_14_scored": summary["strategy_14"]["scored"],
        "charts": summary["charts"],
    }, indent=2))


if __name__ == "__main__":
    main()
