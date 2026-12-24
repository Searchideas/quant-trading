#!/usr/bin/env python3
"""Download Binance public history and CoinMarketCap daily snapshots.

api.binance.com and fapi.binance.com returned HTTP 451 from this machine.
www.binance.com market-data endpoints responded. Bulk history comes from the
public archive at data.binance.vision. The monthly daily-bar archive starts in January 2020, and the daily archive
starts on 31 December 2019, so November and December 2019 bars used to warm
the 30-day entry screen come from the Binance market-data API. The archive
stops at 22 December 2026 for daily bars and at November 2026 for funding,
so the last completed day and December funding also come from that API.
Market cap is not a Binance field, so the strategy 12 entry screen uses
CoinMarketCap historical listings.
"""

from __future__ import annotations

import csv
import io
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(os.environ.get("BINANCE_BT_ROOT", "/tmp/binance_bt"))
UA = {"User-Agent": "Mozilla/5.0"}
S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
VISION = "https://data.binance.vision"
CMC = "https://api.coinmarketcap.com/data-api/v3/cryptocurrency/listings/historical"


def months(start, end):
    y, m = start
    out = []
    while (y, m) <= end:
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m == 13:
            m = 1
            y += 1
    return out


def encode_url(url):
    parsed = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit((
        parsed.scheme,
        parsed.netloc,
        urllib.parse.quote(parsed.path, safe="/"),
        parsed.query,
        parsed.fragment,
    ))


def fetch(url, dest, min_size=40):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > min_size:
        return "skip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    last = None
    url = encode_url(url)
    for i in range(5):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if len(data) < min_size:
                return "short"
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return "ok"
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return "miss"
            last = f"http {exc.code}"
        except Exception as exc:
            last = str(exc)
        time.sleep(0.8 * (i + 1))
    return f"fail {last}"


def list_um_symbols():
    symbols = []
    marker = None
    ns = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
    while True:
        url = f"{S3}?delimiter=/&prefix=data/futures/um/monthly/klines/"
        if marker:
            url += "&marker=" + urllib.request.quote(marker)
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=60) as resp:
            root = ET.fromstring(resp.read())
        prefs = [node.find("s:Prefix", ns).text for node in root.findall("s:CommonPrefixes", ns)]
        for prefix in prefs:
            symbols.append(prefix.rstrip("/").split("/")[-1])
        truncated = root.find("s:IsTruncated", ns)
        if truncated is not None and truncated.text == "true":
            nxt = root.find("s:NextMarker", ns)
            marker = nxt.text if nxt is not None and nxt.text else (prefs[-1] if prefs else None)
            if not marker:
                break
        else:
            break
    usdt = sorted({s for s in symbols if s.endswith("USDT")})
    path = ROOT / "um_symbols.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(usdt) + "\n")
    return usdt


def run_jobs(jobs, workers, label):
    ok = skip = miss = fail = 0
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(fetch, url, dest) for url, dest in jobs]
        for fut in as_completed(futs):
            status = fut.result()
            done += 1
            if status == "ok":
                ok += 1
            elif status == "skip":
                skip += 1
            elif status == "miss":
                miss += 1
            else:
                fail += 1
                if fail <= 20:
                    print(label, "fail", status, flush=True)
            if done % 1000 == 0 or done == len(jobs):
                print(
                    f"{label} {done}/{len(jobs)} ok {ok} skip {skip} miss {miss} fail {fail}",
                    flush=True,
                )
    return {"ok": ok, "skip": skip, "miss": miss, "fail": fail, "jobs": len(jobs)}


def download_klines(symbols):
    jobs = []
    for sym in symbols:
        for ym in months((2019, 9), (2026, 11)):
            url = f"{VISION}/data/futures/um/monthly/klines/{sym}/1d/{sym}-1d-{ym}.zip"
            jobs.append((url, ROOT / "um_daily" / f"{sym}-1d-{ym}.zip"))
        day = date(2026, 12, 1)
        while day <= date(2026, 12, 22):
            ds = day.isoformat()
            url = f"{VISION}/data/futures/um/daily/klines/{sym}/1d/{sym}-1d-{ds}.zip"
            jobs.append((url, ROOT / "um_daily" / f"{sym}-1d-{ds}.zip"))
            day += timedelta(days=1)
    return run_jobs(jobs, 16, "klines")


def download_funding(symbols):
    jobs = []
    for sym in symbols:
        for ym in months((2020, 1), (2026, 11)):
            url = f"{VISION}/data/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{ym}.zip"
            jobs.append((url, ROOT / "um_funding" / f"{sym}-funding-{ym}.zip"))
    return run_jobs(jobs, 16, "funding")


def download_strategy14():
    jobs = []
    for ym in months((2020, 8), (2026, 11)):
        jobs.extend([
            (
                f"{VISION}/data/futures/um/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-{ym}.zip",
                ROOT / "s14" / f"funding-{ym}.zip",
            ),
            (
                f"{VISION}/data/futures/um/monthly/indexPriceKlines/BTCUSDT/8h/BTCUSDT-8h-{ym}.zip",
                ROOT / "s14" / f"index8h-{ym}.zip",
            ),
            (
                f"{VISION}/data/futures/um/monthly/klines/BTCUSDT/8h/BTCUSDT-8h-{ym}.zip",
                ROOT / "s14" / f"um8h-{ym}.zip",
            ),
            (
                f"{VISION}/data/spot/monthly/klines/BTCUSDT/8h/BTCUSDT-8h-{ym}.zip",
                ROOT / "s14" / f"spot8h-{ym}.zip",
            ),
        ])
    day = date(2026, 12, 1)
    while day <= date(2026, 12, 22):
        ds = day.isoformat()
        jobs.extend([
            (
                f"{VISION}/data/futures/um/daily/indexPriceKlines/BTCUSDT/8h/BTCUSDT-8h-{ds}.zip",
                ROOT / "s14" / f"index8h-{ds}.zip",
            ),
            (
                f"{VISION}/data/futures/um/daily/klines/BTCUSDT/8h/BTCUSDT-8h-{ds}.zip",
                ROOT / "s14" / f"um8h-{ds}.zip",
            ),
            (
                f"{VISION}/data/spot/daily/klines/BTCUSDT/8h/BTCUSDT-8h-{ds}.zip",
                ROOT / "s14" / f"spot8h-{ds}.zip",
            ),
        ])
        day += timedelta(days=1)
    return run_jobs(jobs, 8, "strategy14")


def fetch_cmc(day):
    dest = ROOT / "cmc" / f"{day.isoformat()}.csv"
    if dest.exists() and dest.stat().st_size > 20:
        return day, "skip", 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{CMC}?date={day.isoformat()}&limit=10000"
    last = None
    for i in range(6):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=90) as resp:
                payload = json.loads(resp.read())
            rows = payload.get("data") or []
            tmp = dest.with_suffix(".csv.part")
            with tmp.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["id", "symbol", "name", "price", "marketCap", "volume24h"])
                n = 0
                for row in rows:
                    quotes = row.get("quotes") or []
                    if not quotes:
                        continue
                    quote = quotes[0]
                    writer.writerow([
                        row.get("id"),
                        row.get("symbol"),
                        row.get("name"),
                        quote.get("price"),
                        quote.get("marketCap"),
                        quote.get("volume24h"),
                    ])
                    n += 1
            tmp.replace(dest)
            return day, "ok", n
        except Exception as exc:
            last = exc
            time.sleep(1.2 * (i + 1))
    return day, f"fail {last}", 0


def download_cmc():
    days = []
    cur = date(2019, 8, 1)
    end = date(2026, 12, 23)
    while cur <= end:
        days.append(cur)
        cur += timedelta(days=1)
    ok = skip = fail = 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(fetch_cmc, day) for day in days]
        for i, fut in enumerate(as_completed(futs), 1):
            day, status, n = fut.result()
            if status == "ok":
                ok += 1
            elif status == "skip":
                skip += 1
            else:
                fail += 1
                print("cmc", day, status, flush=True)
            if i % 200 == 0 or i == len(days):
                print(f"cmc {i}/{len(days)} ok {ok} skip {skip} fail {fail}", flush=True)
    return {"ok": ok, "skip": skip, "fail": fail, "days": len(days)}


API = "https://www.binance.com"
GAP_DAY = date(2026, 12, 23)
FUNDING_GAP_START = datetime(2026, 12, 1, tzinfo=timezone.utc)
# Last completed funding print used by the held hedge: 00:00 UTC on 24 Dec 2026,
# which is the close of the 8-hour bar that opened at 16:00 UTC on 23 Dec 2026.
FUNDING_GAP_END = datetime(2026, 12, 24, 0, 0, 1, tzinfo=timezone.utc)


def api_json(url):
    last = None
    url = encode_url(url)
    for i in range(6):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=40) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            if exc.code in (400, 404):
                return None
            last = exc
            time.sleep(1.5 * (i + 1) if exc.code == 429 else 0.8 * (i + 1))
        except Exception as exc:
            last = exc
            time.sleep(0.8 * (i + 1))
    raise RuntimeError(f"api failed {url}: {last}")


def write_zip_csv(dest, name, rows):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 40:
        return "skip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerows(rows)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(name, buf.getvalue())
    tmp.replace(dest)
    return "ok"


def ms(stamp):
    return int(stamp.timestamp() * 1000)


def fill_daily_kline(symbol):
    start = datetime(GAP_DAY.year, GAP_DAY.month, GAP_DAY.day, tzinfo=timezone.utc)
    end = start + timedelta(days=1)
    query = urllib.parse.urlencode({
        "symbol": symbol,
        "interval": "1d",
        "startTime": ms(start),
        "endTime": ms(end) - 1,
        "limit": 2,
    })
    rows = api_json(f"{API}/fapi/v1/klines?{query}")
    if not rows:
        return "miss"
    chosen = [row for row in rows if int(row[0]) == ms(start)]
    if not chosen:
        return "miss"
    dest = ROOT / "um_daily" / f"{symbol}-1d-{GAP_DAY.isoformat()}.zip"
    header = [
        "open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore",
    ]
    return write_zip_csv(dest, f"{symbol}-1d-{GAP_DAY.isoformat()}.csv", [header, chosen[0]])


def fill_funding(symbol):
    query = urllib.parse.urlencode({
        "symbol": symbol,
        "startTime": ms(FUNDING_GAP_START),
        "endTime": ms(FUNDING_GAP_END),
        "limit": 1000,
    })
    rows = api_json(f"{API}/fapi/v1/fundingRate?{query}")
    if not rows:
        return "miss"
    dest = ROOT / "um_funding" / f"{symbol}-funding-2026-12.zip"
    body = [["calc_time", "funding_interval_hours", "last_funding_rate"]]
    for row in rows:
        body.append([row["fundingTime"], 8, row["fundingRate"]])
    status = write_zip_csv(dest, f"{symbol}-fundingRate-2026-12.csv", body)
    if symbol == "BTCUSDT":
        write_zip_csv(ROOT / "s14" / "funding-2026-12.zip", "BTCUSDT-fundingRate-2026-12.csv", body)
    return status


def fill_s14_bars():
    start = datetime(2026, 12, 23, tzinfo=timezone.utc)
    end = datetime(2026, 12, 24, tzinfo=timezone.utc)
    out = {}
    specs = [
        ("spot8h", f"{API}/api/v3/klines", {"symbol": "BTCUSDT", "interval": "8h"}),
        ("um8h", f"{API}/fapi/v1/klines", {"symbol": "BTCUSDT", "interval": "8h"}),
    ]
    for prefix, base, params in specs:
        query = dict(params)
        query.update({"startTime": ms(start), "endTime": ms(end) - 1, "limit": 10})
        rows = api_json(base + "?" + urllib.parse.urlencode(query)) or []
        rows = [row for row in rows if ms(start) <= int(row[0]) < ms(end)]
        dest = ROOT / "s14" / f"{prefix}-2026-12-23.zip"
        status = write_zip_csv(dest, f"BTCUSDT-8h-2026-12-23.csv", rows) if rows else "miss"
        out[prefix] = {"status": status, "bars": len(rows)}
    return out


def run_symbol_jobs(symbols, worker, label):
    ok = skip = miss = fail = 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(worker, symbol): symbol for symbol in symbols}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                status = fut.result()
            except Exception as exc:
                status = f"fail {exc}"
            if status == "ok":
                ok += 1
            elif status == "skip":
                skip += 1
            elif status == "miss":
                miss += 1
            else:
                fail += 1
                if fail <= 20:
                    print(label, futs[fut], status, flush=True)
            if i % 100 == 0 or i == len(symbols):
                print(f"{label} {i}/{len(symbols)} ok {ok} skip {skip} miss {miss} fail {fail}", flush=True)
    return {"ok": ok, "skip": skip, "miss": miss, "fail": fail, "jobs": len(symbols)}


def fill_warmup(symbol):
    start = datetime(2019, 11, 1, tzinfo=timezone.utc)
    end = datetime(2020, 1, 1, tzinfo=timezone.utc)
    query = urllib.parse.urlencode({
        "symbol": symbol,
        "interval": "1d",
        "startTime": ms(start),
        "endTime": ms(end) - 1,
        "limit": 100,
    })
    rows = api_json(f"{API}/fapi/v1/klines?{query}")
    if not rows:
        return "miss"
    rows = [row for row in rows if ms(start) <= int(row[0]) < ms(end)]
    if not rows:
        return "miss"
    header = [
        "open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore",
    ]
    dest = ROOT / "um_daily" / f"{symbol}-1d-2019-warmup.zip"
    return write_zip_csv(dest, f"{symbol}-1d-2019-warmup.csv", [header, *rows])


def fill_api_gaps(symbols):
    day, status, n = fetch_cmc(GAP_DAY)
    print("cmc", day, status, n, flush=True)
    return {
        "cmc": {"day": day.isoformat(), "status": status, "rows": n},
        "warmup_2019": run_symbol_jobs(symbols, fill_warmup, "warmup"),
        "daily_klines": run_symbol_jobs(symbols, fill_daily_kline, "gap-klines"),
        "funding": run_symbol_jobs(symbols, fill_funding, "gap-funding"),
        "strategy14_bars": fill_s14_bars(),
    }


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    symbols = list_um_symbols()
    print("usdt symbols", len(symbols), flush=True)
    summary = {
        "symbols": len(symbols),
        "strategy14": download_strategy14(),
        "cmc": download_cmc(),
        "klines": download_klines(symbols),
        "funding": download_funding(symbols),
        "api_gaps": fill_api_gaps(symbols),
    }
    (ROOT / "download_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
