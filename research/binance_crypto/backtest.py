#!/usr/bin/env python3
"""Backtest strategy 12 and strategy 14 on Binance public archive data.

Strategy 12 is the Han, Kang, and Ryu long-only rule on a value-weighted
crypto market. Prices and quote volume come from Binance USDT perpetual
daily bars, including contracts that later left the archive. Market cap
comes from CoinMarketCap historical listings, because Binance does not
publish market cap. A long perpetual pays funding when the rate is positive.

Strategy 14 buys Binance spot BTCUSDT and shorts the same coin quantity of
the BTCUSDT perpetual. The hedge is opened once, held, and closed once.
Funding settled while the hedge is open is applied to the short. The
position is not resized when the Bitcoin price changes, so later funding
cash uses the original coin quantity times the perpetual price.

Costs are 5 bp taker on every traded side. Cash earns nothing. Each book
starts at $10,000. Signals use only information already printed.
"""

from __future__ import annotations

import json
import os
import zipfile
from collections import defaultdict, deque
from io import TextIOWrapper
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("BINANCE_BT_ROOT", "/tmp/binance_bt"))
OUT = Path(os.environ.get("BINANCE_BT_OUT", Path(__file__).resolve().parent / "out"))
MEDIA = Path(os.environ.get(
    "BINANCE_BT_MEDIA",
    "/cursor/stores/bc-5322e5be-c98c-4031-aa43-db8e2759db82/media",
))
COST = 0.0005
START_CASH = 10_000.0
S12_START = "2020-01-01"
S12_END = "2026-12-23"
S14_START = "2020-08-11"
# Last completed 8-hour bar opens at 16:00 UTC on 23 Dec 2026 and closes at
# 00:00 UTC on 24 Dec 2026. The incomplete bar that opened on 24 Dec is excluded.
S14_PRICE_END = "2026-12-23 16:00:00"
S14_FUNDING_END = "2026-12-24 00:00:01"

STABLES = {
    "USDT", "USDC", "BUSD", "DAI", "TUSD", "FRAX", "USDP", "USDD", "GUSD", "FDUSD",
    "PYUSD", "USDE", "USD1", "RLUSD", "BFUSD", "USDG", "USTC", "UST", "SUSD", "LUSD",
    "EURC", "EURS", "AEUR", "USDJ", "USDK", "USDN", "PAX", "HUSD", "OUSD", "MIM",
    "XUSD", "USDS", "USDR", "CUSD", "CEUR", "TRYB", "IDRT", "BIDR",
}
INDEX_BASES = {"BTCDOM", "DEFI", "FOOTBALL", "BLUEBIRD"}


def read_zip_csv(path, header):
    with zipfile.ZipFile(path) as archive:
        name = archive.namelist()[0]
        with archive.open(name) as handle:
            first = handle.readline().decode("utf-8", "replace")
        with archive.open(name) as handle:
            text = TextIOWrapper(handle, encoding="utf-8")
            if first.lower().startswith(("open", "calc")):
                frame = pd.read_csv(text)
            else:
                frame = pd.read_csv(text, header=None)
                frame.columns = header[: frame.shape[1]]
    return frame


def split_symbol(symbol):
    base = symbol[:-4] if symbol.endswith("USDT") else symbol
    for prefix, mult in (("1000000", 1_000_000.0), ("1000", 1_000.0), ("100", 100.0)):
        if base.startswith(prefix) and len(base) > len(prefix) and not base[len(prefix):].isdigit():
            return base[len(prefix):], mult
    return base, 1.0


def summarize_daily(series):
    r = series.dropna()
    wealth = (1 + r).cumprod()
    peak = wealth.cummax()
    mean = float(r.mean())
    std = float(r.std(ddof=1))
    return {
        "n": int(len(r)),
        "start": str(r.index[0].date()),
        "end": str(r.index[-1].date()),
        "mean_ann": mean * 365,
        "std_ann": std * np.sqrt(365),
        "sharpe": (mean / std) * np.sqrt(365) if std else None,
        "cum_return_pct": float((wealth.iloc[-1] - 1) * 100),
        "end_value_10k": float(START_CASH * wealth.iloc[-1]),
        "mdd": float((wealth / peak - 1).min()),
    }


def load_perp_panel():
    frames = []
    bad = 0
    folder = ROOT / "um_daily"
    names = [name for name in os.listdir(folder) if name.endswith(".zip")]
    header = [
        "open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore",
    ]
    for i, name in enumerate(names):
        symbol = name.split("-1d-")[0]
        try:
            frame = read_zip_csv(folder / name, header)
        except Exception:
            bad += 1
            continue
        frame["open_time"] = pd.to_numeric(frame["open_time"], errors="coerce")
        frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
        frame["quote_volume"] = pd.to_numeric(frame["quote_volume"], errors="coerce")
        frame = frame.dropna(subset=["open_time", "close", "quote_volume"])
        frame = frame[frame["close"] > 0]
        frame["date"] = pd.to_datetime(frame["open_time"].astype("int64"), unit="ms", utc=True).dt.tz_localize(None).dt.normalize()
        frame["symbol"] = symbol
        frames.append(frame[["date", "symbol", "close", "quote_volume"]])
        if (i + 1) % 4000 == 0:
            print("klines", i + 1, "of", len(names), flush=True)
    panel = pd.concat(frames, ignore_index=True)
    panel = panel.drop_duplicates(["date", "symbol"], keep="last")
    print("panel rows", len(panel), "symbols", panel["symbol"].nunique(), "bad", bad, flush=True)
    return panel


def load_mcap():
    book = {}
    folder = ROOT / "cmc"
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".csv"):
            continue
        day = name[:-4]
        if day < "2019-08-01" or day > S12_END:
            continue
        frame = pd.read_csv(folder / name, usecols=["symbol", "price", "marketCap"])
        frame["symbol"] = frame["symbol"].astype(str).str.upper()
        frame["price"] = pd.to_numeric(frame["price"], errors="coerce")
        frame["marketCap"] = pd.to_numeric(frame["marketCap"], errors="coerce")
        frame = frame.dropna()
        frame = frame[(frame["marketCap"] > 0) & (frame["price"] > 0)]
        by_sym = {}
        for rec in frame.itertuples(index=False):
            by_sym.setdefault(rec.symbol, []).append((float(rec.price), float(rec.marketCap)))
        book[pd.Timestamp(day)] = by_sym
    print("mcap days", len(book), flush=True)
    return book


def match_cap(candidates, coin_price):
    viable = [cap for px, cap in candidates if 0.25 <= (px / coin_price) <= 4.0]
    return max(viable) if viable else None


def build_market(panel, mcap):
    panel = panel.copy()
    split = panel["symbol"].map(split_symbol)
    panel["base"] = split.map(lambda item: item[0])
    panel["mult"] = split.map(lambda item: item[1])
    panel = panel[~panel["base"].isin(STABLES | INDEX_BASES)]
    panel = panel.sort_values(["date", "symbol"])

    by_day = {dt: group for dt, group in panel.groupby("date", sort=True)}
    dates = sorted(by_day)
    vol_hist = defaultdict(lambda: deque(maxlen=30))
    cap_hist = defaultdict(lambda: deque(maxlen=30))
    prev_close = {}
    prev_cap = {}
    prev_eligible = set()
    last_cap = {}
    last_cap_date = {}
    rows = []
    holdings = {}
    for dt in dates:
        day = by_day[dt]
        close = {}
        cap = {}
        eligible = set()
        day_caps = mcap.get(dt, {})
        for rec in day.itertuples(index=False):
            sym = rec.symbol
            close[sym] = float(rec.close)
            vol_hist[sym].append(float(rec.quote_volume))
            coin_price = float(rec.close) / float(rec.mult)
            raw_cap = match_cap(day_caps.get(rec.base, []), coin_price)
            cap_val = float(raw_cap) if raw_cap is not None else np.nan
            if not np.isfinite(cap_val) and sym in last_cap:
                age = (dt - last_cap_date[sym]).days
                if 0 < age <= 7:
                    cap_val = last_cap[sym]
            if np.isfinite(cap_val):
                if raw_cap is not None:
                    last_cap[sym] = float(raw_cap)
                    last_cap_date[sym] = dt
                cap_hist[sym].append(cap_val)
                cap[sym] = cap_val
            else:
                cap_hist[sym].append(np.nan)
            if len(vol_hist[sym]) < 30:
                continue
            if sum(vol_hist[sym]) / 30 < 1_000_000:
                continue
            caps = list(cap_hist[sym])
            if len(caps) < 30 or any(not np.isfinite(value) for value in caps):
                continue
            if (sum(caps) / 30) < 1_000_000:
                continue
            eligible.add(sym)
        if prev_eligible:
            num = den = 0.0
            raw = {}
            for sym in prev_eligible:
                if sym not in close or sym not in prev_close or prev_close[sym] <= 0:
                    continue
                ratio = close[sym] / prev_close[sym]
                if ratio > 10 or ratio < 0.1:
                    continue
                weight = prev_cap.get(sym)
                if not weight or weight <= 0:
                    continue
                raw[sym] = weight
                num += weight * (ratio - 1)
                den += weight
            ret = num / den if den else np.nan
            rows.append((dt, ret, len(raw), den))
            total = sum(raw.values())
            holdings[dt] = {sym: weight / total for sym, weight in raw.items()} if total else {}
        else:
            rows.append((dt, np.nan, 0, 0.0))
            holdings[dt] = {}
        prev_close, prev_cap, prev_eligible = close, cap, eligible
    market = pd.DataFrame(rows, columns=["date", "ret", "n", "mcap"]).set_index("date")
    return market, holdings


def tercile_signal(market, lookback=28, min_hist=60):
    # A day with no eligible market is left missing. Filling it with zero
    # would invent a flat return and pull the later top-third cutoff down.
    wealth = (1 + market).cumprod()
    look = wealth / wealth.shift(lookback) - 1
    signal = pd.Series(False, index=market.index)
    cutoff = pd.Series(np.nan, index=market.index)
    ready = pd.Series(False, index=market.index)
    hist = []
    for dt, value in look.items():
        if pd.isna(value):
            continue
        if len(hist) >= min_hist:
            q = float(np.quantile(hist, 2 / 3))
            cutoff.loc[dt] = q
            signal.loc[dt] = value >= q
            ready.loc[dt] = True
        hist.append(float(value))
    return signal, look, cutoff, ready


def strategy_path(market, signal, weights, hold, offset, cost):
    dates = list(market.index)
    state = 0
    prev_w = {}
    rows = []
    for i, dt in enumerate(dates):
        if i == 0:
            continue
        if (i - 1 - offset) % hold == 0 and (i - 1) >= offset:
            state = 1 if bool(signal.iloc[i - 1]) else 0
        target = weights.get(dt, {}) if state == 1 else {}
        ids = set(prev_w) | set(target)
        traded = sum(abs(target.get(sym, 0.0) - prev_w.get(sym, 0.0)) for sym in ids)
        gross = float(market.loc[dt]) if state == 1 and pd.notna(market.loc[dt]) else 0.0
        net = gross - cost * traded
        rows.append((dt, gross, net, state, traded, len(target)))
        prev_w = target
    return pd.DataFrame(rows, columns=["date", "gross", "net", "state", "traded", "n_held"]).set_index("date")


def load_daily_funding():
    rows = []
    bad = 0
    folder = ROOT / "um_funding"
    header = ["calc_time", "funding_interval_hours", "last_funding_rate"]
    names = [name for name in os.listdir(folder) if name.endswith(".zip")]
    for i, name in enumerate(names):
        symbol = name.split("-funding-")[0]
        try:
            frame = read_zip_csv(folder / name, header)
        except Exception:
            bad += 1
            continue
        frame["calc_time"] = pd.to_numeric(frame["calc_time"], errors="coerce")
        frame["last_funding_rate"] = pd.to_numeric(frame["last_funding_rate"], errors="coerce")
        frame = frame.dropna(subset=["calc_time", "last_funding_rate"])
        frame["date"] = pd.to_datetime(frame["calc_time"].astype("int64"), unit="ms", utc=True).dt.tz_localize(None).dt.normalize()
        grouped = frame.groupby("date")["last_funding_rate"].sum()
        for dt, value in grouped.items():
            rows.append((dt, symbol, float(value)))
        if (i + 1) % 4000 == 0:
            print("funding files", i + 1, "of", len(names), flush=True)
    out = pd.DataFrame(rows, columns=["date", "symbol", "funding"])
    print("funding rows", len(out), "bad", bad, flush=True)
    return out


def apply_funding(books, weights, funding_map, index):
    nets = []
    drags = []
    missing = []
    for book in books:
        rows = []
        # Rebuild the held weights from the book state. The price path already
        # stored state and traded cost inside net. Funding is charged on the
        # weights held that day.
        prev = {}
        dates = list(index)
        # book index starts one day after the market index
        for dt in dates:
            state = int(book["state"].loc[dt]) if dt in book.index else 0
            target = weights.get(dt, {}) if state == 1 else {}
            day_f = funding_map.get(dt, {})
            drag = 0.0
            miss = 0.0
            for sym, weight in target.items():
                if sym in day_f:
                    drag += weight * day_f[sym]
                else:
                    miss += weight
            price_net = float(book["net"].loc[dt]) if dt in book.index else 0.0
            rows.append((dt, price_net - drag, drag, miss, state))
            prev = target
        frame = pd.DataFrame(rows, columns=["date", "net", "drag", "missing", "state"]).set_index("date")
        nets.append(frame["net"])
        drags.append(frame["drag"])
        missing.append(frame["missing"])
    return (
        sum(nets) / len(nets),
        sum(drags) / len(drags),
        sum(missing) / len(missing),
    )


def run_strategy12():
    print("loading perpetual panel", flush=True)
    panel = load_perp_panel()
    print("loading market caps", flush=True)
    mcap = load_mcap()
    print("building market", flush=True)
    market, weights = build_market(panel, mcap)
    market = market.loc[:S12_END]
    signal, look, cutoff, ready = tercile_signal(market["ret"])
    books = [strategy_path(market["ret"], signal, weights, 5, offset, COST) for offset in range(5)]
    idx = market.loc[S12_START:S12_END].index
    idx = idx[idx > market.index[0]]
    price_net = sum(book["net"].reindex(idx).fillna(0) for book in books) / 5
    share = sum(book["state"].reindex(idx).fillna(0) for book in books) / 5
    market_ret = market["ret"].reindex(idx)

    print("loading funding", flush=True)
    daily = load_daily_funding()
    funding_map = {}
    for rec in daily.itertuples(index=False):
        funding_map.setdefault(rec.date, {})[rec.symbol] = rec.funding
    funded_net, drag, miss = apply_funding(books, weights, funding_map, idx)
    fund_end = pd.Timestamp(S12_END)
    funded_idx = idx[idx <= fund_end]

    path = pd.DataFrame({
        "market_ret": market_ret,
        "lookback_28": look.reindex(idx),
        "top_third_cutoff": cutoff.reindex(idx),
        "signal_long": signal.reindex(idx).astype(int),
        "share_long": share,
        "price_net_5bp": price_net,
        "funding_drag": drag,
        "funding_weight_missing": miss,
        "net_after_funding": funded_net,
        "eligible_names": market["n"].reindex(idx),
    })
    path["price_equity"] = START_CASH * (1 + path["price_net_5bp"].fillna(0)).cumprod()
    path["funded_equity"] = START_CASH * (1 + path["net_after_funding"].fillna(0)).cumprod()
    path["market_equity"] = START_CASH * (1 + path["market_ret"].fillna(0)).cumprod()
    path.to_csv(OUT / "strategy12_path.csv")

    last_signal_day = path.index[-1]
    result = {
        "universe": "Binance USDT-M perpetual archive, including later-missing contracts",
        "market_cap": "CoinMarketCap historical listings matched by symbol and price",
        "entry": "30-day average perpetual quote volume and matched market cap both at least $1 million",
        "cost": "5 bp on traded weight; cash earns nothing",
        "start_cash": START_CASH,
        "price_window": [S12_START, str(path.index[-1].date())],
        "funding_window_end": S12_END,
        "symbols_in_panel": int(panel["symbol"].nunique()),
        "median_names": float(market.loc[S12_START:, "n"].median()),
        "first_signal_ready": str(ready[ready].index[0].date()) if ready.any() else None,
        "share_long": float(path["share_long"].mean()),
        "price_only_after_5bp": summarize_daily(path["price_net_5bp"]),
        "after_5bp_and_funding_through_funding_end": summarize_daily(path.loc[funded_idx, "net_after_funding"]),
        "market_buy_and_hold": summarize_daily(path["market_ret"].dropna()),
        "last_signal_long": int(path["signal_long"].iloc[-1]),
        "last_lookback_28": None if pd.isna(path["lookback_28"].iloc[-1]) else float(path["lookback_28"].iloc[-1]),
        "last_cutoff": None if pd.isna(path["top_third_cutoff"].iloc[-1]) else float(path["top_third_cutoff"].iloc[-1]),
        "last_signal_day": str(last_signal_day.date()),
        "december_share_long": float(path.loc["2026-12-01":, "share_long"].mean()) if (path.index >= "2026-12-01").any() else None,
        "mean_missing_funding_weight_when_long": float(path.loc[path["share_long"] > 0, "funding_weight_missing"].mean()) if (path["share_long"] > 0).any() else None,
    }
    result["after_5bp_and_funding"] = summarize_daily(path["net_after_funding"])
    yearly = []
    for year, frame in path.groupby(path.index.year):
        yearly.append({
            "year": int(year),
            "end": str(frame.index[-1].date()),
            "after_funding_end_value": float(frame["funded_equity"].iloc[-1]),
            "price_only_end_value": float(frame["price_equity"].iloc[-1]),
            "market_end_value": float(frame["market_equity"].iloc[-1]),
            "share_long": float(frame["share_long"].mean()),
        })
    result["year_end_values"] = yearly
    result["last_share_long"] = float(path["share_long"].iloc[-1])
    return result, path


def load_s14():
    folder = ROOT / "s14"
    kcols = [
        "open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_volume", "trades", "taker_base", "taker_quote", "ignore",
    ]

    def load_kind(prefix, header):
        frames = []
        for name in sorted(os.listdir(folder)):
            if name.startswith(prefix + "-") and name.endswith(".zip"):
                frames.append(read_zip_csv(folder / name, header))
        if not frames:
            raise SystemExit(f"no files for {prefix}")
        return pd.concat(frames, ignore_index=True)

    def prep(frame, column):
        frame = frame.copy()
        frame["open_time"] = pd.to_numeric(frame["open_time"], errors="coerce")
        frame = frame.dropna(subset=["open_time"])
        frame["open_time"] = frame["open_time"].astype("int64")
        frame.loc[frame["open_time"] > 10**14, "open_time"] = frame.loc[frame["open_time"] > 10**14, "open_time"] // 1000
        frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
        frame = frame.dropna(subset=["close"]).drop_duplicates("open_time").sort_values("open_time")
        return frame[["open_time", "close"]].rename(columns={"close": column})

    spot = prep(load_kind("spot8h", kcols), "spot")
    perp = prep(load_kind("um8h", kcols), "perp")
    fund = load_kind("funding", ["calc_time", "funding_interval_hours", "last_funding_rate"])
    fund["calc_time"] = pd.to_numeric(fund["calc_time"], errors="coerce")
    fund["last_funding_rate"] = pd.to_numeric(fund["last_funding_rate"], errors="coerce")
    fund = fund.dropna().drop_duplicates("calc_time").sort_values("calc_time")
    px = spot.merge(perp, on="open_time", how="inner").sort_values("open_time")
    px["dt"] = pd.to_datetime(px["open_time"], unit="ms", utc=True)
    fund["dt"] = pd.to_datetime(fund["calc_time"], unit="ms", utc=True)
    return px, fund


def run_strategy14():
    px, fund = load_s14()
    px = px[(px["dt"] >= S14_START) & (px["dt"] <= S14_PRICE_END)].reset_index(drop=True)
    fund = fund[(fund["dt"] >= S14_START) & (fund["dt"] <= S14_FUNDING_END)].copy()
    if px.empty or fund.empty:
        raise SystemExit("strategy 14 inputs are empty")

    entry = px.iloc[0]
    spot0 = float(entry["spot"])
    perp0 = float(entry["perp"])
    # $10,000 buys spot. The same coin quantity is shorted on the perpetual.
    qty = START_CASH / spot0
    cash = START_CASH - qty * spot0
    cash -= COST * qty * spot0
    cash -= COST * qty * perp0
    entry_time = entry["dt"]

    # Funding timestamps strictly after entry and at or before each mark.
    fund_rows = list(fund.itertuples(index=False))
    fund_i = 0
    marks = []
    funding_paid = []
    for rec in px.itertuples(index=False):
        bar_close = rec.dt + pd.Timedelta(hours=8)
        # Binance funding timestamps can land a few milliseconds after the hour.
        while fund_i < len(fund_rows) and fund_rows[fund_i].dt.floor("h") <= bar_close:
            stamp = fund_rows[fund_i]
            if stamp.dt.floor("h") > entry_time:
                # Short receives the funding rate when it is positive.
                # Notional uses the perpetual close of the bar that ends at or after
                # the settlement, which is known when this mark is taken.
                cash += float(stamp.last_funding_rate) * qty * float(rec.perp)
                funding_paid.append(float(stamp.last_funding_rate))
            fund_i += 1
        equity = cash + qty * float(rec.spot) + qty * (perp0 - float(rec.perp))
        marks.append((rec.dt, equity, float(rec.spot), float(rec.perp)))

    path = pd.DataFrame(marks, columns=["dt", "equity_gross_of_exit", "spot", "perp"])
    # Close both legs on the last mark.
    last = path.iloc[-1]
    exit_cost = COST * qty * float(last["spot"]) + COST * qty * float(last["perp"])
    path["equity"] = path["equity_gross_of_exit"]
    path.loc[path.index[-1], "equity"] = float(last["equity_gross_of_exit"]) - exit_cost
    path["ret"] = path["equity"].pct_change()
    path.loc[path.index[0], "ret"] = path["equity"].iloc[0] / START_CASH - 1
    path.to_csv(OUT / "strategy14_path.csv", index=False)

    rets = path["ret"].to_numpy()
    wealth = path["equity"].to_numpy() / START_CASH
    peak = np.maximum.accumulate(wealth)
    periods = 3 * 365
    mean = float(np.mean(rets) * periods)
    vol = float(np.std(rets, ddof=1) * np.sqrt(periods))
    rates = np.asarray(funding_paid, dtype=float)
    result = {
        "rule": "long spot BTCUSDT, short the same coin quantity of the BTCUSDT perpetual, hold, close once",
        "rebalance_every_8h": False,
        "exit_when_funding_negative": False,
        "cost": "5 bp taker on each of the four sides at the open and the close",
        "start_cash": START_CASH,
        "entry": str(entry_time),
        "exit": str(path["dt"].iloc[-1]),
        "spot_entry": spot0,
        "perp_entry": perp0,
        "quantity_btc": qty,
        "funding_settlements_while_held": int(len(rates)),
        "share_funding_negative": float((rates < 0).mean()) if len(rates) else None,
        "positive_funding_sum": float(rates[rates > 0].sum()) if len(rates) else None,
        "negative_funding_sum": float(rates[rates < 0].sum()) if len(rates) else None,
        "funding_sum": float(rates.sum()) if len(rates) else None,
        "n_marks": int(len(path)),
        "end_value_10k": float(path["equity"].iloc[-1]),
        "sharpe": (mean / vol) if vol else None,
        "mean_ann": mean,
        "std_ann": vol,
        "mdd": float((wealth / peak - 1).min()),
        "exit_cost": float(exit_cost),
    }
    return result, path


def plot_strategy12(path):
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(path.index, path["funded_equity"], label="Strategy 12 after 5 bp and funding", color="#1f4e79")
    ax.plot(path.index, path["price_equity"], label="Strategy 12 after 5 bp, before funding", color="#4f8fba", linewidth=1)
    ax.plot(path.index, path["market_equity"], label="Perpetual market buy and hold", color="#b85c38", linewidth=1)
    ax.set_title("Strategy 12 on Binance USDT perpetuals, from $10,000")
    ax.set_ylabel("Account value, dollars")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(MEDIA / "binance-strategy12-equity.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(path.index, path["lookback_28"], label="Market 28-day return", color="#1f4e79", linewidth=0.8)
    ax.plot(path.index, path["top_third_cutoff"], label="Top-third cutoff", color="#b85c38", linewidth=0.8)
    ax.set_title("Strategy 12 signal inputs")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(MEDIA / "binance-strategy12-signal.png", dpi=140)
    plt.close(fig)


def plot_strategy14(path):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(path["dt"], path["equity"], color="#1f4e79")
    ax.set_title("Strategy 14 held spot-perpetual hedge, from $10,000")
    ax.set_ylabel("Account value, dollars")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(MEDIA / "binance-strategy14-equity.png", dpi=140)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    MEDIA.mkdir(parents=True, exist_ok=True)
    s14, path14 = run_strategy14()
    plot_strategy14(path14)
    print("strategy 14", json.dumps(s14, indent=2), flush=True)
    s12, path12 = run_strategy12()
    plot_strategy12(path12)
    print("strategy 12", json.dumps(s12, indent=2), flush=True)
    summary = {"strategy_12": s12, "strategy_14": s14}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
