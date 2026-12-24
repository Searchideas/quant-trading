# Binance backtest for strategy 12 and strategy 14

`api.binance.com` and `fapi.binance.com` returned HTTP 451 from the machine that ran this check. `www.binance.com` market-data endpoints responded. Bulk prices, volume, and funding come from the public archive at `https://data.binance.vision`. The monthly daily-bar archive starts in January 2020, so November and December 2019 bars used to warm the 30-day entry screen come from the Binance market-data API. The archive's last daily bar is 22 December 2026 and its funding files stop in November 2026, so 23 December bars and December funding also come from that API. Strategy 12 also needs market cap, which Binance does not publish, so the entry screen uses CoinMarketCap historical listings.

```bash
python3 research/binance_crypto/download.py
python3 research/binance_crypto/backtest.py
```

The scripts place no orders and do not change `config.py`. Costs are 5 bp taker on every traded side. Cash earns nothing. Each book starts at $10,000.
