# Alpaca capability check for strategy 12 and strategy 14

This folder checks whether Alpaca historical and paper APIs can express the two crypto rules. It does not place orders, and it does not change `config.py`.

```bash
python3 research/alpaca_crypto/run_capability_check.py
```

Optional paper credentials, used only to read the asset list:

- `APCA_API_KEY_ID`
- `APCA_API_SECRET_KEY`

Spot crypto bars are requested from `https://data.alpaca.markets`. If a required leg is missing, the script records the gap and does not score a substitute book.
