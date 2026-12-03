#!/usr/bin/env bash
# Descarga velas de 1 minuto de perpetuos USDT de Binance (data.binance.vision) y las convierte a .npz.
# Uso: ./download.sh  (deja los datos en backtest/data)
set -e
cd "$(dirname "$0")"; mkdir -p data
SYMS="BTCUSDT ETHUSDT SOLUSDT BNBUSDT XRPUSDT DOGEUSDT ADAUSDT AVAXUSDT LINKUSDT LTCUSDT DOTUSDT BCHUSDT TRXUSDT NEARUSDT SUIUSDT ATOMUSDT FILUSDT APTUSDT ARBUSDT OPUSDT INJUSDT UNIUSDT AAVEUSDT ETCUSDT XLMUSDT HBARUSDT TIAUSDT"
for s in $SYMS; do
  for y in 2024 2025 2026; do for m in 01 02 03 04 05 06 07 08 09 10 11 12; do
    f=$s-1m-$y-$m.zip; [ -f data/$f ] && continue
    c=$(curl -sS -m 90 -o data/$f -w "%{http_code}" "https://data.binance.vision/data/futures/um/monthly/klines/$s/1m/$f") || true
    [ "$c" != 200 ] && rm -f data/$f
  done; done
  python3 load.py $s data
done
