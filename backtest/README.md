# Backtest EMA Banda

Motor en numba que replica la lógica del indicador (validado contra el Probador de TradingView).

```bash
pip install numpy pandas numba
./download.sh                 # ~27 monedas × 35 meses de velas de 1 m (data.binance.vision)
python3 baseline.py           # v2 tal cual en BTC, 1m-1h
python3 search.py BTCUSDT 1500 res_btc.json 1,3,5,15,30,60   # búsqueda en una moneda
python3 basket.py 3000 5,15,30,60 res_basket.json 50000      # búsqueda en cesta de 15 monedas
python3 holdout.py res_basket.json                           # candidatos -> periodo de prueba
python3 robust.py; python3 randtest.py; python3 plateau.py   # monedas nuevas, aleatorio, sensibilidad
python3 final.py; python3 slip.py                            # métricas finales y deslizamiento
```

Periodos: entrenamiento 2024-01→2025-06, validación 2025-07→2026-02, prueba 2026-03→2026-11.
`holdout_cands.json` guarda los candidatos; el elegido (v3) es el índice 0 con el filtro de 1h activado.
