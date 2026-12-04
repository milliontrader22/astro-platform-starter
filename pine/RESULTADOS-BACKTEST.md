# Backtest de MARKET MAKER (toque EMA–nube Ichimoku)

Objetivo pedido: estrategia rentable **después de comisiones** con **≥ 5 operaciones al día**, multi-timeframe.

## Datos y método
- Futuros perpetuos de Binance (BTC, ETH, SOL), velas de 1 minuto del 01-12-2024 al 30-11-2026 (2 años).
- Temporalidades de entrada: 1m, 3m, 5m, 15m. Filtro de temporalidad superior: 15m, 1h, 4h (EMA 50 o nube Ichimoku), sin repintado.
- **Selección** de parámetros: dic-2024 → abr-2026. **Validación** con datos no usados: may-2026 → nov-2026.
- Comisiones: taker 0,05% por lado; o maker 0,02% (entradas y TP con orden límite) + 0,05% en el stop.
- El motor en Python se validó contra el backtester de TradingView (mismas operaciones, mismos precios).

## Qué se probó (≈ 13,5 millones de backtests)
- Ichimoku estándar (9/26/52) y lento (20/60/120); EMA 9/26/50/100.
- Filtros: cierre vs EMA, color de nube, pendiente de la EMA (3/5/10 velas), enfriamiento (0/5/15 velas).
- Salidas: TP/SL en % (0,2–2%) y en múltiplos de ATR (TP 1–4, SL 0,5–3).
- Sesiones (hora local con cambio horario): 24/7, solo laborables, Asia, Londres, Nueva York, solape Londres-NY, apertura Londres→cierre NY.
- Noticias de alto impacto de EE.UU. (486 eventos del calendario de TradingView): sin filtro, ±60 min, ±180 min, días sin noticias.

## Resultado
| Escenario | Combinaciones con ≥5 op/día | Rentables en selección | Rentables también en validación |
|---|---|---|---|
| Comisiones taker | 366.226 | **0** | **0** |
| Comisiones maker | 351.296 | 248 | 104 |
| Maker + filtros de sesión | — | ninguna sesión mejora operar 24/7 | — |
| Maker + sesiones + noticias ±60 min | 242.732 | 50 (todas 24/7 o laborables, ETH/SOL 1m) | 50, con profit factor ≈ 1,01–1,03 |

- Antes de comisiones la señal gana de media **0–2 pb por operación**; la comisión cuesta **5–10 pb**. Ninguna hora, día o sesión tiene una ventaja mayor que la comisión.
- Mejor candidato (SOL 1m, EMA 50, filtro EMA 50 en 15m, TP 1%, SL 1,5%, entrada límite): +68% en selección, +10% en validación con mi motor, pero **t-stat ≈ 1,3** (no significativo tras probar millones de combinaciones) y se vuelve negativo con 3 pb de deslizamiento.
- **Verificación en TradingView** (SOL 1m, may–nov 2026, comisión 0,03%): 821 operaciones, **−9,6%**, profit factor 0,98, drawdown máx. 39%.

## Conclusión
Con esta señal no existe una configuración que sea rentable de forma fiable haciendo 5–6 operaciones al día tras comisiones.
Los parámetros "ganadores" que aparecen son producto del azar (sobreajuste) y fallan en los datos no usados para elegirlos.

`market-maker-strategy.pine` queda con la configuración del mejor candidato para que puedas reproducir el backtest en TradingView,
**no** como recomendación para operar con dinero real.
