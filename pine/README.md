# EMA Banda (TradingView / Pine Script v6)

| Archivo | Qué es |
|---|---|
| `ema-banda-v2.pine` | Indicador v2 original (RR 1:1, ambas direcciones). Pierde tras comisiones. |
| `ema-banda-v3.pine` | Indicador v3 con los ajustes que salieron del backtest. **El que hay que usar.** |
| `ema-banda-v3-strategy.pine` | Misma lógica como `strategy()` para el Probador de estrategias. |

## Lógica común

- **Banda** entre EMA rápida y lenta; ATR 14 para todas las distancias.
- **Modo Auto**: tendencia (ruptura) de lunes a viernes, reversión (rango) el fin de semana.
- **Patrones**: envolvente (cuerpo mínimo en ATR) y pin bar.
- **SL** al otro lado de la vela señal + margen, con mínimo y máximo en ATR. **TP** = SL × RR.
- **Filtros**: ATR % del precio, vela gigante, separación, horario/días opcionales, comisión máxima en R.
- **Gestión**: una operación a la vez por gráfico; si una vela toca TP y SL cuenta como SL.
- **Tabla**: hoy, histórico y fecha/rango, con neto en R y $ descontadas comisiones.
- **Alertas**: «Cualquier llamada a la función alert()» + «Una vez por cierre de barra». Texto o JSON (n8n).

## Cambios de v3 respecto a v2

| Parámetro | v2 | v3 |
|---|---|---|
| Timeframe recomendado | — | **15m** |
| EMAs | 9 / 21 | 8 / 55 |
| Dirección | ambas | **solo cortos** |
| Filtro multi-timeframe | — | **sesgo EMA 9/21 de la última vela de 1h cerrada** |
| SL mínimo / máximo | 0,5 / 3 ATR | **3 / 3 ATR** |
| RR | 1:1 | **1:4** |
| Comisión máx. | 0,5 R | 0,2 R |
| Patrón tendencia | solo envolvente | envolvente o pin bar |
| Pendiente / persecución / estiramiento | 3 / 1 / 1 ATR | 5 / 1,5 / 2 ATR |
| Cuerpo envolvente | 0,3 ATR | 0,5 ATR |
| ATR % permitido | 0,01–0,5 % | 0,1–1 % |
| Vela gigante / separación | 3 ATR / 3 velas | desactivados |
| Riesgo por defecto | 1 % | **0,1 %** |

## Resultados del backtest (2024-01 → 2026-11, comisión 0,06 % por lado)

Código y metodología en `backtest/`. Datos: velas de 1 m de perpetuos de Binance (LBank no está en
TradingView ni tiene histórico descargable; los precios de los perpetuos principales son prácticamente iguales).

**v2 tal cual**: −0,33 R por operación en todos los timeframes (1 m a 1 h). Sin comisiones su ventaja era
~0; las comisiones (~0,37 R por operación) la hunden.

**Ninguna configuración en una sola moneda** llega a 5 operaciones/día con beneficio: por encima de
1 operación/día la ventaja bruta de esta lógica es cero (probado con 36 000 combinaciones en BTC).

**v3 en una cesta de 27 perpetuos, 15 m**:

| | Sin filtro 1h | **Con filtro 1h (v3)** |
|---|---|---|
| Operaciones/día (media / mediana) | 11,3 / 10 | **8,9 / 6** |
| Días con menos de 5 operaciones | 26 % | 44 % |
| Acierto | 23,4 % | 23,8 % |
| Neto por operación | +0,095 R | **+0,113 R** |
| Total | +1 137 R | +1 064 R |
| Profit factor | 1,11 | 1,14 |
| Drawdown máximo | 351 R | 345 R |
| Racha perdedora máxima | 149 | 123 |
| Meses positivos | 20 / 35 | 21 / 35 |

Validación:
- Selección en 2024-01→2025-06, validación 2025-07→2026-02, prueba en 2026-03→2026-11 sin usar.
- Funciona igual en 12 monedas que **no se usaron** para elegir los parámetros (11 de 12 positivas).
- Resiste cambiar casi cualquier parámetro por separado (no es un pico aislado).
- Supera a cortos aleatorios con el mismo SL/TP en +0,07 a +0,12 R por operación.
- Sigue positivo con 0,06 % extra de deslizamiento por lado (+0,065 R).
- El Probador de TradingView en SOLUSDT.P 15m da 358 operaciones, 24 % de acierto y +44,6 R,
  frente a 358 / 24 % / +45,1 R del motor propio.

### Riesgos

- **Solo cortos**: parte del beneficio viene de que las altcoins cayeron mucho en 2024-2026. Los largos
  con la misma lógica perdían. En un mercado alcista fuerte (como 2024-T1: −104 R) la estrategia pierde.
- **Drawdown grande**: ~345 R y rachas de 120+ pérdidas seguidas (acierto del 24 %). Con 1 % de riesgo
  por operación la cuenta se quema. Con 0,1 % el drawdown máximo ronda el 35 %.
- **Correlación**: hasta 27 cortos abiertos a la vez que suelen saltar juntos en un rebote.
- **Frecuencia**: la media es ~9/día en la cesta, pero no es diaria: 44 % de los días tienen menos de 5.
- Es una cesta: hay que poner el indicador (y una alerta) en cada una de las 27 monedas.

Monedas: BTC ETH SOL BNB XRP DOGE ADA AVAX LINK LTC DOT BCH TRX NEAR SUI ATOM FIL APT ARB OP INJ UNI
AAVE ETC XLM HBAR TIA (perpetuos USDT).
