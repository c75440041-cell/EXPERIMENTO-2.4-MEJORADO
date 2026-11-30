# Bot de tendencia/momentum para BingX + Telegram + Railway (papel por defecto)

Un solo bot con dos estrategias intercambiables (`STRATEGY=momentum|donchian`), el mismo trader para papel y real,
y herramientas de validación honestas. **Arranca en papel (`DRY_RUN=true`) y no envía ninguna orden a BingX.**

## Estado real de la evidencia (con tus propios datos)
| Qué | Resultado en TEST (fuera de muestra) |
|---|---|
| Búsqueda en 240 combinaciones (screener) | R neto medio −0.038 · solo 18 % positivas · mejor t = 1.58 (por azar se espera ~2.76) |
| Donchian 20 + EMA100, trailing 3 ATR, 4h | R −0.062, t −1.03 (las 18 variantes Donchian 4h son negativas) |
| Momentum 48 velas > 3 ATR, trailing 3 ATR, 4h | R +0.02, t 0.56, ≈ 0 con costes ×2 |

**Ninguna estrategia tiene ventaja demostrada.** Por eso el valor por defecto es papel: el bot recoge datos nuevos y
`analiza_csv.py` decide con criterios fijos. No pases a real sin un PASA.

## Estrategias
- **momentum** (defecto): al cierre de una vela, si el precio se movió más de `MOM_THR` ATR en `MOM_LOOKBACK` velas
  (primer cierre que lo cumple), LONG si subió, SHORT si bajó.
- **donchian**: LONG si cierra sobre el máximo de `BREAK_LEN` velas y sobre la EMA`EMA_LEN`; SHORT al revés.
- Salida común: stop inicial `K_STOP` ATR; trailing a `K_TRAIL` ATR del extremo (solo a favor); sin objetivo fijo.
  Una operación por moneda. Costes: comisión + deslizamiento en R.

## Seguridad y cambios respecto a versiones anteriores
- **Papel sin tope** (`PAPER_MAX_OPEN=0`): registra todas las señales para juntar datos rápido; `MAX_OPEN` se simula después.
- **Freno semanal en real** (`WEEKLY_LOSS_R=6`): si las reales de 7 días suman ≤ −6 R no se abren más.
- **No reabre en la misma vela** en que cierra (igual que el backtest).
- **Señales viejas ignoradas** (`SIGNAL_MAX_AGE_SECS=900`): al arrancar no entra con el precio de una vela cerrada hace horas.
- Estado guardado de forma atómica; sin spam de Telegram por señales omitidas.

## Archivos
| Archivo | Función |
|---|---|
| main.py | Escáner por cierre de vela, señales, estado periódico |
| strategy.py | Señales (momentum, donchian) y regla de gestión única (`advance`) para backtest, papel y real |
| trader.py | Papel o real: apertura, trailing, cierre, estadísticas, freno semanal |
| backtest.py | Backtest con datos reales de BingX (`--strategy momentum|donchian`) |
| analiza_csv.py | TRAIN/TEST, error agrupado por semana, costes ×2/×3, sin mejores monedas, cuenta con MAX_OPEN, veredicto |
| screener.py · selftest.py | Búsqueda masiva con calibración del azar y prueba del propio método |
| bingx.py · telegram_bot.py · indicators.py · config.py | Soporte |

## Paso 1 · Validar
```
pip install -r requirements.txt
python backtest.py --strategy momentum --tfs 4h --symbols 100 --days 730 --out trades.csv
python backtest.py --strategy donchian --tfs 4h --symbols 100 --days 730 --out trades_d.csv
python analiza_csv.py --file trades.csv --split-frac 0.6
```
Criterio (fijado antes de mirar): en TEST R neto > 0 con t ≥ 2, IC95 % sin 0, positivo con costes ×2 y sin las 5 mejores
monedas, LONG y SHORT positivos, cuenta con `MAX_OPEN` > 0 y n ≥ 300. Solo "PASA" si se cumplen todos.

## Paso 2 · Papel (semanas)
Despliega con `DRY_RUN=true`. Cada cierre llega por Telegram con el acumulado. Después:
```
python analiza_csv.py --state state.json --tf 4h
```
Todo lo del papel cuenta como fuera de muestra. Hacen falta ≥ 300 operaciones.

## Paso 3 · Real (solo si 1 y 2 dan PASA)
`DRY_RUN=false`, empieza en demo (`BINGX_BASE_URL=https://open-api-vst.bingx.com`) y con `RISK_PCT` pequeño.
Entrada a mercado + STOP_MARKET; el trailing mueve el stop en BingX (nuevo antes de cancelar el viejo). Si no se puede
colocar el stop inicial, la posición se cierra al instante.

## Railway
1. Sube todos los archivos a GitHub y despliega desde el repo. 2. Variables: las de `.env.example`
(mínimo `TELEGRAM_BOT_TOKEN` y `TELEGRAM_CHAT_ID`). **Las variables de Railway pisan los valores por defecto:**
borra las de bots anteriores. 3. Crea un Volume en `/data` y pon `STATE_FILE=/data/state.json`.
4. Claves de BingX solo en real: permisos de lectura y trading de futuros, sin retiros.

## Límites
- Las pérdidas de tendencia/momentum llegan en rachas; son normales aunque la estrategia fuera buena.
- No se modela el funding de los perpetuos; el deslizamiento real en monedas pequeñas suele superar el 0.03 %.
- El universo de backtest son monedas activas hoy (sesgo de supervivencia). No es consejo financiero.
