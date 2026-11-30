import os

TF_SECONDS = {"1m": 60, "3m": 180, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600,
              "2h": 7200, "4h": 14400, "6h": 21600, "8h": 28800, "12h": 43200, "1d": 86400}


def _s(n, d=""):
    return os.getenv(n, d).strip()


def _f(n, d):
    return float(_s(n, str(d)) or d)


def _i(n, d):
    return int(float(_s(n, str(d)) or d))


def _b(n, d):
    return _s(n, str(d)).lower() in ("1", "true", "yes", "si", "sí", "on")


def _l(n, d=""):
    return [x.strip().upper() for x in _s(n, d).split(",") if x.strip()]


def _tfs(raw):
    out = []
    for x in raw.split(","):
        x = x.strip().lower()
        if x in TF_SECONDS and x not in out:
            out.append(x)
    return out or ["4h"]


# ---- BingX / Telegram
BINGX_API_KEY = _s("BINGX_API_KEY")
BINGX_API_SECRET = _s("BINGX_API_SECRET")
BINGX_BASE_URL = _s("BINGX_BASE_URL", "https://open-api.bingx.com").rstrip("/")
HEDGE_MODE = _b("HEDGE_MODE", True)
TG_TOKEN = _s("TELEGRAM_BOT_TOKEN")
TG_CHAT = _s("TELEGRAM_CHAT_ID")

# true = papel: registra y sigue las operaciones en el bot, NO envia ordenes a BingX
DRY_RUN = _b("DRY_RUN", True)

# ---- escaneo
TIMEFRAMES = _tfs(_s("TIMEFRAMES") or _s("TIMEFRAME", "4h"))
CANDLES = _i("CANDLES", 300)
MIN_QUOTE_VOLUME = _f("MIN_QUOTE_VOLUME", 5_000_000)
EXCLUDE_PREFIX = _l("EXCLUDE_PREFIX", "NCCO,NCSK,NCFX,NCSI")
WHITELIST = _l("WHITELIST")
BLACKLIST = _l("BLACKLIST")
WORKERS = _i("WORKERS", 8)
RATE_PER_SEC = _f("RATE_PER_SEC", 8)
CLOSE_DELAY_SECS = _i("CLOSE_DELAY_SECS", 6)
SIDE_FILTER = _s("SIDE_FILTER", "BOTH").upper()
UNIVERSE_TTL = _i("UNIVERSE_TTL", 600)
SCAN_ON_START = _b("SCAN_ON_START", True)
SIGNAL_LOOKBACK = _i("SIGNAL_LOOKBACK", 1)          # velas hacia atras que se revisan (1 = solo la ultima cerrada)
MAX_SIGNALS_PER_CYCLE = _i("MAX_SIGNALS_PER_CYCLE", 5)
STATUS_EVERY_MIN = _i("STATUS_EVERY_MIN", 720)      # resumen de posiciones y estadisticas; 0 = apagado

# ---- costes
FEE_PCT = _f("FEE_PCT", 0.05)        # comision taker por lado, %
SLIP_PCT = _f("SLIP_PCT", 0.03)      # deslizamiento por lado, %
MAX_COST_R = _f("MAX_COST_R", 0.25)  # descarta señales con coste ida y vuelta > este valor en R

# ---- riesgo / ejecucion
RISK_PCT = _f("RISK_PCT", 0.5)       # % del equity arriesgado por operacion (las señales de tendencia estan correlacionadas)
LEVERAGE = _i("LEVERAGE", 3)
MAX_OPEN = _i("MAX_OPEN", 5)                 # solo REAL
PAPER_MAX_OPEN = _i("PAPER_MAX_OPEN", 0)     # papel: 0 = sin tope (se registran todas las señales; MAX_OPEN se simula luego con analiza_csv)
SIGNAL_MAX_AGE_SECS = _i("SIGNAL_MAX_AGE_SECS", 900)  # ignora señales de velas cerradas hace mas de esto (evita entrar con precio viejo al arrancar)
MONITOR_SECS = _i("MONITOR_SECS", 30)
MAX_SLIPPAGE_R = _f("MAX_SLIPPAGE_R", 0.15)
WEEKLY_LOSS_R = _f("WEEKLY_LOSS_R", 6)   # real: si las cerradas de 7 dias suman <= -N R, no se abren mas (0 = apagado)

PROX_R = _f("PROX_R", 0.5)                # aviso cuando el precio queda a menos de esto (en R) del stop (0 = apagado)
MAX_BARS = _i("MAX_BARS", 600)            # cierre a mercado tras N velas, como backtest.py (0 = sin limite)
FREEZE_ERRORS = _i("FREEZE_ERRORS", 3)    # errores operativos en 24 h que paran las entradas
FREEZE_HOURS = _f("FREEZE_HOURS", 12)     # duracion del freno operativo

STATE_FILE = _s("STATE_FILE", "state.json")

# ---- estrategia: ruptura Donchian + filtro EMA + stop/trailing por ATR
STRATEGY = dict(
    name=_s("STRATEGY", "momentum").lower(),   # momentum | donchian
    lookback=_i("MOM_LOOKBACK", 48),           # momentum: cambio de precio en N velas...
    thr=_f("MOM_THR", 3.0),                    # ...superior a THR x ATR (primer cierre que lo cumple)
    n_break=_i("BREAK_LEN", 20),     # ruptura del maximo/minimo de las ultimas N velas
    ema_len=_i("EMA_LEN", 100),      # solo largos sobre la EMA, solo cortos bajo ella
    atr_len=_i("ATR_LEN", 14),
    k_stop=_f("K_STOP", 3.0),        # stop inicial = K_STOP x ATR
    k_trail=_f("K_TRAIL", 3.0),      # trailing = extremo desde la entrada -/+ K_TRAIL x ATR
)
