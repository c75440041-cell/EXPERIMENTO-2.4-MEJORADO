import logging
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import config
import telegram_bot as tg
from bingx import BingX, BingXError, to_df
from strategy import Params, cost_r, run_trend
from trader import Trader, _px

logging.basicConfig(stream=sys.stdout, level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("main")

bx = BingX()
params = Params(**config.STRATEGY)
trader = Trader(bx, params)
sig_lock = threading.Lock()
_uni = {"t": 0.0, "syms": []}
_uni_lock = threading.Lock()
_last_status = {}
_last_warn = {}


def tf_ms(tf):
    return config.TF_SECONDS[tf] * 1000


def strat_desc():
    if params.name == "momentum":
        return f"momentum {params.lookback} velas > {params.thr:g} ATR"
    return f"ruptura {params.n_break} velas · EMA{params.ema_len}"


def why(sg, long, tf):
    when = hhmm(sg["bar_time"] + tf_ms(tf))
    if params.name == "momentum":
        return (f"Momentum: movimiento de {sg['brk']:.1f} ATR en {params.lookback} velas "
                f"({'al alza' if long else 'a la baja'}) · vela cerrada {when}")
    return (f"Ruptura del {'máximo' if long else 'mínimo'} de {params.n_break} velas (+{sg['brk']:.1f} ATR) · "
            f"precio {'sobre' if long else 'bajo'} la EMA{params.ema_len} · vela cerrada {when}")


def hhmm(ms):
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%d/%m %H:%M UTC")


# ---------------------------------------------------------------- universo
def universe():
    with _uni_lock:
        if _uni["syms"] and time.time() - _uni["t"] < config.UNIVERSE_TTL:
            return list(_uni["syms"])
        try:
            cs = bx.contracts()
            try:
                tk = {t["symbol"]: t for t in bx.tickers()}
            except BingXError:
                tk = {}
        except Exception:  # noqa
            if _uni["syms"]:
                return list(_uni["syms"])
            raise
        out = []
        for c in cs:
            s = c.get("symbol", "")
            if not s.endswith("-USDT") or int(c.get("status", 1)) != 1:
                continue
            base = s.split("-")[0].upper()
            if any(s.upper().startswith(p) for p in config.EXCLUDE_PREFIX):
                continue
            if config.WHITELIST and base not in config.WHITELIST and s.upper() not in config.WHITELIST:
                continue
            if base in config.BLACKLIST or s.upper() in config.BLACKLIST:
                continue
            t = tk.get(s, {})
            try:
                qv = float(t.get("quoteVolume") or 0) or float(t.get("volume") or 0) * float(t.get("lastPrice") or 0)
            except Exception:  # noqa
                qv = 0
            if tk and qv < config.MIN_QUOTE_VOLUME:
                continue
            out.append(s)
        out.sort()
        _uni.update(t=time.time(), syms=out)
        return list(out)


# ---------------------------------------------------------------- analisis
def analyze(sym, tf):
    try:
        df = to_df(bx.klines(sym, tf, config.CANDLES), tf_ms(tf))
        if len(df) < params.warmup + 5:
            return None
        res = run_trend(df, params)
        res["symbol"] = sym
        res["times"] = df["time"].values
        return res
    except Exception as e:  # noqa
        return {"error": f"{type(e).__name__}: {e}"}


# ---------------------------------------------------------------- mensajes
def fmt_signal(sym, tf, sg, mode_txt, extra=""):
    long = sg["dir"] == 1
    risk_pct = abs(sg["entry"] - sg["sl"]) / sg["entry"] * 100
    cr = cost_r(sg["entry"], sg["sl"], config.FEE_PCT, config.SLIP_PCT)
    return (
        f"{'🟢▲ LONG' if long else '🔴▼ SHORT'} · <b>{sym}</b> · {tf} · tendencia\n"
        f"{why(sg, long, tf)}\n"
        f"━━━━━━━━━━━━━━\n"
        f"📍 Entrada: <code>{_px(sg['entry'])}</code>\n"
        f"🛑 Stop inicial: <code>{_px(sg['sl'])}</code> ({params.k_stop:g} ATR · riesgo {risk_pct:.2f}% · coste fees+slip ≈ {cr:.2f}R)\n"
        f"🔁 Salida: trailing {params.k_trail:g} ATR desde el {'máximo' if long else 'mínimo'} tras la entrada (solo a favor, sin objetivo fijo)\n"
        f"━━━━━━━━━━━━━━\n"
        f"{mode_txt}{extra}"
    )


def process_signal(sym, tf, sg):
    key = f"SIG|{sym}|{tf}|{sg['dir']}|{sg['bar_time']}"
    with sig_lock:
        if trader.seen(key):
            return False
        trader.mark_seen(key)
        if config.SIDE_FILTER == "LONG" and sg["dir"] != 1:
            return False
        if config.SIDE_FILTER == "SHORT" and sg["dir"] != -1:
            return False
        if trader.has_trade(sym):
            return False                       # ya hay operacion en este simbolo: se deja correr el trailing
        if trader.exited_on_or_after(sym, sg["bar_time"]):
            return False                       # cerro en esta misma vela: el backtest tampoco reabre
        if trader.frozen():
            log.info("Freno operativo activo: señal %s omitida", sym)
            return False
        if trader.halted():
            log.info("Freno semanal activo: señal %s omitida", sym)
            return False
        limit = config.PAPER_MAX_OPEN if config.DRY_RUN else config.MAX_OPEN
        if limit and trader.open_count() >= limit:
            log.info("Señal omitida (máx. %d posiciones): %s %s", limit, sym, tf)
            return False
        try:
            ok, info = trader.open_trade(sym, tf, sg, sg["bar_time"])
        except Exception as e:  # noqa
            ok, info = False, f"error: {e}"
        if not ok:
            tg.send(fmt_signal(sym, tf, sg, "⛔ <b>NO operada</b>: ", str(info)))
        elif info.get("paper"):
            tg.send(fmt_signal(sym, tf, sg, "📝 <b>MODO PAPEL</b>: operación registrada en el bot, sin órdenes en BingX"))
        else:
            extra = (f"💰 Equity {info['equity']:.2f} USDT · riesgo {info['risk_usdt']:.2f} USDT ({config.RISK_PCT}%)\n"
                     f"📦 Cantidad {info['qty']} · nominal {info['notional']:.2f} · margen {info['margin']:.2f} · "
                     f"x{config.LEVERAGE} aislado" + (" · ⚠️ limitada por margen" if info["capped"] else "") + "\n"
                     f"🆔 " + ", ".join(f"{k}={v}" for k, v in info["ids"].items()))
            tg.send(fmt_signal(sym, tf, sg, "⚡ <b>OPERADO EN BINGX</b>\n", extra))
        return True


def send_status(tf):
    if config.STATUS_EVERY_MIN <= 0:
        return
    now = time.time()
    if now - _last_status.get(tf, 0) < config.STATUS_EVERY_MIN * 60:
        return
    _last_status[tf] = now
    tg.send(f"📋 <b>Estado · {tf}</b> · {hhmm(now * 1000)}\n{trader.open_text()}\n\n{trader.stats_text()}")


# ---------------------------------------------------------------- ciclo
def wait_candle(tf, deadline=90):
    """Espera a que BingX publique la vela cerrada de `tf`. Si no, las señales de esa vela se pierden en silencio:
    el ciclo mira la vela anterior y la nueva nunca se evalúa."""
    try:
        syms = universe()
    except Exception:  # noqa
        return False
    if not syms:
        return False
    ms = tf_ms(tf)
    expected = (int(time.time() * 1000) // ms - 1) * ms
    t_end = time.time() + deadline
    while True:
        try:
            df = to_df(bx.klines(syms[0], tf, 3), ms)
            if len(df) and int(df["time"].iloc[-1]) >= expected:
                return True
        except Exception:  # noqa
            pass
        if time.time() >= t_end:
            return False
        time.sleep(5)


def scan_cycle(tf):
    t0 = time.time()
    if not wait_candle(tf):
        log.warning("[%s] BingX aún no publica la vela cerrada", tf)
        tg.send(f"⚠️ <b>{tf}</b>: BingX aún no publica la vela cerrada tras esperar. Si se repite, revisa la API: "
                "las señales de esa vela no se evaluarán.")
    # 1) primero el trailing de lo que ya esta abierto (con la vela que acaba de cerrar)
    trader.manage(tf)

    # 2) señales nuevas
    syms = universe()
    log.info("[%s] Escaneando %d símbolos", tf, len(syms))
    with ThreadPoolExecutor(max_workers=config.WORKERS) as ex:
        raw = list(ex.map(lambda s: analyze(s, tf), syms))
    errs = [r["error"] for r in raw if r and "error" in r]
    results = [r for r in raw if r and "error" not in r]
    if syms and len(errs) > 0.5 * len(syms) and time.time() - _last_warn.get(tf, 0) > 3600:
        _last_warn[tf] = time.time()
        tg.send(f"⚠️ <b>{tf}</b>: falló el análisis de {len(errs)}/{len(syms)} monedas. Ejemplo: {errs[0][:200]}\n"
                f"Revisa BINGX_BASE_URL / región de Railway / límites de la API.")
    if errs:
        log.warning("[%s] %d errores de análisis, ej: %s", tf, len(errs), errs[0])

    sigs, dropped = [], 0
    for r in results:
        for sg in r["signals"]:
            if sg["bar"] < r["n"] - config.SIGNAL_LOOKBACK:
                continue
            age = time.time() - (int(r["times"][sg["bar"]]) + tf_ms(tf)) / 1000.0
            if age > config.SIGNAL_MAX_AGE_SECS:
                continue                      # vela cerrada hace tiempo: el precio de entrada ya no es real
            if cost_r(sg["entry"], sg["sl"], config.FEE_PCT, config.SLIP_PCT) > config.MAX_COST_R:
                dropped += 1
                continue
            sigs.append((r["symbol"], dict(sg, bar_time=int(r["times"][sg["bar"]]))))
    sigs.sort(key=lambda x: x[1]["brk"], reverse=True)       # primero las rupturas mas fuertes
    sent = 0
    lim = sigs if config.DRY_RUN else sigs[:config.MAX_SIGNALS_PER_CYCLE]
    if len(lim) < len(sigs):
        log.warning("[%s] %d señales omitidas por MAX_SIGNALS_PER_CYCLE", tf, len(sigs) - len(lim))
        tg.send(f"⚠️ {tf}: {len(sigs) - len(lim)} señal(es) no operadas por el límite de "
                f"{config.MAX_SIGNALS_PER_CYCLE} por ciclo.")
    for sym, sg in lim:
        try:
            if process_signal(sym, tf, sg):
                sent += 1
        except Exception:  # noqa
            log.error("process_signal %s\n%s", sym, traceback.format_exc())
    log.info("[%s] Ciclo listo en %.0fs · analizados %d · errores %d · señales %d (procesadas %d, descartadas por coste %d) · abiertas %d",
             tf, time.time() - t0, len(results), len(errs), len(sigs), sent, dropped, trader.open_count())
    send_status(tf)


def monitor_loop():
    while True:
        try:
            trader.monitor()
        except Exception:  # noqa
            log.error("monitor\n%s", traceback.format_exc())
        time.sleep(config.MONITOR_SECS)


def tf_loop(tf, offset):
    tf_s = config.TF_SECONDS[tf]
    time.sleep(offset)
    first = config.SCAN_ON_START
    errors = 0
    while True:
        if first:
            first = False
        else:
            now = time.time()
            wake = (int(now // tf_s) + 1) * tf_s + config.CLOSE_DELAY_SECS
            time.sleep(max(1, wake - now))
        try:
            scan_cycle(tf)
            errors = 0
        except Exception as e:  # noqa
            errors += 1
            log.error("scan_cycle %s\n%s", tf, traceback.format_exc())
            if errors in (1, 5, 20):
                tg.send(f"⚠️ Error en el ciclo de escaneo {tf} ({errors}): {e}")


def main():
    mode = "📝 PAPEL (registra y sigue operaciones, no envía órdenes)" if config.DRY_RUN else "⚡ REAL"
    if not config.DRY_RUN:
        if not (config.BINGX_API_KEY and config.BINGX_API_SECRET):
            log.error("Faltan BINGX_API_KEY / BINGX_API_SECRET")
            sys.exit(1)
        bx.set_hedge()
        trader.reconcile()
    tg.send(f"🤖 <b>Bot de tendencia BingX iniciado</b>\nModo: {mode}\n"
            f"Estrategia: {strat_desc()} · TF: {', '.join(config.TIMEFRAMES)} · "
            f"stop {params.k_stop:g} ATR · trailing {params.k_trail:g} ATR\n"
            f"Riesgo {config.RISK_PCT}% por operación · x{config.LEVERAGE} · máx. {config.MAX_OPEN} posiciones · "
            f"coste máx. {config.MAX_COST_R}R\n\n{trader.stats_text()}")
    threading.Thread(target=monitor_loop, daemon=True).start()
    for k, tf in enumerate(config.TIMEFRAMES):
        threading.Thread(target=tf_loop, args=(tf, k * 15), daemon=True, name=f"scan-{tf}").start()
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
