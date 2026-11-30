"""
bot.py — momentum en PAPEL para BingX (futuros USDT). Solo datos publicos: sin claves, sin ordenes.

  python bot.py              # bucle: al cierre de cada vela 4h escanea y gestiona; entre cierres vigila precios
  python bot.py --once       # un ciclo y sale (cron / prueba)
  python bot.py --report     # estadisticas, salidas por tipo, errores operativos

Regla (la misma que strategy.py en papel; NO es una ventaja demostrada, ver README):
  ENTRADA  al cierre de una vela 4h: |cambio en 48 velas| > 3 ATR por primera vez. Subida -> LONG, bajada -> SHORT.
           Se registra al precio de cierre de esa vela (igual que backtest.py).
  STOP     3 ATR contra la entrada; trailing a 3 ATR del extremo, solo a favor. Sin objetivo fijo.
  TIEMPO   cierre al precio de cierre tras MAX_BARS velas (igual que backtest.py).
  COSTES   comision 0.05 % + deslizamiento 0.03 % por lado, en R.

Que cambia respecto a la version anterior:
  * Señales viejas: si el bot arranca tarde no abre operaciones con el precio de una vela cerrada hace horas.
  * Sin duplicados: cada operacion tiene trade_id; un reinicio en mitad de un cierre no repite la fila del CSV.
  * Avisos de salida: cada 60 s mira el precio y avisa si queda a menos de PROX_R del stop o si lo cruza.
    El registro sigue cerrando al cierre de vela, como el backtest, para que los datos sean comparables.
  * Entrada, movimientos de stop y cierre llegan a Telegram con el nivel exacto.
  * Los errores operativos se guardan en paper_errors.csv y se avisan (antes solo quedaban en la consola).
  * Espera a que BingX publique la vela recien cerrada (sin esto se pierden señales en silencio).
  * --report separa las salidas por tipo, mide cuanto se devuelve de lo ganado y cuenta los errores.
  * No ajusta parametros con sus resultados: "aprender de los errores" aqui significa diagnosticarlos.

Variables opcionales: DATA_DIR (CSV, estado y errores; en Railway, un Volume p. ej. /data), BINGX_BASE_URL,
TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID, PROX_R (0.5), MAX_BARS (600).
"""
import argparse
import csv
import json
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

# ---------------------------------------------------------------- parametros
TF = "4h"
TF_MS = 4 * 3600 * 1000
TF_S = TF_MS // 1000
LOOKBACK, THR, K, ATR_N = 48, 3.0, 3.0, 14
WARM = 250                                    # velas minimas para que ATR/ROC esten estables
FEE, SLIP = 0.05, 0.03                        # % por lado
MAX_COST_R = 0.25                             # no se abre si el coste ida y vuelta supera 0.25 R
MAX_BARS = int(os.getenv("MAX_BARS", 600))    # como backtest.py (--max-bars); 0 = sin limite
MAX_SIGNAL_AGE = 900                          # s: señales de velas cerradas hace mas de esto no se abren
PROX_R = float(os.getenv("PROX_R", 0.5))      # aviso cuando el precio queda a menos de esto (en R) del stop
WATCH_SECS = 60                               # vigilancia de precios entre cierres de vela
CANDLE_WAIT = 90                              # s maximos esperando la vela cerrada en BingX
VARIANT = "mom48x3|TR3"
RATE = 8                                      # peticiones por segundo a la API publica
CLOSE_DELAY = 6                               # s de margen tras el cierre de la vela
COLS = ["tf", "variant", "min_score", "symbol", "dir", "score", "bar", "bar_time", "entry", "sl",
        "R_bruto", "R_neto", "velas", "resultado", "split_ms",
        "trade_id", "exit_kind", "exit_px", "t_close", "mfe_R", "mae_R", "strength", "atr_pct"]
ERR_COLS = ["t", "kind", "symbol", "msg"]

BASE = os.getenv("BINGX_BASE_URL", "https://open-api.bingx.com").rstrip("/")
DATA_DIR = os.getenv("DATA_DIR", ".")
TG_TOKEN, TG_CHAT = os.getenv("TELEGRAM_BOT_TOKEN", ""), os.getenv("TELEGRAM_CHAT_ID", "")


# ---------------------------------------------------------------- utilidades y avisos
def now_s():
    return time.time()


def say(msg):
    print(f"{datetime.now(timezone.utc):%d/%m %H:%M:%S} {msg}", flush=True)


_last_notice = {}


def notify(msg, key=None, every=0):
    """Avisa por consola y Telegram (texto plano: no se rompe con & o <). Con key/every no repite el mismo aviso."""
    if key is not None:
        if now_s() - _last_notice.get(key, 0) < every:
            return
        _last_notice[key] = now_s()
    say(msg.replace("\n", " | "))
    if not (TG_TOKEN and TG_CHAT):
        return
    try:
        requests.post(f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage",
                      data={"chat_id": TG_CHAT, "text": msg[:3900]}, timeout=15)
    except Exception as e:  # noqa
        say(f"telegram: {e}")


def fmt(v):
    return f"{v:.8g}" if v < 1 else f"{v:,.4f}".rstrip("0").rstrip(".")


def arrow(d):
    return "▲ LONG" if d == 1 else "▼ SHORT"


# ---------------------------------------------------------------- API publica de BingX
_lock, _next, _sess = threading.Lock(), [0.0], requests.Session()


def api(path, params=None, tries=3):
    for k in range(tries):
        with _lock:                                   # limitador de ritmo compartido por todos los hilos
            time.sleep(max(0.0, _next[0] - time.time()))
            _next[0] = max(time.time(), _next[0]) + 1.0 / RATE
        try:
            j = _sess.get(BASE + path, params=params, timeout=15).json()
        except Exception:  # noqa
            time.sleep(1.5 * (k + 1))
            continue
        if j.get("code", 0) == 0:
            return j.get("data")
        if j.get("code") in (100410, 429):
            time.sleep(2 * (k + 1))
            continue
        raise RuntimeError(f"{path} code={j.get('code')} {j.get('msg')}")
    raise RuntimeError(f"{path}: reintentos agotados")


def universe(n, min_vol):
    tk = {}
    for t in api("/openApi/swap/v2/quote/ticker"):
        try:
            tk[t["symbol"]] = float(t.get("quoteVolume") or 0) or float(t.get("volume") or 0) * float(t.get("lastPrice") or 0)
        except Exception:  # noqa
            pass
    syms = [c["symbol"] for c in api("/openApi/swap/v2/quote/contracts")
            if c.get("symbol", "").endswith("-USDT") and int(c.get("status", 1)) == 1
            and not c["symbol"].upper().startswith(("NCCO", "NCSK", "NCFX", "NCSI"))]
    syms = sorted((s for s in syms if tk.get(s, 0) >= min_vol), key=lambda s: -tk[s])
    return syms[:n]


def last_prices():
    out = {}
    for t in api("/openApi/swap/v2/quote/ticker"):
        try:
            out[t["symbol"]] = float(t["lastPrice"])
        except Exception:  # noqa
            pass
    return out


def klines(sym, limit=300):
    """Velas CERRADAS de 4h (la que se esta formando se descarta)."""
    p = {"symbol": sym, "interval": TF, "limit": limit}
    try:
        d = api("/openApi/swap/v3/quote/klines", p)
    except RuntimeError:
        d = api("/openApi/swap/v2/quote/klines", p)
    df = pd.DataFrame(d)
    for c in ("open", "high", "low", "close", "volume", "time"):
        df[c] = pd.to_numeric(df[c])
    df = df.drop_duplicates("time").sort_values("time").reset_index(drop=True)
    return df[df["time"] + TF_MS <= now_s() * 1000].reset_index(drop=True)


# ---------------------------------------------------------------- regla (la misma que strategy.advance)
def atr(h, l, c, n=ATR_N):
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def signal(df):
    """Señal en la ULTIMA vela cerrada: primer cierre que cumple |cambio en 48 velas| > 3 ATR. -> dict o None."""
    if len(df) < WARM + 1:
        return None
    c = df["close"]
    a = atr(df["high"], df["low"], c)
    ret = (c - c.shift(LOOKBACK)) / a
    r1, r0, a1 = ret.iloc[-1], ret.iloc[-2], a.iloc[-1]
    if not (a1 > 0) or np.isnan(r1):
        return None
    d = 1 if (r1 > THR and not r0 > THR) else -1 if (r1 < -THR and not r0 < -THR) else 0
    if d == 0:
        return None
    return dict(dir=d, strength=abs(float(r1)), entry=float(c.iloc[-1]), atr=float(a1),
                bar_time=int(df["time"].iloc[-1]))


def new_trade(sg):
    entry, risk = sg["entry"], K * sg["atr"]
    sl = entry - sg["dir"] * risk
    return dict(dir=sg["dir"], entry=entry, risk=risk, stop=sl, stop0=sl, ext=entry, bars=0,
                last_bar=sg["bar_time"], t_sig=sg["bar_time"], strength=sg["strength"],
                atr_pct=100.0 * sg["atr"] / entry, mfe=0.0, mae=0.0)


def cost_r(entry, risk):
    return 2.0 * (FEE + SLIP) / 100.0 * entry / risk if risk > 0 else float("inf")


def result_r(t, px):
    return t["dir"] * (px - t["entry"]) / t["risk"]


def step(t, o, h, l, a):
    """UNA vela cerrada posterior a la entrada -> (precio_salida, 'stop' | 'hueco') o (None, None).
    El stop vigente es el fijado al cierre de la vela anterior. Con hueco se sale a la apertura.
    La vela de salida no suma a MFE/MAE: dentro de una vela no se sabe en que orden ocurrieron los precios."""
    d, e, risk = t["dir"], t["entry"], t["risk"]
    t["bars"] += 1
    if (d == 1 and l <= t["stop"]) or (d == -1 and h >= t["stop"]):
        px = min(t["stop"], o) if d == 1 else max(t["stop"], o)
        gap = (d == 1 and o < t["stop"]) or (d == -1 and o > t["stop"])
        return px, ("hueco" if gap else "stop")
    t["mfe"] = max(t["mfe"], (h - e) / risk if d == 1 else (e - l) / risk)
    t["mae"] = min(t["mae"], (l - e) / risk if d == 1 else (e - h) / risk)
    if a == a and a > 0:                              # trailing: solo a favor
        if d == 1:
            t["ext"] = max(t["ext"], h)
            t["stop"] = max(t["stop"], t["ext"] - K * a)
        else:
            t["ext"] = min(t["ext"], l)
            t["stop"] = min(t["stop"], t["ext"] + K * a)
    return None, None


# ---------------------------------------------------------------- registro (CSV idempotente, estado, errores)
def migrate_csv(path):
    """Un CSV de una version anterior se reescribe con las columnas nuevas, sin perder filas."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return
    with open(path, newline="", encoding="utf-8") as f:
        header = next(csv.reader(f), [])
    if header == COLS:
        return
    df = pd.read_csv(path)
    if "trade_id" not in df.columns:
        df["trade_id"] = df["symbol"].astype(str) + "|" + df["bar_time"].astype("int64").astype(str)
    df.reindex(columns=COLS).to_csv(path, index=False)
    say(f"CSV migrado a las columnas nuevas: {len(df)} operaciones previas conservadas")


def load_known(path):
    """trade_id ya registrados: evita repetir una operacion tras un reinicio."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return set()
    try:
        return set(pd.read_csv(path, usecols=["trade_id"])["trade_id"].dropna().astype(str))
    except Exception:  # noqa
        return set()


def append_row(path, row):
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def log_error(path, kind, symbol, msg):
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(ERR_COLS)
        w.writerow([int(now_s()), kind, symbol, str(msg)[:300]])


def close_trade(sym, t, px, kind, t_close, csv_path, known):
    """Registra una operacion cerrada. Idempotente: si su trade_id ya existe, no escribe otra vez."""
    gross = result_r(t, px)
    net = gross - cost_r(t["entry"], t["risk"])
    if kind == "stop":
        kind = "stop_inicial" if t["stop"] == t["stop0"] else "trailing"
    if kind == "tiempo":
        res = "timeout"
    else:
        res = "SL" if t["stop"] == t["stop0"] else ("TRAIL+" if gross > 0 else "TRAIL-")
    tid = f"{sym}|{t['t_sig']}"
    if tid not in known:
        append_row(csv_path, dict(tf=TF, variant=VARIANT, min_score=0, symbol=sym, dir=t["dir"], score=0, bar=0,
                                  bar_time=t["t_sig"], entry=round(t["entry"], 8), sl=round(t["stop0"], 8),
                                  R_bruto=round(gross, 3), R_neto=round(net, 3), velas=t["bars"], resultado=res,
                                  split_ms=0, trade_id=tid, exit_kind=kind, exit_px=round(px, 8), t_close=t_close,
                                  mfe_R=round(t["mfe"], 3), mae_R=round(t["mae"], 3),
                                  strength=round(t["strength"], 3), atr_pct=round(t["atr_pct"], 4)))
        known.add(tid)
    return gross, net, res, kind


def load(path):
    if not os.path.exists(path):
        return {"open": {}, "done": []}
    try:
        with open(path, encoding="utf-8") as f:
            st = json.load(f)
        st.setdefault("open", {})
        st.setdefault("done", [])
        return st
    except Exception as e:  # noqa
        bad = path + ".corrupto"
        os.replace(path, bad)
        notify(f"⚠️ El estado {path} no se puede leer ({e}). Lo guardo en {bad} y empiezo vacío: "
               "si había operaciones abiertas, revísalas en el registro.")
        return {"open": {}, "done": []}


def save(path, st):
    st["done"] = st["done"][-5000:]
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(st, f)
    os.replace(tmp, path)


def entry_msg(sym, t):
    when = datetime.fromtimestamp((t["t_sig"] + TF_MS) / 1000, tz=timezone.utc)
    return (f"{'🟢' if t['dir'] == 1 else '🔴'} ENTRADA {arrow(t['dir'])} {sym} · {TF} · precio {fmt(t['entry'])} "
            f"(cierre {when:%d/%m %H:%M} UTC)\n"
            f"🛑 Stop inicial {fmt(t['stop0'])} ({K:g} ATR · riesgo {100 * t['risk'] / t['entry']:.2f}%)\n"
            f"🔁 Trailing {K:g} ATR desde el {'máximo' if t['dir'] == 1 else 'mínimo'}, sin objetivo fijo\n"
            f"Fuerza {t['strength']:.1f} ATR · coste ≈ {cost_r(t['entry'], t['risk']):.2f}R · PAPEL, sin órdenes")


# ---------------------------------------------------------------- un ciclo (tras cada cierre de vela)
def cycle(st, syms, fetch, csv_path, err_path, known, state_path):
    """Gestiona lo abierto con las velas nuevas y luego busca señales. Devuelve la lista de avisos."""
    t0 = now_s()
    need = sorted(set(syms) | set(st["open"]))
    errs = []

    def safe(s):
        try:
            return fetch(s)
        except Exception as e:  # noqa
            errs.append((s, f"{type(e).__name__}: {e}"))
            return None

    with ThreadPoolExecutor(max_workers=8) as ex:
        dfs = dict(zip(need, ex.map(safe, need)))
    msgs, closed_now, skipped = [], set(), 0

    # 1) lo abierto: velas nuevas desde la ultima vez (stop, trailing, tiempo)
    for sym, t in list(st["open"].items()):
        df = dfs.get(sym)
        if df is None or len(df) < ATR_N * 3:
            continue
        a = atr(df["high"], df["low"], df["close"]).values
        tm, o, h, l, c = (df[k].values for k in ("time", "open", "high", "low", "close"))
        stop_start = t["stop"]
        for i in range(len(df)):
            if tm[i] <= t["last_bar"]:
                continue
            t["last_bar"] = int(tm[i])
            px, kind = step(t, o[i], h[i], l[i], a[i])
            if px is None and MAX_BARS and t["bars"] >= MAX_BARS:
                px, kind = float(c[i]), "tiempo"
            if px is not None:
                _, net, _, fk = close_trade(sym, t, px, kind, int(tm[i]) + TF_MS, csv_path, known)
                del st["open"][sym]
                closed_now.add(sym)
                msgs.append(f"🛑 CERRADA {arrow(t['dir'])} {sym} · salida {fmt(px)} ({fk}) · "
                            f"{net:+.2f}R neto · {t['bars']} velas")
                break
        if sym not in closed_now and t["stop"] != stop_start:
            msgs.append(f"🔁 {arrow(t['dir'])} {sym}: stop movido a {fmt(t['stop'])} "
                        f"({result_r(t, t['stop']):+.2f}R asegurados)")

    # 2) señales nuevas (las mas fuertes primero)
    cands = []
    for s in syms:
        df = dfs.get(s)
        if df is None or s in st["open"] or s in closed_now:
            continue
        sg = signal(df)
        if sg:
            cands.append((s, sg))
    for s, sg in sorted(cands, key=lambda x: -x[1]["strength"]):
        key = f"{s}|{sg['bar_time']}"
        if key in st["done"]:
            continue
        st["done"].append(key)
        age = now_s() - (sg["bar_time"] + TF_MS) / 1000.0
        if age > MAX_SIGNAL_AGE:
            skipped += 1
            log_error(err_path, "omitida", s, f"vela de señal cerrada hace {age / 60:.0f} min: no se abre con precio viejo")
            continue
        t = new_trade(sg)
        if cost_r(t["entry"], t["risk"]) > MAX_COST_R:
            skipped += 1
            log_error(err_path, "omitida", s, "coste ida y vuelta por encima de MAX_COST_R")
            continue
        st["open"][s] = t
        save(state_path, st)                          # se guarda al abrir, antes de seguir
        msgs.append(entry_msg(s, t))

    for s, msg in errs:
        log_error(err_path, "api", s, msg)
    if errs and len(errs) > 0.5 * max(1, len(need)):
        notify(f"⚠️ Fallo al descargar {len(errs)}/{len(need)} monedas. Ejemplo: {errs[0][1][:160]}",
               key="api", every=3600)
    say(f"ciclo {now_s() - t0:.0f}s · descargadas {len(need) - len(errs)}/{len(need)} · abiertas {len(st['open'])} · "
        f"omitidas {skipped} · errores {len(errs)}")
    return msgs


def watch(st):
    """Entre cierres: mira el precio de cada operacion abierta y avisa si queda cerca del stop o lo ha cruzado."""
    if not st["open"]:
        return
    prices = last_prices()
    for sym, t in list(st["open"].items()):
        px = prices.get(sym)
        if px is None:
            continue
        dist = t["dir"] * (px - t["stop"]) / t["risk"]           # R que faltan hasta el stop (<= 0: cruzado)
        if dist <= 0:
            notify(f"🚨 {arrow(t['dir'])} {sym}: el precio ({fmt(px)}) ha cruzado el stop ({fmt(t['stop'])}). "
                   "En papel la salida se registra al cierre de la vela, con precio = stop.",
                   key=f"hit|{sym}|{t['stop']}", every=3600)
        elif dist <= PROX_R:
            notify(f"⚠️ {arrow(t['dir'])} {sym}: a {dist:.2f}R del stop ({fmt(t['stop'])}) · precio {fmt(px)}",
                   key=f"near|{sym}|{t['stop']}", every=3600)


def wait_candle(sym):
    """Espera hasta CANDLE_WAIT s a que BingX publique la ultima vela cerrada. -> True si ya esta."""
    if not sym:
        return False
    expected = (int(now_s() * 1000) // TF_MS - 1) * TF_MS
    t_end = now_s() + CANDLE_WAIT
    while True:
        try:
            df = klines(sym, limit=3)
            if len(df) and int(df["time"].iloc[-1]) >= expected:
                return True
        except Exception:  # noqa
            pass
        if now_s() >= t_end:
            return False
        time.sleep(5)


# ---------------------------------------------------------------- informe
def report(csv_path, err_path):
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        print("Todavía no hay operaciones cerradas.")
        return
    df = pd.read_csv(csv_path)
    r, bt = df["R_neto"].to_numpy(float), df["bar_time"].to_numpy(float)
    n, m = len(r), r.mean()
    s = pd.Series(r - m).groupby((bt // (7 * 86_400_000)).astype("int64")).sum()
    se = math.sqrt(float((s ** 2).sum())) / n if n > 1 else float("nan")
    t = m / se if se and se > 0 else float("nan")
    gp, gl = r[r > 0].sum(), -r[r < 0].sum()
    days = max(1.0, (bt.max() - bt.min()) / 86_400_000 + 1)
    print(f"{n} operaciones en ~{days:.0f} días ({n / days:.1f}/día) · acierto {100 * (r > 0).mean():.0f}% · "
          f"R neto medio {m:+.3f} · total {r.sum():+.1f} R · PF {gp / gl if gl > 0 else float('inf'):.2f}")
    if n > 1:
        print(f"t con error agrupado por semana: {t:.2f} · SE {se:.3f} → con este tamaño solo se distingue "
              f"una ventaja >= {2 * se:.2f} R")
    else:
        print("Con una sola operación no hay error estándar que calcular.")
    kind = df["exit_kind"].fillna("antigua") if "exit_kind" in df else pd.Series("antigua", index=df.index)
    print("\nPor tipo de salida:")
    for k, g in df.assign(kind=kind).groupby("kind"):
        x = g["R_neto"].to_numpy(float)
        print(f"  {k:<14}{len(x):>6} ops · acierto {100 * (x > 0).mean():>3.0f}% · "
              f"R neto medio {x.mean():+.3f} · total {x.sum():+.1f}")
    print("\nPor dirección:")
    for nm, d in (("LONG", 1), ("SHORT", -1)):
        x = df.loc[df["dir"] == d, "R_neto"].to_numpy(float)
        if len(x):
            print(f"  {nm:<14}{len(x):>6} ops · R neto medio {x.mean():+.3f}")
    if "mfe_R" in df:
        big = df[df["mfe_R"].fillna(0) >= 1.0]
        if len(big):
            print(f"\nLlegaron a +1R en algún momento: {len(big)} ops · acabaron en ≤0 neto el "
                  f"{100 * (big['R_neto'] <= 0).mean():.0f}% · devolvieron "
                  f"{(big['mfe_R'] - big['R_bruto']).mean():.2f}R de media desde su máximo")
    if os.path.exists(err_path):
        e = pd.read_csv(err_path)
        e = e[e["t"] >= now_s() - 7 * 86400]
        if len(e):
            print("\nErrores y omisiones últimos 7 días: "
                  + " · ".join(f"{k} {v}" for k, v in e["kind"].value_counts().items()))
    if n < 300:
        print(f"\nFaltan {300 - n} operaciones (~{(300 - n) / max(n / days, 0.01):.0f} días) para juzgar (n ≥ 300).")
    elif m > 0 and t >= 2:
        print("\nSupera t ≥ 2. Siguiente paso: python analiza_csv.py --file paper_trades.csv "
              "(costes x2, sin mejores monedas, LONG/SHORT, cuenta con MAX_OPEN).")
    else:
        print("\nSin evidencia de ventaja con datos nuevos. No pases a real.")


# ---------------------------------------------------------------- bucle
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="un solo ciclo y salir")
    ap.add_argument("--report", action="store_true", help="estadisticas, salidas por tipo y errores")
    ap.add_argument("--symbols", type=int, default=60, help="monedas con mas volumen a vigilar")
    ap.add_argument("--min-vol", type=float, default=float(os.getenv("MIN_QUOTE_VOLUME", 5_000_000)))
    a = ap.parse_args(argv)
    os.makedirs(DATA_DIR, exist_ok=True)
    csv_path = os.path.join(DATA_DIR, "paper_trades.csv")
    err_path = os.path.join(DATA_DIR, "paper_errors.csv")
    st_path = os.path.join(DATA_DIR, "paper_state.json")
    if a.report:
        return report(csv_path, err_path)
    migrate_csv(csv_path)
    known = load_known(csv_path)
    st = load(st_path)
    say(f"Bot momentum {TF} (PAPEL) · cambio de {LOOKBACK} velas > {THR:g} ATR · stop y trailing {K:g} ATR · "
        f"{a.symbols} monedas · abiertas {len(st['open'])}")
    notify(f"🤖 Bot momentum {TF} (PAPEL) iniciado · abiertas: {len(st['open'])} · "
           f"aviso de salida a {PROX_R:g}R del stop · registro: {csv_path}")
    next_cycle = 0.0
    while True:
        now = now_s()
        if now >= next_cycle:
            try:
                syms = universe(a.symbols, a.min_vol)
                if not wait_candle(syms[0] if syms else None):
                    log_error(err_path, "vela", "", "la vela cerrada no estaba publicada a tiempo")
                    notify("⚠️ BingX aún no ha publicado la vela cerrada: se evalúa con la anterior "
                           "(las señales viejas no se abren).", key="vela", every=3600)
                msgs = cycle(st, syms, klines, csv_path, err_path, known, st_path)
                if msgs:
                    notify("\n".join(msgs))
                save(st_path, st)
            except Exception as e:  # noqa
                log_error(err_path, "ciclo", "", f"{type(e).__name__}: {e}")
                notify(f"⚠️ Fallo en el ciclo: {type(e).__name__}: {e}", key="ciclo", every=3600)
            next_cycle = (int(now_s() // TF_S) + 1) * TF_S + CLOSE_DELAY
            if a.once:
                return
        else:
            try:
                watch(st)
            except Exception as e:  # noqa
                say(f"vigilancia: {type(e).__name__}: {e}")
        time.sleep(min(WATCH_SECS, max(1.0, next_cycle - now_s())))


if __name__ == "__main__":
    sys.exit(main())
