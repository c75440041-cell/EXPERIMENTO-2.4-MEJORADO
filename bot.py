"""
bot.py — bot SIMPLE y rapido de momentum en PAPEL para BingX (futuros USDT). Un solo archivo, solo datos publicos, sin claves.

  python bot.py              # bucle: despierta en cada cierre de vela 4h, gestiona y abre operaciones en papel
  python bot.py --once       # un solo ciclo y sale (cron / prueba)
  python bot.py --report     # estadisticas de lo acumulado (n, R neto, t agrupado por semana, cuanto falta para poder juzgar)

Regla (la unica; la menos mala del screener, NO una ventaja demostrada: en test dio R +0.02, t 0.4, y ~0 con costes x2):
  ENTRADA : al cierre de una vela 4h, el precio se ha movido mas de 3 ATR respecto a hace 48 velas (primer cierre que lo cumple).
            Subida -> LONG, bajada -> SHORT (momentum). Una operacion por moneda.
  STOP    : 3 ATR contra la entrada; despues trailing a 3 ATR del extremo, solo a favor. Sin objetivo fijo.
  COSTES  : comision 0.05 % + deslizamiento 0.03 % por lado, en R, igual que backtest.py / screener.py.

Por defecto registra TODAS las señales (sin tope de posiciones) para juntar datos fuera de muestra lo antes posible: las
restricciones de cuenta (MAX_OPEN, riesgo) se simulan despues con analiza_csv.py. Cada cierre se añade a paper_trades.csv, que
analiza_csv.py lee directamente:   python analiza_csv.py --file paper_trades.csv

Variables opcionales: DATA_DIR (carpeta del estado y del CSV; en Railway usa un Volume, p. ej. /data), BINGX_BASE_URL,
TELEGRAM_BOT_TOKEN y TELEGRAM_CHAT_ID (avisos por ciclo).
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

# ---------------------------------------------------------------- parametros (pocos a proposito)
TF = "4h"
TF_MS = 4 * 3600 * 1000
LOOKBACK, THR, K, ATR_N = 48, 3.0, 3.0, 14
WARM = 250                       # velas minimas para que ATR/ROC esten estables
FEE, SLIP = 0.05, 0.03           # % por lado
MAX_COST_R = 0.25                # no se opera si los costes ida y vuelta superan 0.25 R
VARIANT = "mom48x3|TR3"
RATE = 8                         # peticiones por segundo a la API publica
CLOSE_DELAY = 6                  # segundos de margen tras el cierre de vela
CSV_COLS = ["tf", "variant", "min_score", "symbol", "dir", "score", "bar", "bar_time", "entry", "sl",
            "R_bruto", "R_neto", "velas", "resultado", "split_ms"]

BASE = os.getenv("BINGX_BASE_URL", "https://open-api.bingx.com").rstrip("/")
DATA_DIR = os.getenv("DATA_DIR", ".")
TG_TOKEN, TG_CHAT = os.getenv("TELEGRAM_BOT_TOKEN", ""), os.getenv("TELEGRAM_CHAT_ID", "")


def say(msg):
    print(f"{datetime.now(timezone.utc):%d/%m %H:%M:%S} {msg}", flush=True)


def notify(msg):
    if not (TG_TOKEN and TG_CHAT):
        return
    try:
        requests.post(f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage",
                      data={"chat_id": TG_CHAT, "text": msg[:3900]}, timeout=15)
    except Exception as e:  # noqa
        say(f"telegram: {e}")


# ---------------------------------------------------------------- API publica de BingX
_lock, _next, _sess = threading.Lock(), [0.0], requests.Session()


def api(path, params=None, tries=3):
    for k in range(tries):
        with _lock:                                    # limitador de ritmo compartido por todos los hilos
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


def klines(sym, limit=300):
    """Velas CERRADAS de 4h (la que esta formandose se descarta)."""
    p = {"symbol": sym, "interval": TF, "limit": limit}
    try:
        d = api("/openApi/swap/v3/quote/klines", p)
    except RuntimeError:
        d = api("/openApi/swap/v2/quote/klines", p)
    df = pd.DataFrame(d)
    for c in ("open", "high", "low", "close", "volume", "time"):
        df[c] = pd.to_numeric(df[c])
    df = df.drop_duplicates("time").sort_values("time").reset_index(drop=True)
    return df[df["time"] + TF_MS <= time.time() * 1000].reset_index(drop=True)


# ---------------------------------------------------------------- regla (misma que strategy.advance / screener.sim_trail)
def atr(h, l, c, n=ATR_N):
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def signal(df):
    """Señal en la ULTIMA vela cerrada: primer cierre con |cambio en 48 velas| > 3 ATR. -> dict o None."""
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
    return dict(dir=d, strength=abs(float(r1)), entry=float(c.iloc[-1]), atr=float(a1), bar_time=int(df["time"].iloc[-1]))


def new_trade(sg):
    entry, risk = sg["entry"], K * sg["atr"]
    sl = entry - sg["dir"] * risk
    return dict(dir=sg["dir"], entry=entry, risk=risk, stop=sl, stop0=sl, ext=entry, bars=0,
                last_bar=sg["bar_time"], t_sig=sg["bar_time"])


def step(t, o, h, l, a):
    """UNA vela cerrada posterior a la entrada. Stop vigente = el fijado al cierre anterior; con hueco se sale a la apertura.
    Si no toca, el stop avanza hasta extremo -/+ K ATR (solo a favor). -> precio de salida o None."""
    px = None
    if t["dir"] == 1 and l <= t["stop"]:
        px = min(t["stop"], o)
    elif t["dir"] == -1 and h >= t["stop"]:
        px = max(t["stop"], o)
    t["bars"] += 1
    if px is None and a == a and a > 0:
        if t["dir"] == 1:
            t["ext"] = max(t["ext"], h)
            t["stop"] = max(t["stop"], t["ext"] - K * a)
        else:
            t["ext"] = min(t["ext"], l)
            t["stop"] = min(t["stop"], t["ext"] + K * a)
    return px


def cost_r(entry, risk):
    return 2.0 * (FEE + SLIP) / 100.0 * entry / risk if risk > 0 else float("inf")


# ---------------------------------------------------------------- estado y registro
def load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa
        return {"open": {}, "done": []}


def save(path, st):
    st["done"] = st["done"][-5000:]
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(st, f)
    os.replace(path + ".tmp", path)


def log_trade(csv_path, sym, t, px):
    gross = t["dir"] * (px - t["entry"]) / t["risk"]
    net = gross - cost_r(t["entry"], t["risk"])
    new = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(CSV_COLS)
        w.writerow([TF, VARIANT, 0, sym, t["dir"], 0, 0, t["t_sig"], round(t["entry"], 8), round(t["stop0"], 8),
                    round(gross, 3), round(net, 3), t["bars"], "TRAIL", 0])       # split_ms=0: todo es fuera de muestra
    return net


# ---------------------------------------------------------------- un ciclo (tras cada cierre de vela)
def cycle(st, syms, fetch, csv_path, max_open=0):
    t0 = time.time()
    need = sorted(set(syms) | set(st["open"]))
    errs = []

    def safe(s):
        try:
            return fetch(s)
        except Exception as e:  # noqa
            errs.append(f"{s}: {e}")
            return None
    with ThreadPoolExecutor(max_workers=8) as ex:
        dfs = dict(zip(need, ex.map(safe, need)))

    opened, closed, just_closed = [], [], set()
    # 1) gestionar lo abierto con las velas cerradas desde la ultima vez
    for sym, t in list(st["open"].items()):
        df = dfs.get(sym)
        if df is None or len(df) < ATR_N * 3:
            continue
        a = atr(df["high"], df["low"], df["close"]).values
        tm, o, h, l = (df[k].values for k in ("time", "open", "high", "low"))
        for i in range(len(df)):
            if tm[i] <= t["last_bar"]:
                continue
            t["last_bar"] = int(tm[i])
            px = step(t, o[i], h[i], l[i], a[i])
            if px is not None:
                net = log_trade(csv_path, sym, t, px)
                del st["open"][sym]
                just_closed.add(sym)
                closed.append(f"{'▲' if t['dir'] == 1 else '▼'} {sym} {net:+.2f}R ({t['bars']} velas)")
                break
    # 2) señales nuevas (las mas fuertes primero)
    cands = []
    for s in syms:
        df = dfs.get(s)
        if df is None or s in st["open"] or s in just_closed:
            continue
        sg = signal(df)
        if sg:
            cands.append((s, sg))
    for s, sg in sorted(cands, key=lambda x: -x[1]["strength"]):
        key = f"{s}|{sg['bar_time']}"
        if key in st["done"]:
            continue
        st["done"].append(key)
        if max_open and len(st["open"]) >= max_open:
            continue
        t = new_trade(sg)
        if cost_r(t["entry"], t["risk"]) > MAX_COST_R:
            continue
        st["open"][s] = t
        opened.append(f"{'▲' if sg['dir'] == 1 else '▼'} {s} {sg['strength']:.1f} ATR")
    say(f"ciclo {time.time() - t0:.0f}s · {len(dfs) - len(errs)}/{len(dfs)} monedas · abiertas {len(opened)} · cerradas {len(closed)} · "
        f"en curso {len(st['open'])}" + (f" · errores {len(errs)} (ej. {errs[0][:80]})" if errs else ""))
    if opened or closed or len(errs) > 0.5 * max(1, len(dfs)):
        notify(f"Bot momentum 4h (papel)\nAbiertas: {', '.join(opened) or '—'}\nCerradas: {', '.join(closed) or '—'}"
               + (f"\n⚠️ fallo en {len(errs)}/{len(dfs)} monedas: {errs[0][:120]}" if len(errs) > 0.5 * len(dfs) else ""))
    return opened, closed


# ---------------------------------------------------------------- informe
def report(csv_path):
    if not os.path.exists(csv_path):
        print("Todavia no hay operaciones cerradas.")
        return
    df = pd.read_csv(csv_path)
    r, bt = df["R_neto"].to_numpy(float), df["bar_time"].to_numpy()
    n, m = len(r), r.mean()
    s = pd.Series(r - m).groupby(bt // (7 * 86_400_000)).sum()
    se = math.sqrt(float((s ** 2).sum())) / n if n > 1 else float("nan")
    t = m / se if se and se > 0 else float("nan")
    gp, gl = r[r > 0].sum(), -r[r < 0].sum()
    days = max(1.0, (bt.max() - bt.min()) / 86_400_000 + 1)
    print(f"{n} operaciones cerradas en ~{days:.0f} dias ({n / days:.1f}/dia) · win {100 * (r > 0).mean():.0f}% · "
          f"R neto medio {m:+.3f} · total {r.sum():+.1f} R · PF {gp / gl if gl > 0 else float('inf'):.2f}")
    print(f"t con error agrupado por semana: {t:.2f}   (SE {se:.3f}: solo se distingue de 0 una ventaja >= {2 * se:.2f} R)")
    for nm, d in (("LONG", 1), ("SHORT", -1)):
        x = r[df["dir"].to_numpy() == d]
        print(f"  {nm:<6}{len(x):>5} · R neto {x.mean() if len(x) else float('nan'):+.3f}")
    if n < 300:
        print(f"\nFaltan {300 - n} operaciones (~{(300 - n) / max(n / days, 0.01):.0f} dias) para poder juzgar (n >= 300).")
    elif m > 0 and t >= 2:
        print("\nSupera t >= 2. Ahora: python analiza_csv.py --file paper_trades.csv  (costes x2, sin mejores monedas, LONG/SHORT, cuenta con MAX_OPEN).")
    else:
        print("\nSIN evidencia de ventaja con datos nuevos. No pases a real.")


# ---------------------------------------------------------------- bucle
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="un solo ciclo y salir")
    ap.add_argument("--report", action="store_true", help="estadisticas de lo acumulado")
    ap.add_argument("--symbols", type=int, default=60, help="monedas con mas volumen a vigilar")
    ap.add_argument("--min-vol", type=float, default=float(os.getenv("MIN_QUOTE_VOLUME", 5_000_000)))
    ap.add_argument("--max-open", type=int, default=0, help="tope de operaciones abiertas (0 = sin tope: registra todas las señales)")
    a = ap.parse_args(argv)
    os.makedirs(DATA_DIR, exist_ok=True)
    csv_path, st_path = os.path.join(DATA_DIR, "paper_trades.csv"), os.path.join(DATA_DIR, "paper_state.json")
    if a.report:
        return report(csv_path)

    st = load(st_path)
    say(f"Bot momentum {TF} (PAPEL) · cambio de {LOOKBACK} velas > {THR:g} ATR · stop y trailing {K:g} ATR · {a.symbols} monedas")
    first = True
    while True:
        if not first:
            now = time.time()
            time.sleep(max(1, (int(now // (TF_MS / 1000)) + 1) * (TF_MS / 1000) + CLOSE_DELAY - now))
        first = False
        try:
            cycle(st, universe(a.symbols, a.min_vol), klines, csv_path, a.max_open)
            save(st_path, st)
        except Exception as e:  # noqa
            say(f"error en el ciclo: {type(e).__name__}: {e}")
        if a.once:
            return


if __name__ == "__main__":
    sys.exit(main())
