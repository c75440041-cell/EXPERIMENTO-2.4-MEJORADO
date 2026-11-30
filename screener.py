"""
Buscador masivo de estrategias/indicadores con validacion honesta (train / test + correccion por pruebas multiples).

  python screener.py                                  # 1h,4h · 60 monedas · 730 dias
  python screener.py --tfs 15m,1h,4h --symbols 80 --days 730

Prueba ~40 señales (Donchian, cruces de EMA, RSI, Bollinger, MACD, Supertrend, momentum/ROC, volumen, estocastico, desviacion
de EMA, velas, rachas...) x 3 formas de salir x cada temporalidad, TODAS con las mismas reglas: entrada al cierre,
una operacion por moneda, comisiones y slippage. Cada configuracion se mide en dos tramos de fechas:
  TRAIN = primer 60 % del periodo (aqui se elige)   ·   TEST = ultimo 40 % (aqui se confirma, nunca se usa para elegir)

Por que asi: si pruebas 300 combinaciones sobre datos con ruido puro, unas cuantas saldran "rentables" por azar, y como las
configuraciones se parecen mucho entre si, ese azar viene en bloques (no se puede calcular con una formula). Por eso el informe
calibra el azar de forma EMPIRICA: repite TODO el proceso sobre --null series sustitutas (cada barra reflejada al azar:
misma volatilidad, volumen, mechas y costes, pero SIN ninguna direccion predecible) y compara:
  - cuantas supervivientes (R>0 y t>2 en train Y en test) salen con datos reales frente a con datos sin ventaja
  - la mejor t de train real frente a la mejor t de train de las series sustitutas
Solo si los datos reales superan con claridad a las sustitutas hay indicio de ventaja; aun asi, hace falta papel con datos nuevos.

v2: (1) error estandar agrupado por SEMANA (las operaciones con trailing duran dias y se solapan); (2) purga: una operacion de train que
termina despues del corte se descarta; (3) la prueba decisiva es el pipeline completo: "elijo la mejor por train -> cuanto da en test" y se
compara con lo que da ese mismo proceso sobre series sin ventaja (p-valor empirico); (4) las series sustitutas se calculan en paralelo (--jobs).
"""
import argparse
import csv
import math
import multiprocessing as mp
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import pandas as pd

import config
import indicators as ind
from bingx import BingX, to_df
from strategy import advance, cost_r, new_trade, result_r

WARM = 250          # velas de calentamiento (EMA200 estable)
MS_DAY = 86_400_000


# ------------------------------------------------------------------ biblioteca de señales
def ev(x):
    """Primer cierre en que se cumple la condicion (evento, no estado)."""
    x = np.asarray(x, dtype=bool)
    return x & ~np.r_[False, x[:-1]]


def build_signals(df):
    """[(nombre, long_bool, short_bool)] para una serie. Todo usa solo datos hasta la vela i (sin mirar al futuro)."""
    o, h, l, c, v = (df[k].values for k in ("open", "high", "low", "close", "volume"))
    sc, sh, sl, sv = pd.Series(c), pd.Series(h), pd.Series(l), pd.Series(v)
    atr = ind.atr(sh, sl, sc, 14).values
    ema = lambda n: sc.ewm(span=n, adjust=False).mean().values  # noqa
    e20, e100 = ema(20), ema(100)
    out = []
    with np.errstate(invalid="ignore", divide="ignore"):
        # --- tendencia
        for n in (10, 20, 55):
            hh, ll = sh.rolling(n).max().shift(1).values, sl.rolling(n).min().shift(1).values
            for filt in (False, True):
                lg, st = c > hh, c < ll
                if filt:
                    lg, st = lg & (c > e100), st & (c < e100)
                out.append((f"donchian{n}{'+ema100' if filt else ''}", ev(lg), ev(st)))
        for f, s in ((9, 21), (20, 50), (50, 200)):
            up = ema(f) > ema(s)
            out.append((f"ema_cross{f}/{s}", ev(up), ev(~up)))
        macd = ema(12) - ema(26)
        sig = pd.Series(macd).ewm(span=9, adjust=False).mean().values
        out.append(("macd_cross", ev(macd > sig), ev(macd < sig)))
        for ln, fac in ((10, 3.0), (14, 2.0)):
            d, _ = ind.supertrend(h, l, c, ln, fac)
            out.append((f"supertrend{ln}x{fac:g}", ev(d < 0), ev(d > 0)))
        # --- momentum / reversion por retorno normalizado por ATR
        for n in (12, 48):
            ret = (sc - sc.shift(n)).values / atr
            for thr in (3, 5):
                out.append((f"roc{n}_mom{thr}", ev(ret > thr), ev(ret < -thr)))
                out.append((f"roc{n}_rev{thr}", ev(ret < -thr), ev(ret > thr)))
        # --- osciladores
        r = ind.rsi(sc, 14).values
        for lo, hi in ((30, 70), (20, 80)):
            out.append((f"rsi_rev{lo}/{hi}", ev(r < lo), ev(r > hi)))
        for hi, lo in ((70, 30), (60, 40)):
            out.append((f"rsi_mom{hi}/{lo}", ev(r > hi), ev(r < lo)))
        ll14, hh14 = sl.rolling(14).min(), sh.rolling(14).max()
        k = (100 * (sc - ll14) / (hh14 - ll14)).values
        dd = pd.Series(k).rolling(3).mean().values
        out.append(("stoch_rev", ev((k < 20) & (k > dd)), ev((k > 80) & (k < dd))))
        # --- bandas
        m20, s20 = sc.rolling(20).mean().values, sc.rolling(20).std().values
        for kk in (2.0, 2.5):
            up_, lo_ = m20 + kk * s20, m20 - kk * s20
            out.append((f"boll_rev{kk:g}", ev(c < lo_), ev(c > up_)))
            out.append((f"boll_brk{kk:g}", ev(c > up_), ev(c < lo_)))
        dev = (c - e20) / atr
        for thr in (2.5, 3.5):
            out.append((f"ema20dev_mom{thr:g}", ev(dev > thr), ev(dev < -thr)))
            out.append((f"ema20dev_rev{thr:g}", ev(dev < -thr), ev(dev > thr)))
        # --- volumen y velas
        vs = (sv / sv.rolling(20).mean()).values
        body = (c - o) / atr
        spike = (vs > 3) & (np.abs(body) > 1)
        out.append(("vol_spike_follow", ev(spike & (body > 0)), ev(spike & (body < 0))))
        out.append(("vol_spike_fade", ev(spike & (body < 0)), ev(spike & (body > 0))))
        po, pc = np.r_[np.nan, o[:-1]], np.r_[np.nan, c[:-1]]
        bull = (c > o) & (pc < po) & (c >= po) & (o <= pc)
        bear = (c < o) & (pc > po) & (c <= po) & (o >= pc)
        out.append(("engulfing", ev(bull), ev(bear)))
        dn = pd.Series((c < np.r_[np.nan, c[:-1]]).astype(float))
        up = pd.Series((c > np.r_[np.nan, c[:-1]]).astype(float))
        for n in (4, 6):
            sd, su = (dn.rolling(n).sum() == n).values, (up.rolling(n).sum() == n).values
            out.append((f"streak{n}_rev", ev(sd), ev(su)))
            out.append((f"streak{n}_mom", ev(su), ev(sd)))
    return out, atr


# ------------------------------------------------------------------ formas de salir
EXITS = {"T6": ("time", 6), "T24": ("time", 24), "TR3": ("trail", 3.0)}
TIME_STOP_K = 2.0   # stop de las salidas por tiempo: 2 ATR


def sim_time(i, d, entry, a, H, o, h, l, c):
    """Stop a TIME_STOP_K ATR + salida a las H velas. Devuelve (R_bruto, velas, resultado, idx_salida)."""
    n = len(c)
    end = min(n - 1, i + H)
    risk = TIME_STOP_K * a
    stop = entry - d * risk
    if end <= i:
        return 0.0, 0, "open", i
    if d == 1:
        hit = np.nonzero(l[i + 1:end + 1] <= stop)[0]
    else:
        hit = np.nonzero(h[i + 1:end + 1] >= stop)[0]
    if hit.size:
        j = i + 1 + int(hit[0])
        px = min(stop, o[j]) if d == 1 else max(stop, o[j])
        return d * (px - entry) / risk, j - i, "SL", j
    return d * (c[end] - entry) / risk, end - i, "T", end


def sim_trail(i, d, entry, a, k, o, h, l, c, atr, max_bars=400):
    n = len(c)
    sl = entry - d * k * a
    tr = new_trade(entry, sl, d, k)
    end = min(n - 1, i + max_bars)
    j = i
    for j in range(i + 1, end + 1):
        px = advance(tr, o[j], h[j], l[j], atr[j])
        if px is not None:
            return result_r(tr, px), j - i, "TRAIL", j
    return result_r(tr, c[j]), j - i, "open", j


def run_config(sig_idx, sig_dir, bars, exit_name, fee, slip, collect=None, sym="", times=None):
    """Simula todas las señales de UNA serie con UNA forma de salida (una operacion a la vez). -> (t_entrada, t_salida, R_neto)."""
    kind, par = EXITS[exit_name]
    o, h, l, c, atr = bars
    ts, tx, rs = [], [], []
    busy = -1
    for i, d in zip(sig_idx, sig_dir):
        if i <= busy or i < WARM or not (atr[i] > 0):
            continue
        a, entry = atr[i], c[i]
        if kind == "time":
            g, nb, res, j = sim_time(i, d, entry, a, par, o, h, l, c)
            sl = entry - d * TIME_STOP_K * a
        else:
            g, nb, res, j = sim_trail(i, d, entry, a, par, o, h, l, c, atr)
            sl = entry - d * par * a
        busy = j
        cr = cost_r(entry, sl, fee, slip)
        if cr > 0.6:                      # costes absurdos frente al riesgo: no se opera
            continue
        net = g - cr
        ts.append(times[i]); tx.append(times[j]); rs.append(net)
        if collect is not None:
            collect.append([sym, d, i, int(times[i]), round(entry, 8), round(sl, 8), round(g, 3), round(net, 3), nb, res])
    return ts, tx, rs


def tstat(times, r, block_days=7):
    """n, media, t con error agrupado por bloques de `block_days` dias (las operaciones de un bloque comparten mercado y se solapan)."""
    r = np.asarray(r, float)
    n = len(r)
    if n < 30:
        return n, float("nan"), float("nan")
    m = r.mean()
    s = pd.Series(r - m).groupby(np.asarray(times) // (block_days * MS_DAY)).sum()
    se = math.sqrt(float((s ** 2).sum())) / n
    return n, float(m), float(m / se) if se > 0 else float("nan")


# ------------------------------------------------------------------ datos
def pick_symbols(bx, k):
    cs = bx.contracts()
    tk = {t["symbol"]: t for t in bx.tickers()}
    rows = []
    for c in cs:
        s = c.get("symbol", "")
        if not s.endswith("-USDT") or int(c.get("status", 1)) != 1:
            continue
        if any(s.upper().startswith(p) for p in config.EXCLUDE_PREFIX):
            continue
        t = tk.get(s, {})
        try:
            qv = float(t.get("quoteVolume") or 0) or float(t.get("volume") or 0) * float(t.get("lastPrice") or 0)
        except Exception:  # noqa
            qv = 0
        if qv >= config.MIN_QUOTE_VOLUME:
            rows.append((qv, s))
    rows.sort(reverse=True)
    syms = [s for _, s in rows]
    if k >= len(syms):
        return syms
    step = len(syms) / k
    return [syms[int(i * step)] for i in range(k)]


def load_data(bx, tfs, syms, days, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    data = {}
    jobs = [(tf, s) for tf in tfs for s in syms]

    def fetch(job):
        tf, s = job
        path = os.path.join(cache_dir, f"{s}_{tf}_{days}.pkl")
        if os.path.exists(path) and time.time() - os.path.getmtime(path) < 12 * 3600:
            with open(path, "rb") as f:
                return job, pickle.load(f)
        total = int(days * 86400 / config.TF_SECONDS[tf]) + WARM
        try:
            df = to_df(bx.klines_hist(s, tf, total), config.TF_SECONDS[tf] * 1000)
        except Exception:  # noqa
            return job, None
        if len(df) < WARM + 300:
            return job, None
        with open(path, "wb") as f:
            pickle.dump(df, f)
        return job, df

    with ThreadPoolExecutor(max_workers=config.WORKERS) as ex:
        for job, df in ex.map(fetch, jobs):
            if df is not None:
                data[job] = df
    return data


# ------------------------------------------------------------------ nucleo
_G = {}


def _null_init(data, tfs, syms, args):
    _G.update(data=data, tfs=tfs, syms=syms, args=args)


def _null_task(k):
    """Una serie sustituta completa (semilla propia: el resultado no depende del orden ni del nº de procesos)."""
    rng = np.random.default_rng([12345, k])
    sdata = {key: surrogate(d, rng) for key, d in _G["data"].items()}
    sdf, _ = evaluate(sdata, _G["tfs"], _G["syms"], _G["args"], verbose=False)
    return k, summary(valid(sdf, _G["args"]))


def surrogate(df, rng):
    """Serie sin direccion predecible: cada barra se refleja (o no) al azar en log-precio. Conserva volatilidad,
    agrupacion de volatilidad, volumen, forma de las mechas y huecos de apertura."""
    o, h, l, c = (df[k].values.astype(float) for k in ("open", "high", "low", "close"))
    n = len(df)
    rc, rh, rl = np.log(c / o), np.log(h / o), np.log(l / o)
    gap = np.log(o[1:] / c[:-1])
    sgn = rng.choice([-1.0, 1.0], n)
    rc2 = sgn * rc
    rh2 = np.where(sgn > 0, rh, -rl)
    rl2 = np.where(sgn > 0, rl, -rh)
    logo = np.empty(n)
    logo[0] = np.log(o[0])
    logo[1:] = logo[0] + np.cumsum(rc2[:-1] + gap)
    o2 = np.exp(logo)
    out = df.copy()
    out["open"], out["close"] = o2, o2 * np.exp(rc2)
    out["high"], out["low"] = o2 * np.exp(rh2), o2 * np.exp(rl2)
    return out


def evaluate(data, tfs, syms, args, verbose=True):
    """Todas las señales x salidas. Devuelve (DataFrame de resultados, sigdb para exportar operaciones)."""
    results, sigdb = [], {}
    for tf in tfs:
        series = {s: data[(tf, s)] for s in syms if (tf, s) in data}
        if not series:
            continue
        tmin = min(int(d["time"].iloc[WARM]) for d in series.values())
        tmax = max(int(d["time"].iloc[-1]) for d in series.values())
        split = tmin + args.train * (tmax - tmin)
        t1 = time.time()
        per, bars = {}, {}
        for s, df in series.items():
            sigs, atr = build_signals(df)
            bars[s] = ((df["open"].values, df["high"].values, df["low"].values, df["close"].values, atr), df["time"].values)
            for name, lg, st in sigs:
                li, si = np.nonzero(lg)[0], np.nonzero(st)[0]
                idx = np.r_[li, si]
                dr = np.r_[np.ones(len(li), int), -np.ones(len(si), int)]
                order = np.argsort(idx, kind="stable")
                per.setdefault(name, {})[s] = (idx[order], dr[order])
        sigdb[tf] = (per, bars, split)
        for name, bysym in per.items():
            for ex_name in EXITS:
                ts, tx, rs = [], [], []
                for s, (idx, dr) in bysym.items():
                    b, tm = bars[s]
                    a, x, b_ = run_config(idx, dr, b, ex_name, args.fee, args.slip, times=tm)
                    ts += a; tx += x; rs += b_
                if not rs:
                    continue
                ts, tx, rs = np.asarray(ts), np.asarray(tx), np.asarray(rs)
                tr, te = (ts < split) & (tx < split), ts >= split      # purga: train no puede terminar dentro del test
                n1, m1, t1_ = tstat(ts[tr], rs[tr], args.block_days)
                n2, m2, t2_ = tstat(ts[te], rs[te], args.block_days)
                results.append(dict(tf=tf, name=name, exit=ex_name, n_tr=n1, m_tr=m1, t_tr=t1_, n_te=n2, m_te=m2, t_te=t2_))
        if verbose:
            print(f"  [{tf}] {len(per)} señales x {len(EXITS)} salidas en {time.time() - t1:.0f}s")
    return pd.DataFrame(results), sigdb


def valid(df, args):
    return df[(df["n_tr"] >= args.min_n_train) & (df["n_te"] >= args.min_n_test)].dropna(subset=["t_tr", "t_te"]).copy()


def summary(ok):
    pos = ok[ok["m_tr"] > 0]
    surv = ok[(ok["t_tr"] > 2) & (ok["t_te"] > 2) & (ok["m_te"] > 0)]
    sel = ok.loc[ok["t_tr"].idxmax()]                      # lo que haria el proceso real: elegir la mejor por train
    return dict(M=len(ok), surv=len(surv), sel_t_te=float(sel["t_te"]), sel_m_te=float(sel["m_te"]), max_t=float(ok["t_tr"].max()) if len(ok) else float("nan"),
                persist=100 * float((pos["m_te"] > 0).mean()) if len(pos) else float("nan"),
                mean_tr=float(ok["m_tr"].mean()), mean_te=float(ok["m_te"].mean()),
                n_tpos_tr=int((ok["t_tr"] > 2).sum()))


def run(args, bx=None):
    bx = bx or BingX()
    tfs = [t.strip().lower() for t in args.tfs.split(",") if t.strip()]
    for t in tfs:
        if t not in config.TF_SECONDS:
            sys.exit(f"temporalidad no soportada: {t}")
    syms = pick_symbols(bx, args.symbols)
    print(f"{len(syms)} monedas · {args.days} dias · TFs {tfs} · fee {args.fee}%/lado + slip {args.slip}%/lado · "
          f"train {int(args.train * 100)}% / test {int(100 - args.train * 100)}% · {args.null} series sustitutas")
    t0 = time.time()
    data = load_data(bx, tfs, syms, args.days, args.cache)
    print(f"series: {len(data)} en {time.time() - t0:.0f}s")
    if not data:
        sys.exit("No se pudo descargar ninguna serie (revisa red / BINGX_BASE_URL).")

    print("\nDatos REALES:")
    df, sigdb = evaluate(data, tfs, syms, args)
    df.to_csv(args.out, index=False)
    ok = valid(df, args)
    if len(ok) < 10:
        sys.exit(f"Solo {len(ok)} configuraciones con muestra suficiente; amplia --days o --symbols.")
    real = summary(ok)

    nulls = []
    if args.null:
        jobs = max(1, min(args.jobs, args.null))
        print(f"\nSeries sustitutas (sin direccion predecible): {args.null} con {jobs} proceso(s)...")
        t1 = time.time()
        if jobs == 1:
            _null_init(data, tfs, syms, args)
            for k in range(args.null):
                nulls.append(_null_task(k)[1])
                print(f"  sustituta {k + 1}/{args.null} lista ({time.time() - t1:.0f}s)")
        else:
            with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("spawn"),
                                     initializer=_null_init, initargs=(data, tfs, syms, args)) as ex:
                for k, sm in ex.map(_null_task, range(args.null)):
                    nulls.append(sm)
                    print(f"  sustituta {k + 1}/{args.null} lista ({time.time() - t1:.0f}s)")

    print(f"\n=== {real['M']} configuraciones evaluadas (de {len(df)}; el resto no llega a {args.min_n_train} ops en train / {args.min_n_test} en test) ===")
    print("\nMejores 15 elegidas por TRAIN (el test no se mira para elegir):")
    print(f"{'TF':<5}{'señal':<22}{'salida':<7}{'n tr':>6}{'R tr':>8}{'t tr':>7}{'n te':>7}{'R te':>8}{'t te':>7}")
    top = ok.sort_values("t_tr", ascending=False).head(15)
    for _, r in top.iterrows():
        print(f"{r.tf:<5}{r['name']:<22}{r['exit']:<7}{r.n_tr:>6.0f}{r.m_tr:>8.3f}{r.t_tr:>7.2f}{r.n_te:>7.0f}{r.m_te:>8.3f}{r.t_te:>7.2f}")

    print("\n=== DIAGNOSTICO: datos reales frente a datos sin ventaja (lo importante) ===")
    verdict_ok = False
    if nulls:
        def col(k):
            v = [x[k] for x in nulls]
            return f"{np.mean(v):.2f} (rango {np.min(v):.2f} a {np.max(v):.2f})"

        def pval(k):                                    # P(sustituta >= real), con correccion +1
            return (1 + sum(1 for x in nulls if x[k] >= real[k])) / (1 + len(nulls))
        print(f"{'':<50}{'REAL':>8}   {'SUSTITUTAS (sin ventaja)'}")
        print(f"{'Supervivientes (R>0, t>2 en train Y test)':<50}{real['surv']:>8}   {col('surv')}")
        print(f"{'Mejor t en train':<50}{real['max_t']:>8.2f}   {col('max_t')}")
        print(f"{'Configs con t>2 en train':<50}{real['n_tpos_tr']:>8}   {col('n_tpos_tr')}")
        print(f"{'% de R>0 en train que sigue R>0 en test':<50}{real['persist']:>7.0f}%   {col('persist')}")
        print(f"{'R neto medio de todas las configs (test)':<50}{real['mean_te']:>+8.3f}   {col('mean_te')}")
        print(f"{'LA ELEGIDA POR TRAIN -> R en test':<50}{real['sel_m_te']:>+8.3f}   {col('sel_m_te')}")
        print(f"{'LA ELEGIDA POR TRAIN -> t en test':<50}{real['sel_t_te']:>8.2f}   {col('sel_t_te')}")
        p_sel, p_max, p_sv = pval("sel_t_te"), pval("max_t"), pval("surv")
        print(f"\np-valor empirico (prob. de que datos SIN ventaja den algo igual o mejor, {len(nulls)} sustitutas):")
        print(f"  elegida por train -> t en test : {p_sel:.3f}   <- la prueba decisiva (el test no se uso para elegir)")
        print(f"  mejor t en train               : {p_max:.3f}   (solo orientativo: el train se uso para elegir)")
        print(f"  nº de supervivientes           : {p_sv:.3f}")
        if len(nulls) < 20:
            print(f"  (con {len(nulls)} sustitutas el p-valor minimo posible es {1 / (1 + len(nulls)):.3f}; usa --null 20 o mas)")
        verdict_ok = p_sel <= 0.05 and real["surv"] > 0 and real["sel_t_te"] > 2
    else:
        print("(sin --null no hay forma fiable de saber cuantas supervivientes son azar; las configuraciones se parecen demasiado entre si "
              "para usar una formula)")
        print(f"Supervivientes: {real['surv']} · mejor t train {real['max_t']:.2f} · persistencia {real['persist']:.0f}% · "
              f"elegida por train -> test R {real['sel_m_te']:+.3f} (t {real['sel_t_te']:.2f})")
    print("\nVEREDICTO:", "hay indicio de ventaja (candidata, falta papel con datos nuevos)." if verdict_ok
          else "SIN evidencia de ventaja: lo que parece rentable en train es indistinguible del azar.")
    surv = ok[(ok["t_tr"] > 2) & (ok["t_te"] > 2) & (ok["m_te"] > 0)]
    if len(surv):
        print("\nSUPERVIVIENTES (candidatas, NO ganadoras: hace falta papel con datos nuevos):")
        for _, r in surv.sort_values("t_te", ascending=False).iterrows():
            print(f"  {r.tf} {r['name']} {r['exit']}: train {r.m_tr:+.3f}R (t {r.t_tr:.1f}) · test {r.m_te:+.3f}R (t {r.t_te:.1f})")
    else:
        print("\nNinguna configuracion supera train Y test: no hay evidencia de ventaja en esta biblioteca.")

    rows = []
    for _, r in top.head(args.export_top).iterrows():
        per, bars, split = sigdb[r.tf]
        colr = []
        for s, (idx, dr) in per[r["name"]].items():
            b, tm = bars[s]
            run_config(idx, dr, b, r["exit"], args.fee, args.slip, collect=colr, sym=s, times=tm)
        for x in colr:
            rows.append([r.tf, f"{r['name']}|{r['exit']}", 0, x[0], x[1], 0, x[2], x[3], x[4], x[5], x[6], x[7], x[8], x[9], int(split)])
    with open(args.trades, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tf", "variant", "min_score", "symbol", "dir", "score", "bar", "bar_time", "entry", "sl",
                    "R_bruto", "R_neto", "velas", "resultado", "split_ms"])
        w.writerows(rows)
    print(f"\nTodas las configuraciones: {args.out}\nOperaciones de las {args.export_top} mejores por train: {args.trades}  ->  python analiza_csv.py --file {args.trades}")


def main(argv=None, bx=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tfs", default="1h,4h")
    ap.add_argument("--symbols", type=int, default=60)
    ap.add_argument("--days", type=int, default=730)
    ap.add_argument("--train", type=float, default=0.6, help="fraccion inicial del periodo usada para elegir")
    ap.add_argument("--null", type=int, default=20, help="series sustitutas sin ventaja para calibrar el azar (0 = sin calibrar)")
    ap.add_argument("--jobs", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)), help="procesos en paralelo para las sustitutas")
    ap.add_argument("--block-days", type=int, default=7, help="tamaño del bloque (dias) para el error estandar agrupado")
    ap.add_argument("--fee", type=float, default=config.FEE_PCT)
    ap.add_argument("--slip", type=float, default=config.SLIP_PCT)
    ap.add_argument("--min-n-train", type=int, default=150)
    ap.add_argument("--min-n-test", type=int, default=100)
    ap.add_argument("--export-top", type=int, default=5)
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--out", default="screener_results.csv")
    ap.add_argument("--trades", default="screener_top_trades.csv")
    run(ap.parse_args(argv), bx)


if __name__ == "__main__":
    main()
