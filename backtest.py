"""
Backtest del bot de TENDENCIA con datos reales de BingX (solo endpoints publicos, sin claves).

  python backtest.py                                          # 4h y 1d · 40 monedas · 365 dias
  python backtest.py --tfs 4h --symbols 100 --days 730 --out trades.csv
  python backtest.py --tfs 4h --breaks 20,55 --ktrails 3     # compara variantes (cada una extra aumenta el riesgo de sobreajuste)

Usa EXACTAMENTE la misma regla que el bot (strategy.advance): entrada al cierre de la vela de la señal, stop inicial,
trailing por ATR, hueco = salida a la apertura, comisiones y deslizamiento. Una sola operacion por moneda a la vez.
Despues: python analiza_csv.py --file trades.csv   (mitades, long/short, concentracion por moneda, t agrupado por dia)
"""
import argparse
import csv
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import config
from bingx import BingX, to_df
from strategy import Params, advance, cost_r, new_trade, result_r, run_trend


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
    step = len(syms) / k                      # muestra estratificada por volumen
    return [syms[int(i * step)] for i in range(k)]


def simulate(sg, o, h, l, c, atr, max_bars, fee, slip):
    """Devuelve (R_bruto, R_neto, velas, resultado, indice_de_salida)."""
    i, n = sg["bar"], len(c)
    tr = new_trade(sg["entry"], sg["sl"], sg["dir"], sg["k_trail"])
    end = min(n - 1, i + max_bars)
    exit_px, res, j = None, "", i
    for j in range(i + 1, end + 1):
        exit_px = advance(tr, o[j], h[j], l[j], atr[j])
        if exit_px is not None:
            break
    if exit_px is None:
        exit_px = c[j]
        res = "open" if j == n - 1 else "timeout"
    else:
        g = result_r(tr, exit_px)
        res = "SL" if not tr["moved"] else ("TRAIL+" if g > 0 else "TRAIL-")
    gross = result_r(tr, exit_px)
    net = gross - cost_r(sg["entry"], sg["sl"], fee, slip)
    return gross, net, j - i, res, j


def run(args):
    bx = BingX()
    tfs = [t.strip().lower() for t in args.tfs.split(",") if t.strip()]
    for t in tfs:
        if t not in config.TF_SECONDS:
            sys.exit(f"temporalidad no soportada: {t}")
    breaks = [int(x) for x in args.breaks.split(",")]
    ktrails = [float(x) for x in args.ktrails.split(",")]
    syms = pick_symbols(bx, args.symbols)
    print(f"{args.strategy} · {len(syms)} monedas · {args.days} dias · TFs {tfs} · rupturas {breaks} · trailing {ktrails} ATR · "
          f"stop {args.kstop} ATR · EMA{args.ema} · fee {args.fee}%/lado + slip {args.slip}%/lado")

    warm = max(args.ema * 2, max(breaks) + 1, 60, 260 if args.strategy == "momentum" else 0)
    jobs = [(tf, s) for tf in tfs for s in syms]

    def fetch(job):
        tf, s = job
        total = int(args.days * 86400 / config.TF_SECONDS[tf]) + warm
        try:
            df = to_df(bx.klines_hist(s, tf, total), config.TF_SECONDS[tf] * 1000)
            return job, df if len(df) >= warm + 50 else None
        except Exception:  # noqa
            return job, None

    t0 = time.time()
    data = {}
    with ThreadPoolExecutor(max_workers=config.WORKERS) as ex:
        for job, df in ex.map(fetch, jobs):
            if df is not None:
                data[job] = df
    print(f"descargadas {len(data)}/{len(jobs)} series en {time.time() - t0:.0f}s")
    if not data:
        sys.exit("No se pudo descargar ninguna serie (revisa red / BINGX_BASE_URL).")

    rows, trades = [], []
    for tf in tfs:
        # momentum no usa la longitud de ruptura: repetirla duplicaba cada operacion en el CSV (y el t de analiza_csv)
        for nb in (breaks if args.strategy == "donchian" else breaks[:1]):
            for kt in ktrails:
                var = (f"mom{args.lookback}x{args.thr:g}_k{kt:g}" if args.strategy == "momentum" else f"n{nb}_k{kt:g}")
                p = Params(name=args.strategy, lookback=args.lookback, thr=args.thr, n_break=nb, ema_len=args.ema,
                           atr_len=14, k_stop=args.kstop, k_trail=kt)
                rs, rg, bars, costs, risks, res_cnt, dirs = [], [], [], [], [], {}, []
                used, span = 0, 0.0
                for s in syms:
                    df = data.get((tf, s))
                    if df is None:
                        continue
                    used += 1
                    span = max(span, (len(df) - warm) * config.TF_SECONDS[tf] / 86400)
                    r = run_trend(df, p)
                    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
                    busy = -1
                    for sg in r["signals"]:
                        if sg["bar"] <= busy:
                            continue                       # una operacion por moneda a la vez
                        cr = cost_r(sg["entry"], sg["sl"], args.fee, args.slip)
                        if cr > args.max_cost_r:
                            continue
                        g, nt, nbars, res, j = simulate(sg, o, h, l, c, r["atr"], args.max_bars, args.fee, args.slip)
                        busy = j
                        rg.append(g); rs.append(nt); bars.append(nbars); costs.append(cr); dirs.append(sg["dir"])
                        risks.append(abs(sg["entry"] - sg["sl"]) / sg["entry"] * 100)
                        res_cnt[res] = res_cnt.get(res, 0) + 1
                        trades.append([tf, var, 0, s, sg["dir"], 0, sg["bar"], int(df["time"].iloc[sg["bar"]]),
                                       round(sg["entry"], 8), round(sg["sl"], 8), round(g, 3), round(nt, 3), nbars, res])
                n = len(rs)
                gp = sum(x for x in rs if x > 0)
                gl = -sum(x for x in rs if x < 0)
                wins = [x for x in rs if x > 0]
                loss = [x for x in rs if x <= 0]
                rows.append(dict(
                    tf=tf, var=var, coins=used, n=n, per_day=n / span if span else 0,
                    longs=sum(1 for d in dirs if d == 1), shorts=sum(1 for d in dirs if d == -1),
                    win=100 * len(wins) / n if n else float("nan"),
                    avg_gross=float(np.mean(rg)) if n else float("nan"), avg_net=float(np.mean(rs)) if n else float("nan"),
                    pf=gp / gl if gl > 0 else (float("inf") if gp > 0 else float("nan")),
                    aw=float(np.mean(wins)) if wins else float("nan"), al=float(np.mean(loss)) if loss else float("nan"),
                    tot=float(np.sum(rs)) if n else 0.0, cost=float(np.mean(costs)) if n else float("nan"),
                    risk=float(np.mean(risks)) if n else float("nan"), bars=float(np.mean(bars)) if n else float("nan"),
                    res=res_cnt))

    print("\n=== OPERACIONES (con comisiones y slippage) ===")
    print(f"{'TF':<5}{'variante':<10}{'monedas':>8}{'ops':>6}{'/dia':>6}{'long':>6}{'short':>6}{'win%':>6}{'R bruto':>9}{'R neto':>8}"
          f"{'PF':>6}{'R gan.':>8}{'R perd.':>8}{'R total':>9}{'coste R':>9}{'riesgo%':>9}{'velas':>7}")
    for r in rows:
        print(f"{r['tf']:<5}{r['var']:<10}{r['coins']:>8}{r['n']:>6}{r['per_day']:>6.2f}{r['longs']:>6}{r['shorts']:>6}{r['win']:>6.0f}"
              f"{r['avg_gross']:>9.2f}{r['avg_net']:>8.2f}{r['pf']:>6.2f}{r['aw']:>8.2f}{r['al']:>8.2f}{r['tot']:>9.1f}"
              f"{r['cost']:>9.2f}{r['risk']:>9.1f}{r['bars']:>7.0f}")
    print("\nSalidas:", {f"{r['tf']}/{r['var']}": r["res"] for r in rows})
    print("\nOJO: seguir tendencia gana poco a menudo (win 30-45 %) y compensa con ganadoras grandes. Un R neto > 0 solo vale si el t agrupado "
          "por dia de analiza_csv.py supera ~2.5, es positivo en AMBAS mitades, sin las 5 mejores monedas, y con >= 300 operaciones.")

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tf", "variant", "min_score", "symbol", "dir", "score", "bar", "bar_time", "entry", "sl",
                    "R_bruto", "R_neto", "velas", "resultado"])
        w.writerows(trades)
    print(f"\nOperaciones guardadas en {args.out}  ->  python analiza_csv.py --file {args.out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tfs", default="4h,1d")
    ap.add_argument("--symbols", type=int, default=40)
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--strategy", default=config.STRATEGY["name"], choices=["momentum", "donchian"])
    ap.add_argument("--lookback", type=int, default=config.STRATEGY["lookback"], help="momentum: velas")
    ap.add_argument("--thr", type=float, default=config.STRATEGY["thr"], help="momentum: umbral en ATR")
    ap.add_argument("--breaks", default=str(config.STRATEGY["n_break"]), help="longitudes Donchian a comparar, ej. 20,55")
    ap.add_argument("--ktrails", default=f"{config.STRATEGY['k_trail']:g}", help="multiplos ATR del trailing a comparar, ej. 2,3,4")
    ap.add_argument("--kstop", type=float, default=config.STRATEGY["k_stop"])
    ap.add_argument("--ema", type=int, default=config.STRATEGY["ema_len"])
    ap.add_argument("--fee", type=float, default=config.FEE_PCT)
    ap.add_argument("--slip", type=float, default=config.SLIP_PCT)
    ap.add_argument("--max-cost-r", type=float, default=config.MAX_COST_R)
    ap.add_argument("--max-bars", type=int, default=600, help="velas maximas en operacion antes de cerrar a mercado")
    ap.add_argument("--out", default="trades.csv")
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
