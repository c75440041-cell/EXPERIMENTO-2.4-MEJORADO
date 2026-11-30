"""
Experimentos con validacion fuera de muestra (datos reales de BingX, solo endpoints publicos).

  python experimentos.py --tfs 1h,4h --symbols 150 --days 180

Hipotesis fijadas ANTES de mirar resultados (no se añaden mas tras ver los numeros):
  base               parametros actuales del bot
  tendencia EMA200   solo long si cierra sobre su EMA200 (y short bajo ella): QM como continuacion de la tendencia mayor
  estructura grande  PIV_LEN=8 y MIN_LEG=2 ATR: solo estructuras grandes, menos ruido
y cada una se separa en TODAS / LONG / SHORT.

Protocolo: primeros 2/3 del periodo = entrenamiento, ultimo 1/3 = validacion (no se toca para decidir).
  CANDIDATO = z(entrenamiento) >= 2  Y  z(validacion) >= 1.28  Y  suficientes señales.
  INESTABLE = significativo en las dos partes pero con signo contrario (efecto de regimen de mercado, no ventaja).
Tambien imprime la deriva media del mercado (comprar y mantener todas las monedas) en cada parte: si los SHORT ganan
cuando el mercado cae y pierden cuando sube, lo que ves es direccion del mercado, no ventaja del patron.
Con muchas celdas, alguna saldra positiva por azar: el script calcula cuantos falsos CANDIDATO cabe esperar.
"""
import argparse
import csv

import numpy as np

import config
from backtest import load_data, pick_symbols, simulate
from bingx import BingX
from strategy import Params, cost_r, run_qm

VARIANTS = {
    "base": {},
    "tendencia EMA200": {"trend_len": 200},
    "estructura grande": {"piv_len": 8, "min_leg": 2.0},
}
SIDES = (("TODAS", None), ("LONG", 1), ("SHORT", -1))


def stats(rs):
    n = len(rs)
    if n < 2:
        return n, float("nan"), float("nan")
    m = float(np.mean(rs))
    se = float(np.std(rs, ddof=1) / np.sqrt(n))
    return n, m, (m / se if se > 0 else float("nan"))


def verdict(tr, ho):
    (n1, m1, z1), (n2, m2, z2) = tr, ho
    if n1 < 60 or n2 < 30:
        return "pocas señales"
    if z1 >= 2 and z2 >= 1.28:
        return "CANDIDATO"
    if abs(z1) >= 2 and abs(z2) >= 2 and z1 * z2 < 0:
        return "INESTABLE (cambia de signo)"
    if z1 <= -2:
        return "NEGATIVO"
    return "sin evidencia"


def main(args):
    bx = BingX()
    tfs = [t.strip().lower() for t in args.tfs.split(",") if t.strip()]
    syms = pick_symbols(bx, args.symbols)
    print(f"{len(syms)} monedas · {args.days} dias · TFs {tfs} · fee {args.fee}%/lado + slip {args.slip}%/lado")
    data = load_data(bx, tfs, syms, args.days)

    base = dict(config.STRATEGY)
    out_rows, cells, csv_rows, drift = [], 0, [], []
    for tf in tfs:
        times = [(int(df["time"].iloc[0]), int(df["time"].iloc[-1])) for (t, _), df in data.items() if t == tf]
        if not times:
            continue
        tmin, tmax = min(a for a, _ in times), max(b for _, b in times)
        cut = tmin + 2 / 3 * (tmax - tmin)
        d_tr, d_ho = [], []
        for (t, _), df in data.items():
            if t != tf:
                continue
            a_ = df[df["time"] < cut]["close"].values
            b_ = df[df["time"] >= cut]["close"].values
            if len(a_) > 5:
                d_tr.append(a_[-1] / a_[0] - 1)
            if len(b_) > 5:
                d_ho.append(b_[-1] / b_[0] - 1)
        drift.append((tf, 100 * float(np.mean(d_tr)) if d_tr else float("nan"), 100 * float(np.mean(d_ho)) if d_ho else float("nan")))
        for vname, over in VARIANTS.items():
            p = Params(**dict(base, **over))
            tr = []                                           # (tiempo, lado, R neto)
            for s in syms:
                df = data.get((tf, s))
                if df is None:
                    continue
                r = run_qm(df, p)
                if not r:
                    continue
                o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
                for sg in r["signals"]:
                    if cost_r(sg["entry"], sg["sl"], args.fee, args.slip) > args.max_cost_r:
                        continue
                    _, net, _, res = simulate(sg, o, h, l, c, config.TP1_PCT / 100.0, config.MOVE_BE,
                                              args.fee, args.slip, args.max_bars)
                    t = int(df["time"].iloc[sg["bar"]])
                    tr.append((t, sg["dir"], net))
                    csv_rows.append([tf, vname, s, sg["dir"], t, round(net, 3), res])
            for sname, sd in SIDES:
                sel = [(t, x) for t, d, x in tr if sd is None or d == sd]
                a = stats([x for t, x in sel if t < cut])
                b = stats([x for t, x in sel if t >= cut])
                cells += 1
                out_rows.append((tf, vname, sname, a, b, verdict(a, b)))

    f = lambda x: "  —  " if x != x else f"{x:+.2f}"  # noqa
    print(f"\n{'TF':<4}{'variante':<19}{'lado':<7}| {'ENTRENAMIENTO':^25} | {'VALIDACION (no tocada)':^25} | veredicto")
    print(f"{'':<30}| {'n':>5}{'R neto':>9}{'z':>8}   | {'n':>5}{'R neto':>9}{'z':>8}   |")
    for tf, vn, sn, a, b, v in out_rows:
        print(f"{tf:<4}{vn:<19}{sn:<7}| {a[0]:>5}{f(a[1]):>9}{f(a[2]):>8}   | {b[0]:>5}{f(b[1]):>9}{f(b[2]):>8}   | {v}")
    print("\nDeriva media del mercado (comprar y mantener todas las monedas):")
    for tf, a_, b_ in drift:
        print(f"  {tf}: entrenamiento {a_:+.1f}% · validacion {b_:+.1f}%")
    fp = cells * 0.0228 * 0.10
    print(f"\n{cells} celdas probadas: por puro azar cabe esperar ~{fp:.2f} falsos CANDIDATO "
          f"({100 * min(1, fp):.0f}% de que aparezca al menos uno sin edge real).")
    print("Un CANDIDATO solo cuenta si ademas tiene sentido (no es una celda suelta) y se repite al volver a correr con otras monedas/fechas.")
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["tf", "variante", "symbol", "dir", "bar_time", "R_neto", "resultado"])
        w.writerows(csv_rows)
    print(f"Operaciones guardadas en {args.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tfs", default="1h,4h")
    ap.add_argument("--symbols", type=int, default=150)
    ap.add_argument("--days", type=int, default=180)
    ap.add_argument("--fee", type=float, default=config.FEE_PCT)
    ap.add_argument("--slip", type=float, default=config.SLIP_PCT)
    ap.add_argument("--max-cost-r", type=float, default=config.MAX_COST_R)
    ap.add_argument("--max-bars", type=int, default=150)
    ap.add_argument("--out", default="experimentos_trades.csv")
    main(ap.parse_args())
