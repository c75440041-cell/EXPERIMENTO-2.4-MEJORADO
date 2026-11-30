"""
Analiza las operaciones de backtest.py / screener.py (o las cerradas en papel) separando TRAIN y TEST.

  python analiza_csv.py --file screener_top_trades.csv          # usa la columna split_ms que escribe screener.py
  python analiza_csv.py --file trades.csv --split 2026-02-07    # corte manual (backtest.py no lo guarda)
  python analiza_csv.py --file trades.csv --split-frac 0.6      # o: el primer 60 % del periodo es train
  python analiza_csv.py --state state.json                      # operaciones cerradas en PAPEL (todo cuenta como test)
  python analiza_csv.py --tf 4h --variant "roc48_mom3|TR3" --max-open 5 --risk 0.5

Que cambia respecto a la v1 (por que):
  * Las cifras que importan son las del TEST. Si la configuracion se ELIGIO mirando el train, medirla sobre todo el periodo es
    medirla con los mismos datos con los que se eligio (sesgo de seleccion): se enseña, pero marcado como "en muestra".
  * t con error agrupado por SEMANA (--block-days): las operaciones con trailing duran dias y se solapan, y las de un mismo dia
    comparten el mismo mercado. El t "simple" sobrestima mucho (p. ej. 5.2 frente a 0.4 en el test del 4h roc48).
  * Estres de costes (x2 y x3 comision+deslizamiento): en monedas pequeñas el deslizamiento real suele superar el 0.03 % supuesto.
  * Cuenta simulada con el limite real MAX_OPEN y riesgo fijo por operacion: el bot no puede tomar todas las señales a la vez.
  * Veredicto con criterios fijados de antemano: solo "PASA" si cumple TODOS.
"""
import argparse
import json
import math

import numpy as np
import pandas as pd

MS_DAY = 86_400_000
TF_MS = {"1m": 60e3, "3m": 180e3, "5m": 300e3, "15m": 900e3, "30m": 1800e3, "1h": 3600e3, "2h": 7200e3,
         "4h": 14400e3, "6h": 21600e3, "8h": 28800e3, "12h": 43200e3, "1d": 86400e3}
ORDER = {"1m": 1, "3m": 3, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "2h": 120, "4h": 240, "1d": 1440}


# ------------------------------------------------------------------ estadistica
def stats(g, block_days=7, col="R_neto"):
    r = g[col].to_numpy(float)
    n = len(r)
    if n == 0:
        return dict(n=0, win=np.nan, avg=np.nan, pf=np.nan, se=np.nan, t=np.nan, tot=0.0)
    gp, gl = r[r > 0].sum(), -r[r < 0].sum()
    m = r.mean()
    se = np.nan
    if n > 1:
        blk = (g["bar_time"].to_numpy() // (block_days * MS_DAY))
        s = pd.Series(r - m).groupby(blk).sum()
        se = math.sqrt(float((s ** 2).sum())) / n
    return dict(n=n, win=100 * (r > 0).mean(), avg=m,
                pf=gp / gl if gl > 0 else (np.inf if gp > 0 else np.nan),
                se=se, t=m / se if se and se > 0 else np.nan, tot=r.sum())


def line(label, s):
    pf = "inf" if np.isinf(s["pf"]) else f"{s['pf']:.2f}"
    if s["n"] == 0:
        return f"  {label:<26}{0:>6}"
    return (f"  {label:<26}{s['n']:>6}{s['win']:>6.0f}{s['avg']:>9.3f}{pf:>7}{s['se']:>8.3f}{s['t']:>7.2f}{s['tot']:>9.1f}")


HEAD = f"  {'':<26}{'n':>6}{'win%':>6}{'R neto':>9}{'PF':>7}{'SE':>8}{'t':>7}{'R tot':>9}"


def boot_blocks(g, block_days=7, B=4000, seed=1):
    """IC95 % del R neto medio remuestreando BLOQUES de semanas (respeta la dependencia temporal)."""
    if len(g) < 30:
        return (np.nan, np.nan)
    blk = g["bar_time"].to_numpy() // (block_days * MS_DAY)
    d = pd.DataFrame({"b": blk, "r": g["R_neto"].to_numpy()}).groupby("b")["r"].agg(["sum", "count"])
    S, N = d["sum"].to_numpy(), d["count"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(S), size=(B, len(S)))
    m = S[idx].sum(axis=1) / N[idx].sum(axis=1)
    return tuple(np.percentile(m, [2.5, 97.5]))


# ------------------------------------------------------------------ cuenta simulada con MAX_OPEN
def portfolio(g, tfms, max_open=5, risk_pct=0.5, sims=12):
    """Interes compuesto con riesgo fijo por operacion y maximo de posiciones simultaneas.
    Cuando llegan varias señales a la vez se elige al azar (el bot elige por fuerza de ruptura, que aqui no se guarda)."""
    if len(g) == 0:
        return None
    t_in = g["bar_time"].to_numpy(float) + tfms
    t_out = t_in + g["velas"].to_numpy(float) * tfms
    R = g["R_neto"].to_numpy(float)
    risk = risk_pct / 100.0
    rets, dds, takens = [], [], []
    for sd in range(sims):
        order = np.lexsort((np.random.default_rng(sd).random(len(g)), t_in))
        eq, peak, mdd, taken, open_ = 1.0, 1.0, 0.0, 0, []
        for i in order:
            ti = t_in[i]
            done = [p for p in open_ if p[0] <= ti]
            if done:
                for p in sorted(done):
                    eq *= 1 + p[1]
                    peak = max(peak, eq)
                    mdd = min(mdd, eq / peak - 1)
                open_ = [p for p in open_ if p[0] > ti]
            if len(open_) >= max_open:
                continue
            open_.append((t_out[i], risk * R[i]))
            taken += 1
        for p in sorted(open_):
            eq *= 1 + p[1]
            peak = max(peak, eq)
            mdd = min(mdd, eq / peak - 1)
        rets.append(eq - 1); dds.append(mdd); takens.append(taken)
    return dict(ret=float(np.mean(rets)), lo=float(np.min(rets)), hi=float(np.max(rets)),
                dd=float(np.mean(dds)), taken=float(np.mean(takens)))


# ------------------------------------------------------------------ informe de un grupo
def analyse(g, tf, var, split_ms, a):
    g = g.sort_values("bar_time").reset_index(drop=True)
    tfms = TF_MS.get(tf, 14400e3)
    d0, d1 = (pd.to_datetime(g["bar_time"].min(), unit="ms"), pd.to_datetime(g["bar_time"].max(), unit="ms"))
    tr, te = g[g["bar_time"] < split_ms], g[g["bar_time"] >= split_ms]
    print(f"\n{'=' * 82}\nTF {tf} · {var} · {len(g)} operaciones · {d0:%Y-%m-%d} -> {d1:%Y-%m-%d}"
          f" · corte train/test {pd.to_datetime(split_ms, unit='ms'):%Y-%m-%d}")
    print(HEAD + f"      (t con error agrupado por bloques de {a.block_days} dias)")
    print(line("TRAIN (donde se eligio)", stats(tr, a.block_days)))
    print(line("TEST  (fuera de muestra)", stats(te, a.block_days)))
    print(line("TOTAL (en muestra, no vale)", stats(g, a.block_days)))
    if len(te) == 0:
        print("  Sin operaciones en el test.")
        return None

    st = stats(te, a.block_days)
    lo, hi = boot_blocks(te, a.block_days)
    print(f"\n  TEST · IC95% bootstrap por bloques del R neto medio: [{lo:+.3f}, {hi:+.3f}]" + ("  <- incluye 0" if lo <= 0 <= hi else ""))
    if st["se"] == st["se"] and st["se"] > 0:
        print(f"  TEST · potencia: con este error (SE {st['se']:.3f}) solo se distingue de 0 una ventaja >= {2 * st['se']:.3f} R/operacion")

    # --- mitades del test, direccion
    mid = (te["bar_time"].min() + te["bar_time"].max()) / 2
    h1, h2 = te[te["bar_time"] < mid], te[te["bar_time"] >= mid]
    print("\n  TEST por mitades y direccion (deben coincidir en signo):")
    print(line("1a mitad del test", stats(h1, a.block_days)))
    print(line("2a mitad del test", stats(h2, a.block_days)))
    for nm, d in (("LONG", 1), ("SHORT", -1)):
        print(line(f"{nm}  · train", stats(tr[tr["dir"] == d], a.block_days)))
        print(line(f"{nm}  · test", stats(te[te["dir"] == d], a.block_days)))

    # --- costes
    cost = (te["R_bruto"] - te["R_neto"]).to_numpy(float)
    print(f"\n  TEST · estres de costes (hoy {cost.mean():.3f} R/operacion):")
    cost_rows = {}
    for k in (1, 2, 3):
        gk = te.assign(R_neto=te["R_bruto"] - k * (te["R_bruto"] - te["R_neto"]))
        cost_rows[k] = stats(gk, a.block_days)
        print(f"    comision+deslizamiento x{k}: R neto {cost_rows[k]['avg']:+.3f}  (t {cost_rows[k]['t']:+.2f})")

    # --- concentracion
    by = te.groupby("symbol")["R_neto"].agg(["count", "sum", "mean"]).sort_values("sum", ascending=False)
    top = by.head(a.top).index
    ex = te[~te["symbol"].isin(top)]
    print(f"\n  TEST · concentracion por moneda ({len(by)} monedas):")
    print("    mejores: " + " · ".join(f"{s.split('-')[0]} {row['sum']:+.1f}R" for s, row in by.head(a.top).iterrows()))
    print("    peores : " + " · ".join(f"{s.split('-')[0]} {row['sum']:+.1f}R" for s, row in by.tail(a.top).iterrows()))
    ex_s = stats(ex, a.block_days)
    print(f"    sin las {a.top} mejores: n={ex_s['n']} R neto {ex_s['avg']:+.3f} (t {ex_s['t']:+.2f}) · "
          f"monedas en positivo {(by['sum'] > 0).sum()}/{len(by)}")

    # --- desenlaces
    print("\n  TEST por desenlace:")
    for k, sub in te.groupby("resultado"):
        print(line(str(k), stats(sub, a.block_days)))

    # --- cuenta simulada
    pf = portfolio(te, tfms, a.max_open, a.risk, a.sims)
    days = (te["bar_time"].max() - te["bar_time"].min()) / MS_DAY
    print(f"\n  TEST · cuenta simulada (riesgo {a.risk:g}% por operacion, max. {a.max_open} abiertas, {days:.0f} dias, "
          f"{a.sims} sorteos de desempate):")
    print(f"    toma {pf['taken']:.0f} de {len(te)} señales · retorno {100 * pf['ret']:+.1f}% "
          f"(segun el desempate: {100 * pf['lo']:+.1f}% a {100 * pf['hi']:+.1f}%) · drawdown maximo {100 * pf['dd']:.1f}%")
    if pf["hi"] - pf["lo"] > 0.15:
        print("    OJO: el resultado depende mucho de QUE 5 señales se escogen cuando llegan muchas a la vez: es suerte, no ventaja.")

    # --- veredicto
    lg, sh = stats(te[te["dir"] == 1], a.block_days), stats(te[te["dir"] == -1], a.block_days)
    checks = [
        (f"n test >= {a.min_n}", st["n"] >= a.min_n),
        (f"R test > 0 y t >= {a.min_t:g}", st["avg"] > 0 and st["t"] >= a.min_t),
        ("IC95% bootstrap no incluye 0", lo > 0),
        ("R test > 0 con costes x2", cost_rows[2]["avg"] > 0),
        (f"R test > 0 sin las {a.top} mejores monedas", ex_s["avg"] > 0),
        ("LONG y SHORT con R test > 0", lg["avg"] > 0 and sh["avg"] > 0),
        ("R train > 0 (mismo signo)", stats(tr, a.block_days)["avg"] > 0 if len(tr) else True),
        ("cuenta simulada > 0 en test", pf["ret"] > 0),
    ]
    print("\n  VEREDICTO (criterios fijos, deben cumplirse TODOS):")
    for txt, ok in checks:
        print(f"    {'✔' if ok else '✘'} {txt}")
    passed = sum(ok for _, ok in checks)
    print(f"  => {'PASA (candidata: falta papel con datos nuevos)' if passed == len(checks) else 'NO PASA'} · {passed}/{len(checks)}")
    return passed == len(checks)


# ------------------------------------------------------------------ entrada
def from_state(path):
    """Operaciones cerradas en papel/real guardadas por trader.py -> mismo formato que el CSV."""
    with open(path, encoding="utf-8") as f:
        cl = json.load(f).get("closed", [])
    rows = []
    for x in cl:
        tfms = TF_MS.get(x["tf"], 14400e3)
        rows.append(dict(tf=x["tf"], variant="papel" if x.get("paper") else "real", min_score=0, symbol=x["symbol"], dir=x["dir"],
                         score=0, bar_time=int(x["closed"] * 1000 - (x["bars"] + 1) * tfms), R_bruto=x["r_gross"], R_neto=x["r_net"],
                         velas=x["bars"], resultado="cierre"))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="backtest_trades.csv")
    ap.add_argument("--state", default="", help="state.json del bot: analiza las operaciones cerradas (todo es fuera de muestra)")
    ap.add_argument("--tf", default="", help="filtrar temporalidad, ej. 4h")
    ap.add_argument("--score", type=int, default=0, help="filtrar min_score")
    ap.add_argument("--variant", default="", help="filtrar variante (texto exacto)")
    ap.add_argument("--split", default="", help="fecha de corte train/test AAAA-MM-DD (si el CSV no trae split_ms)")
    ap.add_argument("--split-frac", type=float, default=0.6, help="si no hay corte: fraccion inicial del periodo que cuenta como train")
    ap.add_argument("--block-days", type=int, default=7)
    ap.add_argument("--max-open", type=int, default=5)
    ap.add_argument("--risk", type=float, default=0.5, help="% del equity por operacion en la cuenta simulada")
    ap.add_argument("--sims", type=int, default=12)
    ap.add_argument("--min-n", type=int, default=300)
    ap.add_argument("--min-t", type=float, default=2.0)
    ap.add_argument("--top", type=int, default=5)
    a = ap.parse_args()

    df = from_state(a.state) if a.state else pd.read_csv(a.file)
    if a.tf:
        df = df[df["tf"] == a.tf]
    if a.score and "min_score" in df.columns:
        df = df[df["min_score"] == a.score]
    if a.variant:
        df = df[df["variant"] == a.variant]
    if df.empty:
        raise SystemExit("Sin datos con ese filtro.")
    if "variant" not in df.columns:
        df["variant"] = "base"
    if "min_score" not in df.columns:
        df["min_score"] = 0

    keys = sorted(df.groupby(["tf", "variant", "min_score"]).groups, key=lambda k: (ORDER.get(k[0], 9999), k[2], str(k[1])))
    res = {}
    for tf, var, sc in keys:
        g = df[(df["tf"] == tf) & (df["variant"] == var) & (df["min_score"] == sc)]
        if a.state:
            split = g["bar_time"].min()                      # papel: todo es fuera de muestra
        elif a.split:
            split = pd.Timestamp(a.split).value // 10 ** 6
        elif "split_ms" in g.columns and g["split_ms"].notna().any():
            split = int(g["split_ms"].dropna().iloc[0])
        else:
            lo, hi = g["bar_time"].min(), g["bar_time"].max()
            split = lo + a.split_frac * (hi - lo)
        res[f"{tf} {var}"] = analyse(g, tf, var, split, a)

    print(f"\n{'=' * 82}\nRESUMEN: " + " · ".join(f"{k}: {'PASA' if v else 'no pasa'}" for k, v in res.items() if v is not None))
    print("Lectura: lo que cuenta es el TEST. Una ventaja real mantiene el signo en test, en LONG y SHORT, con costes x2, sin las "
          "mejores monedas y en la cuenta con MAX_OPEN. Con muchas configuraciones probadas, alguna pasara por azar: "
          "el filtro definitivo es el p-valor de screener.py (--null 20) y despues el papel con datos nuevos.")


if __name__ == "__main__":
    main()
