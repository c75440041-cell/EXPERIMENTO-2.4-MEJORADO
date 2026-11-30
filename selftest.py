"""
Prueba del propio buscador con datos SINTETICOS (no necesita red ni claves):

  python selftest.py

  1) RUIDO     : precios sin direccion predecible (con volatilidad variable)  -> el screener NO debe encontrar ventaja.
  2) MOMENTUM  : mismos precios pero con autocorrelacion positiva FUERTE inyectada -> el screener SI debe detectarla.

Nota de potencia: con autocorrelacion debil (phi=0.10, ~+0.05 R por operacion) el metodo NO la distingue del azar con 16 monedas y
~600 dias; solo se detectan ventajas de ~0.1 R/operacion o mas. Es una limitacion real de cualquier test con esta cantidad de datos.

Si (1) da "hay indicio", el metodo tiene falsos positivos; si (2) da "SIN evidencia", el metodo es ciego (poca potencia).
Con datos reales las dos preguntas importan: no engañarte con azar y no descartar algo real.
"""
import contextlib
import io
import tempfile
import time

import numpy as np

import screener


class FakeBingX:
    def __init__(self, n_sym, bars, phi, seed):
        self.n_sym, self.bars, self.phi = n_sym, bars, phi
        self.rng = np.random.default_rng(seed)

    def contracts(self):
        return [{"symbol": f"S{i:02d}-USDT", "status": 1} for i in range(self.n_sym)]

    def tickers(self):
        return [{"symbol": f"S{i:02d}-USDT", "quoteVolume": 1e9} for i in range(self.n_sym)]

    def klines_hist(self, symbol, interval, total):
        rng, n, tf = self.rng, self.bars, 4 * 3600 * 1000
        lv = np.zeros(n)
        for i in range(1, n):
            lv[i] = 0.97 * lv[i - 1] + 0.15 * rng.standard_normal()
        sig = 0.012 * np.exp(lv)
        r = np.zeros(n)
        for i in range(1, n):
            r[i] = self.phi * r[i - 1] + sig[i] * rng.standard_normal()
        o = np.empty(n); c = np.empty(n)
        px = 100.0
        for i in range(n):
            o[i] = px
            c[i] = px * np.exp(r[i])
            px = c[i]
        h = np.maximum(o, c) * np.exp(np.abs(rng.standard_normal(n)) * 0.4 * sig)
        l = np.minimum(o, c) * np.exp(-np.abs(rng.standard_normal(n)) * 0.4 * sig)
        v = np.exp(rng.standard_normal(n) + 0.5 * np.abs(r) / sig)
        t0 = int(time.time() * 1000) - (n + 2) * tf
        t0 -= t0 % tf
        return [dict(time=t0 + i * tf, open=o[i], high=h[i], low=l[i], close=c[i], volume=v[i]) for i in range(n)]


def scenario(name, phi, args):
    bx = FakeBingX(args.symbols, args.bars, phi, seed=7)
    tmp = tempfile.mkdtemp()
    buf = io.StringIO()
    t0 = time.time()
    with contextlib.redirect_stdout(buf):
        screener.main(["--tfs", "4h", "--symbols", str(args.symbols), "--days", str(args.bars // 6 - 60),
                       "--null", str(args.null), "--jobs", str(args.jobs), "--min-n-train", "60", "--min-n-test", "40",
                       "--cache", tmp, "--out", f"{tmp}/r.csv", "--trades", f"{tmp}/t.csv"], bx=bx)
    out = buf.getvalue()
    keys = ("Supervivientes", "LA ELEGIDA", "elegida por train", "VEREDICTO")
    print(f"\n--- {name} (phi={phi}) · {time.time() - t0:.0f}s ---")
    for ln in out.splitlines():
        if any(k in ln for k in keys):
            print(" ", ln.strip())
    return "hay indicio" in out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", type=int, default=16)
    ap.add_argument("--bars", type=int, default=3600)
    ap.add_argument("--null", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    fp = scenario("RUIDO (no debe encontrar nada)", 0.0, a)
    tp = scenario("MOMENTUM fuerte inyectado (debe detectarlo)", 0.25, a)
    print("\nRESULTADO:", "falso positivo con ruido" if fp else "ruido: sin falsos positivos ✔",
          "·", "momentum detectado ✔" if tp else "momentum NO detectado (poca potencia)")


if __name__ == "__main__":
    main()
