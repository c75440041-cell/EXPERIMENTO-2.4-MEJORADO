"""
Seguimiento de tendencia: ruptura Donchian + filtro EMA + stop inicial y trailing por ATR.

  Entrada (al cierre de la vela):
    LARGO : cierre > maximo de las N velas anteriores  y  cierre > EMA(ema_len)
    CORTO : cierre < minimo de las N velas anteriores  y  cierre < EMA(ema_len)
  Stop inicial: K_STOP x ATR contra la entrada.
  Salida: SOLO por stop. Cada cierre de vela el stop sube (largo) / baja (corto) hasta
          extremo_desde_entrada -/+ K_TRAIL x ATR; nunca retrocede. No hay objetivo fijo.

Pocos parametros a proposito (cada parametro extra es una ocasion de sobreajustar).
advance()/stop_hit()/ratchet() las comparten el backtest, el modo papel y el bot real, asi que
las tres cosas siguen exactamente la misma regla.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

import indicators as ind


@dataclass
class Params:
    name: str = "momentum"      # momentum | donchian
    lookback: int = 48          # momentum
    thr: float = 3.0            # momentum
    n_break: int = 20
    ema_len: int = 100
    atr_len: int = 14
    k_stop: float = 3.0
    k_trail: float = 3.0

    @property
    def warmup(self):
        if self.name == "momentum":
            return max(self.lookback + self.atr_len * 3, 250)
        return max(self.n_break + 1, self.ema_len * 2, self.atr_len * 3)


def cost_r(entry, sl, fee_pct, slip_pct):
    """Coste ida y vuelta (comision + deslizamiento, ambos lados) en R."""
    risk = abs(entry - sl)
    if risk <= 0:
        return float("inf")
    return 2.0 * (fee_pct + slip_pct) / 100.0 * entry / risk


def atr_values(df, n):
    return ind.atr(pd.Series(df["high"].values), pd.Series(df["low"].values), pd.Series(df["close"].values), n).values


def run_momentum(df, p):
    """Momentum: primer cierre con |cambio en `lookback` velas| > thr x ATR. LONG si sube, SHORT si baja.
    Misma salida (stop inicial k_stop x ATR + trailing) que la tendencia. `brk` = fuerza en ATR."""
    c = df["close"].values
    n = len(df)
    atr = atr_values(df, p.atr_len)
    ret = (pd.Series(c) - pd.Series(c).shift(p.lookback)).values / np.where(atr > 0, atr, np.nan)
    signals = []
    for i in range(max(p.warmup, p.lookback + 1), n):
        a, r1, r0 = atr[i], ret[i], ret[i - 1]
        if np.isnan(a) or a <= 0 or np.isnan(r1):
            continue
        if r1 > p.thr and not r0 > p.thr:
            d = 1
        elif r1 < -p.thr and not r0 < -p.thr:
            d = -1
        else:
            continue
        sl = c[i] - d * p.k_stop * a
        signals.append(dict(dir=d, entry=float(c[i]), sl=float(sl), atr=float(a), brk=float(abs(r1)),
                            bar=i, k_trail=p.k_trail, ema=float("nan")))
    return dict(signals=signals, n=n, close=float(c[-1]), atr=atr, atr_last=float(atr[-1]) if n else float("nan"))


def run_trend(df, p):
    """Devuelve dict(signals=[...], n=..., close=...). Solo velas cerradas; no mira al futuro."""
    if p.name == "momentum":
        return run_momentum(df, p)
    h, l, c = df["high"].values, df["low"].values, df["close"].values
    n = len(df)
    sc = pd.Series(c)
    atr = atr_values(df, p.atr_len)
    ema = sc.ewm(span=p.ema_len, adjust=False).mean().values
    hh = pd.Series(h).rolling(p.n_break).max().shift(1).values
    ll = pd.Series(l).rolling(p.n_break).min().shift(1).values
    signals = []
    for i in range(p.warmup, n):
        a = atr[i]
        if np.isnan(a) or a <= 0 or np.isnan(hh[i]) or np.isnan(ll[i]):
            continue
        if c[i] > hh[i] and c[i] > ema[i]:
            d, brk = 1, (c[i] - hh[i]) / a
        elif c[i] < ll[i] and c[i] < ema[i]:
            d, brk = -1, (ll[i] - c[i]) / a
        else:
            continue
        sl = c[i] - d * p.k_stop * a
        signals.append(dict(dir=d, entry=float(c[i]), sl=float(sl), atr=float(a), brk=float(brk),
                            bar=i, k_trail=p.k_trail, ema=float(ema[i])))
    return dict(signals=signals, n=n, close=float(c[-1]), atr=atr, atr_last=float(atr[-1]) if n else float("nan"))


# ---------------------------------------------------------------- gestion de la operacion (una sola regla para todo)
def new_trade(entry, sl, d, k_trail):
    return dict(dir=d, entry=entry, risk=abs(entry - sl), stop=sl, stop0=sl, ext=entry,
                k=k_trail, bars=0, moved=False)


def stop_hit(tr, o, h, l):
    """Precio de salida si esta vela toca el stop vigente (el fijado al cierre de la vela anterior), si no None.
    Con hueco (apertura mas alla del stop) se sale a la apertura."""
    if tr["dir"] == 1:
        return min(tr["stop"], o) if l <= tr["stop"] else None
    return max(tr["stop"], o) if h >= tr["stop"] else None


def ratchet(tr, h, l, a):
    """Actualiza el extremo y sube/baja el stop con los datos de una vela CERRADA. Solo a favor."""
    old = tr["stop"]
    if tr["dir"] == 1:
        tr["ext"] = max(tr["ext"], h)
        tr["stop"] = max(tr["stop"], tr["ext"] - tr["k"] * a)
    else:
        tr["ext"] = min(tr["ext"], l)
        tr["stop"] = min(tr["stop"], tr["ext"] + tr["k"] * a)
    if tr["stop"] != old:
        tr["moved"] = True


def advance(tr, o, h, l, a):
    """Procesa UNA vela cerrada posterior a la entrada. Devuelve el precio de salida o None."""
    px = stop_hit(tr, o, h, l)
    tr["bars"] += 1
    if px is None:
        ratchet(tr, h, l, a)
    return px


def result_r(tr, exit_px):
    return tr["dir"] * (exit_px - tr["entry"]) / tr["risk"] if tr["risk"] > 0 else 0.0
