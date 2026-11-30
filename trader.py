import json
import logging
import os
import threading
import time

import config
import telegram_bot as tg
from bingx import BingX, BingXError, to_df
from strategy import advance, atr_values, cost_r, new_trade, ratchet, result_r

log = logging.getLogger("trader")


def _px(v):
    if v is None:
        return "—"
    return f"{v:.8g}" if v < 1 else f"{v:,.4f}".rstrip("0").rstrip(".")


class Trader:
    """Gestiona operaciones en modo papel (DRY_RUN) o reales en BingX. Mismo seguimiento en ambos casos."""

    def __init__(self, bx: BingX, params):
        self.bx = bx
        self.p = params
        self.lock = threading.Lock()
        self.state = {"trades": {}, "seen": [], "closed": [], "last_exit_bar": {}}
        self._halt_warned = 0.0
        if os.path.exists(config.STATE_FILE):
            try:
                with open(config.STATE_FILE) as f:
                    self.state.update(json.load(f))
            except Exception as e:  # noqa
                log.warning("No se pudo leer el estado: %s", e)

    # ---------- persistencia ----------
    def save(self):
        try:
            tmp = config.STATE_FILE + ".tmp"
            with open(tmp, "w") as f:
                json.dump(self.state, f)
            os.replace(tmp, config.STATE_FILE)
        except Exception as e:  # noqa
            log.warning("No se pudo guardar el estado: %s", e)

    def seen(self, key):
        return key in self.state["seen"]

    def mark_seen(self, key):
        self.state["seen"].append(key)
        self.state["seen"] = self.state["seen"][-3000:]
        self.save()

    def open_count(self):
        return len(self.state["trades"])

    def has_trade(self, symbol):
        return symbol in self.state["trades"]

    def exited_on_or_after(self, symbol, bar_time):
        """El backtest no reabre en la misma vela en que cierra: aqui igual."""
        return bar_time <= self.state.get("last_exit_bar", {}).get(symbol, 0)

    def halted(self):
        """Solo en REAL: freno de seguridad si las operaciones reales de los ultimos 7 dias suman <= -WEEKLY_LOSS_R."""
        if config.DRY_RUN or config.WEEKLY_LOSS_R <= 0:
            return False
        since = time.time() - 7 * 86400
        r = sum(x["r_net"] for x in self.state["closed"] if not x.get("paper") and x["closed"] >= since)
        if r > -config.WEEKLY_LOSS_R:
            return False
        if time.time() - self._halt_warned > 86400:
            self._halt_warned = time.time()
            tg.send(f"⛔ <b>Freno de seguridad</b>: las operaciones reales de los últimos 7 días suman {r:+.1f}R "
                    f"(límite −{config.WEEKLY_LOSS_R:g}R). No se abren nuevas hasta que salgan de esa ventana.")
        return True

    # ---------- apertura ----------
    def open_trade(self, symbol, tf, sg, bar_time_ms):
        """Devuelve (ok, info_dict_o_mensaje)."""
        tr = new_trade(sg["entry"], sg["sl"], sg["dir"], sg["k_trail"])
        tr.update(symbol=symbol, tf=tf, last_bar=int(bar_time_ms), opened=int(time.time()),
                  paper=bool(config.DRY_RUN), ids={}, qty=0.0, sl_live=sg["sl"], last_close=sg["entry"])
        if config.DRY_RUN:
            with self.lock:
                self.state["trades"][symbol] = tr
                self.save()
            return True, dict(paper=True)

        bx = self.bx
        d = sg["dir"]
        long = d == 1
        entry_side, exit_side = ("BUY", "SELL") if long else ("SELL", "BUY")
        pos_side = "LONG" if long else "SHORT"
        equity, avail = bx.equity()
        risk_usdt = equity * config.RISK_PCT / 100.0
        risk_unit = tr["risk"]
        if risk_unit <= 0:
            return False, "riesgo por unidad = 0"
        px_now = bx.price(symbol)
        slip = (px_now - sg["entry"]) if long else (sg["entry"] - px_now)
        if slip > config.MAX_SLIPPAGE_R * risk_unit:
            return False, f"el precio ya se alejó de la entrada ({_px(px_now)} vs {_px(sg['entry'])})"
        if (long and px_now <= sg["sl"]) or ((not long) and px_now >= sg["sl"]):
            return False, "el precio ya está más allá del stop"
        qty = risk_usdt / risk_unit
        max_qty = (avail * config.LEVERAGE * 0.9) / px_now
        capped = qty > max_qty
        qty = bx.fmt_qty(symbol, min(qty, max_qty))
        mq = bx.min_qty(symbol)
        if qty <= 0 or qty < mq:
            return False, f"cantidad {qty} menor al mínimo {mq} (saldo insuficiente para el riesgo)"

        bx.prepare_symbol(symbol, config.LEVERAGE)
        entry_id = bx.order(symbol, entry_side, pos_side, "MARKET", qty)
        sl_p = bx.fmt_price(symbol, sg["sl"])
        try:
            sl_id = bx.order(symbol, exit_side, pos_side, "STOP_MARKET", qty, sl_p)
        except BingXError as e:
            try:
                bx.order(symbol, exit_side, pos_side, "MARKET", qty)     # sin stop no se queda abierto
            except BingXError:
                pass
            return False, f"no se pudo colocar el stop, posición cerrada: {e}"
        tr.update(qty=qty, ids={"entry": entry_id, "sl": sl_id}, sl_live=sl_p)
        with self.lock:
            self.state["trades"][symbol] = tr
            self.save()
        return True, dict(paper=False, qty=qty, risk_usdt=risk_usdt, equity=equity, notional=qty * px_now,
                          margin=qty * px_now / config.LEVERAGE, capped=capped, ids=tr["ids"])

    # ---------- seguimiento (una vez por cierre de vela de la temporalidad de cada operacion) ----------
    def manage(self, tf):
        for sym, t in list(self.state["trades"].items()):
            if t["tf"] != tf:
                continue
            try:
                self._manage_one(sym, t)
            except BingXError as e:
                log.warning("manage %s: %s", sym, e)
            except Exception as e:  # noqa
                log.exception("manage %s: %s", sym, e)

    def _manage_one(self, sym, t):
        bx = self.bx
        tf_ms = config.TF_SECONDS[t["tf"]] * 1000
        df = to_df(bx.klines(sym, t["tf"], 200), tf_ms)
        if len(df) < self.p.atr_len * 3:
            return
        atr = atr_values(df, self.p.atr_len)
        times, o, h, l, c = (df[k].values for k in ("time", "open", "high", "low", "close"))
        exit_px = None
        old_stop = t["stop"]
        for i in range(len(df)):
            if int(times[i]) <= t["last_bar"]:
                continue
            t["last_bar"] = int(times[i])
            t["last_close"] = float(c[i])
            if t["paper"]:
                exit_px = advance(t, o[i], h[i], l[i], atr[i])
                if exit_px is not None:
                    break
            else:
                t["bars"] += 1
                ratchet(t, h[i], l[i], atr[i])        # en real el stop lo ejecuta el exchange
        with self.lock:
            self.save()
        if t["paper"]:
            if exit_px is not None:
                self._close(sym, t, exit_px, "stop (papel)")
            elif t["stop"] != old_stop:
                tg.send(f"🔁 <b>{sym}</b> {'LONG' if t['dir'] == 1 else 'SHORT'} · {t['tf']} · mueve tu stop a "
                        f"<code>{_px(t['stop'])}</code> ({result_r(t, t['stop']):+.2f}R asegurados)")
            return
        if abs(t["stop"] - t["sl_live"]) >= 0.05 * t["risk"]:
            self._move_stop(sym, t)

    def _move_stop(self, sym, t):
        bx = self.bx
        long = t["dir"] == 1
        exit_side, pos_side = ("SELL", "LONG") if long else ("BUY", "SHORT")
        amt = self._position_amt(sym, t)
        if amt <= 0:
            return
        new_p = bx.fmt_price(sym, t["stop"])
        try:
            new_id = bx.order(sym, exit_side, pos_side, "STOP_MARKET", bx.fmt_qty(sym, amt), new_p)   # primero el nuevo...
        except BingXError as e:
            log.warning("trailing %s: %s", sym, e)
            tg.send(f"⚠️ <b>{sym}</b>: no se pudo mover el stop a {_px(new_p)} ({e}). Se mantiene el anterior {_px(t['sl_live'])}.")
            return
        bx.cancel(sym, t["ids"].get("sl"))                                                      # ...y luego se cancela el viejo
        t["ids"]["sl"] = new_id
        t["sl_live"] = new_p
        with self.lock:
            self.save()
        r_lock = result_r(t, new_p)
        tg.send(f"🔁 <b>{sym}</b> {'LONG' if long else 'SHORT'} · trailing: stop movido a <code>{_px(new_p)}</code> "
                f"({r_lock:+.2f}R asegurados)")

    def _position_amt(self, sym, t):
        side = "LONG" if t["dir"] == 1 else "SHORT"
        amt = 0.0
        for p in self.bx.positions(sym):
            if p.get("symbol") == sym and p.get("positionSide") in (side, "BOTH"):
                amt += abs(float(p.get("positionAmt", 0) or 0))
        return amt

    # ---------- deteccion de cierre en real (cada MONITOR_SECS) ----------
    def monitor(self):
        real = {s: t for s, t in self.state["trades"].items() if not t["paper"]}
        if not real:
            return
        try:
            pos = self.bx.positions()
        except BingXError as e:
            log.warning("positions: %s", e)
            return
        for sym, t in real.items():
            if time.time() - t["opened"] < 90:          # margen para que la posicion aparezca
                continue
            side = "LONG" if t["dir"] == 1 else "SHORT"
            amt = sum(abs(float(p.get("positionAmt", 0) or 0)) for p in pos
                      if p.get("symbol") == sym and p.get("positionSide") in (side, "BOTH"))
            if amt > 0:
                continue
            exit_px, how = t["stop"], "cierre (stop/manual)"
            try:
                o = self.bx.get_order(sym, t["ids"].get("sl")) if t["ids"].get("sl") else {}
                if str(o.get("status", "")).upper() == "FILLED":
                    ap = float(o.get("avgPrice") or 0)
                    exit_px, how = (ap if ap > 0 else t["sl_live"]), "stop ejecutado"
            except BingXError:
                pass
            self.bx.cancel_all(sym)
            self._close(sym, t, exit_px, how)

    # ---------- cierre y estadisticas ----------
    def _close(self, sym, t, exit_px, how):
        gross = result_r(t, exit_px)
        net = gross - cost_r(t["entry"], t["stop0"], config.FEE_PCT, config.SLIP_PCT)
        rec = dict(symbol=sym, tf=t["tf"], dir=t["dir"], entry=t["entry"], exit=exit_px, r_gross=round(gross, 3),
                   r_net=round(net, 3), bars=t["bars"], paper=t["paper"], closed=int(time.time()))
        with self.lock:
            self.state["trades"].pop(sym, None)
            self.state.setdefault("last_exit_bar", {})[sym] = int(t.get("last_bar", 0))
            self.state["closed"].append(rec)
            self.state["closed"] = self.state["closed"][-20000:]
            self.save()
        icon = "🏆" if net > 0.3 else "✅" if net > 0 else "❌"
        tg.send(f"{icon} <b>{sym}</b> {'LONG' if t['dir'] == 1 else 'SHORT'} · {t['tf']} cerrada ({how}{' · PAPEL' if t['paper'] else ''})\n"
                f"Entrada {_px(t['entry'])} → salida {_px(exit_px)} · {t['bars']} velas\n"
                f"Resultado: <b>{net:+.2f}R</b> neto ({gross:+.2f}R bruto)\n\n{self.stats_text()}")

    def stats_text(self):
        cl = self.state["closed"]
        if not cl:
            return "📊 Sin operaciones cerradas todavía."
        rs = [x["r_net"] for x in cl]
        n = len(rs)
        gp = sum(x for x in rs if x > 0)
        gl = -sum(x for x in rs if x < 0)
        pf = f"{gp / gl:.2f}" if gl > 0 else "∞"
        last = rs[-20:]
        return (f"📊 Acumulado: {n} operaciones · win {100 * sum(1 for x in rs if x > 0) / n:.0f}% · "
                f"R neto medio {sum(rs) / n:+.2f} · total {sum(rs):+.1f}R · PF {pf}\n"
                f"Últimas {len(last)}: {sum(last):+.1f}R")

    def open_text(self):
        if not self.state["trades"]:
            return "Sin posiciones abiertas."
        lines = []
        for sym, t in self.state["trades"].items():
            unreal = result_r(t, t.get("last_close", t["entry"]))
            lines.append(f"{'▲' if t['dir'] == 1 else '▼'} <b>{sym}</b> {t['tf']}{' (papel)' if t['paper'] else ''} · "
                         f"entrada {_px(t['entry'])} · stop <code>{_px(t['stop'])}</code> · {unreal:+.2f}R · {t['bars']} velas")
        return "\n".join(lines)
