"""
trader.py — gestiona las operaciones en modo papel (DRY_RUN) o reales en BingX, con el mismo seguimiento.

v2 (que cambia y por que):
  * Si el stop inicial no se puede colocar, la posicion queda REGISTRADA y se cierra de inmediato. Antes quedaba
    abierta, sin stop y sin vigilancia, y el mensaje decia «posición cerrada».
  * Una orden sin respuesta no se reenvia (BingXAmbiguous): se mira la posicion real y se decide con eso.
  * Al arrancar (reconcile) se compara lo registrado con BingX: una posicion desconocida no se duplica.
  * En cada monitorizacion se comprueba que el stop sigue vivo y se avisa si el precio se acerca al stop (PROX_R).
  * Los errores operativos se guardan; demasiados en 24 h paran las entradas durante FREEZE_HOURS.
  * Tiempo maximo (MAX_BARS) como en backtest.py, tambien en real.
  * Cada salida registra su tipo (stop inicial, trailing, hueco, tiempo, emergencia) y su MFE/MAE.
"""
import html
import json
import logging
import os
import threading
import time

import config
import telegram_bot as tg
from bingx import BingX, BingXAmbiguous, BingXError, to_df
from strategy import advance, atr_values, cost_r, new_trade, ratchet, result_r, stop_hit

log = logging.getLogger("trader")

OPS_KINDS = {"orden", "stop", "estado", "reconciliacion"}   # errores operativos: cuentan para el freno


def _px(v):
    if v is None:
        return "—"
    return f"{v:.8g}" if v < 1 else f"{v:,.4f}".rstrip("0").rstrip(".")


def _esc(s):
    return html.escape(str(s), quote=False)


class Trader:
    """Gestiona operaciones en modo papel (DRY_RUN) o reales en BingX. Mismo seguimiento en ambos casos."""

    def __init__(self, bx: BingX, params):
        self.bx = bx
        self.p = params
        self.lock = threading.RLock()
        self.state = {"trades": {}, "seen": [], "closed": [], "last_exit_bar": {}, "errors": [], "freeze_until": 0}
        self.orphans = set()          # posiciones de BingX que el bot no registro: no se gestionan ni se abren de nuevo
        self._halt_warned = 0.0
        self._alerted = {}
        if os.path.exists(config.STATE_FILE):
            try:
                with open(config.STATE_FILE) as f:
                    self.state.update(json.load(f))
            except Exception as e:  # noqa
                log.error("No se pudo leer el estado: %s", e)
                tg.send(f"⚠️ No se pudo leer el estado ({_esc(e)}). El bot arranca sin operaciones registradas: "
                        "revisa BingX antes de seguir.")

    # ---------- persistencia ----------
    def save(self):
        try:
            tmp = config.STATE_FILE + ".tmp"
            with open(tmp, "w") as f:
                json.dump(self.state, f)
            os.replace(tmp, config.STATE_FILE)
        except Exception as e:  # noqa
            log.error("No se pudo guardar el estado: %s", e)
            self._alert("save", f"⛔ No se puede guardar el estado ({_esc(e)}). Si el bot se reinicia ahora no sabra "
                                "de las posiciones abiertas. Revisa el disco o el Volume.", every=600)

    def seen(self, key):
        return key in self.state["seen"]

    def mark_seen(self, key):
        with self.lock:                       # antes se guardaba sin bloqueo: podia fallar en silencio con otro hilo
            self.state["seen"].append(key)
            self.state["seen"] = self.state["seen"][-3000:]
            self.save()

    def open_count(self):
        return len(self.state["trades"]) + len(self.orphans)

    def has_trade(self, symbol):
        return symbol in self.state["trades"] or symbol in self.orphans

    def exited_on_or_after(self, symbol, bar_time):
        """El backtest no reabre en la misma vela en que cierra: aqui igual."""
        return bar_time <= self.state.get("last_exit_bar", {}).get(symbol, 0)

    def frozen(self):
        """Freno operativo: tras varios errores operativos en 24 h no se abren operaciones durante FREEZE_HOURS."""
        return time.time() < self.state.get("freeze_until", 0)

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

    # ---------- avisos y errores ----------
    def _alert(self, key, text, every=900):
        """Telegram sin repetir el mismo aviso mas de una vez cada `every` segundos."""
        now = time.time()
        if now - self._alerted.get(key, 0) < every:
            return
        self._alerted[key] = now
        log.warning(text)
        tg.send(text)

    def _err(self, kind, sym, msg, quiet=False):
        """Guarda un error operativo. Si hay demasiados en 24 h, para las entradas durante FREEZE_HOURS."""
        now = time.time()
        with self.lock:
            self.state["errors"].append({"t": int(now), "kind": kind, "sym": sym or "", "msg": str(msg)[:300]})
            self.state["errors"] = self.state["errors"][-500:]
            recent = [e for e in self.state["errors"] if e["kind"] in OPS_KINDS and e["t"] >= now - 86400]
            freeze = len(recent) >= config.FREEZE_ERRORS and now >= self.state.get("freeze_until", 0)
            if freeze:
                self.state["freeze_until"] = now + config.FREEZE_HOURS * 3600
            self.save()
        log.error("[%s] %s %s", kind, sym, msg)
        if not quiet:
            self._alert(f"err|{kind}|{sym}", f"❌ Error operativo ({kind}) {_esc(sym or '')}: "
                                             f"{_esc(str(msg)[:250])}", every=300)
        if freeze:
            tg.send(f"⛔ <b>Freno operativo</b>: {len(recent)} errores operativos en 24 h. No se abren operaciones "
                    f"nuevas durante {config.FREEZE_HOURS:g} h. Revisa BingX y el registro de errores.")

    # ---------- arranque: lo registrado frente a BingX ----------
    def reconcile(self):
        """Al arrancar en REAL: compara lo que hay en BingX con lo que recuerda el bot."""
        if config.DRY_RUN:
            return
        if config.STATE_FILE == "state.json":
            tg.send("⚠️ STATE_FILE es «state.json» (relativo). En Railway se borra en cada despliegue: "
                    "usa un Volume y STATE_FILE=/data/state.json.")
        try:
            pos = self.bx.positions()
        except BingXError as e:
            self._err("reconciliacion", None, f"no se pudieron leer las posiciones al arrancar: {e}")
            return
        held = {}
        for p in pos:
            amt = abs(float(p.get("positionAmt", 0) or 0))
            if amt > 0:
                held.setdefault(p.get("symbol"), []).append(f"{p.get('positionSide', 'BOTH')} {amt:g}")
        for sym, lst in held.items():
            if sym not in self.state["trades"]:
                self.orphans.add(sym)
                self._err("reconciliacion", sym, f"hay posicion en BingX que el bot no registro ({', '.join(lst)}). "
                                                 f"No la gestiono y no abrire otra en {sym}.")
        for sym, t in self.state["trades"].items():
            if not t["paper"] and sym not in held:
                log.warning("%s figura abierta en el estado pero no hay posicion en BingX: se cerrara en el registro", sym)

    # ---------- apertura ----------
    def open_trade(self, symbol, tf, sg, bar_time_ms):
        """Devuelve (ok, info_dict_o_mensaje)."""
        tr = new_trade(sg["entry"], sg["sl"], sg["dir"], sg["k_trail"])
        tr.update(symbol=symbol, tf=tf, last_bar=int(bar_time_ms), opened=int(time.time()),
                  paper=bool(config.DRY_RUN), ids={}, qty=0.0, sl_live=sg["sl"], last_close=sg["entry"],
                  mfe=0.0, mae=0.0)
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
        try:
            before = self._amt_side(symbol, long)
        except BingXError as e:
            return False, f"no se pudo leer la posición antes de entrar: {e}"
        try:
            entry_id = bx.order(symbol, entry_side, pos_side, "MARKET", qty)
        except BingXAmbiguous as e:
            # Sin respuesta: la orden pudo entrar. No se reenvia; se mira la posicion real.
            after = self._amt_side_retry(symbol, long)
            if after is None:
                self._err("estado", symbol, f"orden de entrada sin respuesta y posicion no verificable: {e}")
                with self.lock:
                    self.state["freeze_until"] = max(self.state.get("freeze_until", 0), time.time() + 3600)
                    self.save()
                return False, "estado incierto: no se sabe si la orden entró. Revisa BingX antes de seguir."
            filled = after - before
            if filled <= 1e-12:
                return False, f"la orden no llegó a ejecutarse ({e})"
            qty, entry_id = bx.fmt_qty(symbol, filled), "sin-respuesta"
        except BingXError as e:
            return False, f"orden de entrada rechazada: {e}"

        sl_p = bx.fmt_price(symbol, sg["sl"])
        tr.update(qty=qty, ids={"entry": entry_id}, sl_live=None)
        try:
            sl_id = bx.order(symbol, exit_side, pos_side, "STOP_MARKET", qty, sl_p)
        except BingXError as e:
            # Hay posicion sin stop: se registra para vigilarla y se cierra ya.
            with self.lock:
                self.state["trades"][symbol] = tr
                self.save()
            self._err("stop", symbol, f"no se pudo colocar el stop inicial: {e}")
            res = self._market_close(symbol, tr, "sin stop")
            if res == "closed":
                return False, f"no se pudo colocar el stop ({e}); la posición se cerró de inmediato"
            if res == "none":
                return False, f"no se pudo colocar el stop ({e}); no había posición que cerrar"
            return False, (f"no se pudo colocar el stop ({e}) y el cierre de emergencia falló: la posición sigue "
                           f"abierta y el bot la reintentará cada {config.MONITOR_SECS} s")
        tr.update(qty=qty, ids={"entry": entry_id, "sl": sl_id}, sl_live=sl_p)
        with self.lock:
            self.state["trades"][symbol] = tr
            self.save()
        return True, dict(paper=False, qty=qty, risk_usdt=risk_usdt, equity=equity, notional=qty * px_now,
                          margin=qty * px_now / config.LEVERAGE, capped=capped, ids=tr["ids"])

    # ---------- posicion y cierres ----------
    def _amt_side(self, sym, long):
        side = "LONG" if long else "SHORT"
        amt = 0.0
        for p in self.bx.positions(sym):
            if p.get("symbol") == sym and p.get("positionSide") in (side, "BOTH"):
                amt += abs(float(p.get("positionAmt", 0) or 0))
        return amt

    def _amt_side_retry(self, sym, long, tries=3):
        for _ in range(tries):
            try:
                return self._amt_side(sym, long)
            except BingXError:
                time.sleep(2)
        return None

    def _position_amt(self, sym, t):
        return self._amt_side(sym, t["dir"] == 1)

    def _market_close(self, sym, t, why):
        """Cierra a mercado lo que haya abierto (antes cancela las ordenes del simbolo). -> 'closed' | 'none' | 'failed'."""
        bx = self.bx
        long = t["dir"] == 1
        exit_side, pos_side = ("SELL", "LONG") if long else ("BUY", "SHORT")
        try:
            bx.cancel_all(sym)
            amt = self._amt_side(sym, long)
            if amt <= 0:
                with self.lock:
                    self.state["trades"].pop(sym, None)
                    self.save()
                return "none"
            bx.order(sym, exit_side, pos_side, "MARKET", bx.fmt_qty(sym, amt))
        except BingXError as e:
            with self.lock:
                t["needs_close"] = True
                self.state["trades"][sym] = t
                self.save()
            self._err("estado", sym, f"cierre de emergencia ({why}) fallido: {e}")
            return "failed"
        try:
            px = bx.price(sym)
        except BingXError:
            px = t.get("last_close", t["entry"])
        t["needs_close"] = False
        self._close(sym, t, px, f"cierre de emergencia ({why})")
        return "closed"

    # ---------- seguimiento (una vez por cierre de vela de la temporalidad de cada operacion) ----------
    def manage(self, tf):
        with self.lock:
            items = list(self.state["trades"].items())
        for sym, t in items:
            if t["tf"] != tf or t.get("needs_close"):
                continue
            try:
                self._manage_one(sym, t)
            except BingXError as e:
                log.warning("manage %s: %s", sym, e)
            except Exception as e:  # noqa
                log.exception("manage %s: %s", sym, e)

    @staticmethod
    def _extremes(t, h, l):
        """Maximo y minimo a favor/en contra desde la entrada, en R (para diagnostico, no cambia ninguna regla)."""
        risk, e = t["risk"], t["entry"]
        if t["dir"] == 1:
            t["mfe"] = max(t.get("mfe", 0.0), (h - e) / risk)
            t["mae"] = min(t.get("mae", 0.0), (l - e) / risk)
        else:
            t["mfe"] = max(t.get("mfe", 0.0), (e - l) / risk)
            t["mae"] = min(t.get("mae", 0.0), (e - h) / risk)

    def _manage_one(self, sym, t):
        bx = self.bx
        tf_ms = config.TF_SECONDS[t["tf"]] * 1000
        df = to_df(bx.klines(sym, t["tf"], 200), tf_ms)
        if len(df) < self.p.atr_len * 3:
            return
        atr = atr_values(df, self.p.atr_len)
        times, o, h, l, c = (df[k].values for k in ("time", "open", "high", "low", "close"))
        exit_px, time_exit = None, False
        old_stop = t["stop"]
        for i in range(len(df)):
            if int(times[i]) <= t["last_bar"]:
                continue
            t["last_bar"] = int(times[i])
            t["last_close"] = float(c[i])
            if t["paper"]:
                if stop_hit(t, o[i], h[i], l[i]) is None:
                    self._extremes(t, h[i], l[i])
                exit_px = advance(t, o[i], h[i], l[i], atr[i])
                if exit_px is not None:
                    break
            else:
                hit = (t["dir"] == 1 and l[i] <= t["stop"]) or (t["dir"] == -1 and h[i] >= t["stop"])
                if not hit:                                   # en real el stop lo ejecuta el exchange
                    self._extremes(t, h[i], l[i])
                    ratchet(t, h[i], l[i], atr[i])
                t["bars"] += 1
            if config.MAX_BARS and t["bars"] >= config.MAX_BARS:
                time_exit = True
                if t["paper"]:
                    exit_px = float(c[i])
                break
        with self.lock:
            self.save()
        if time_exit:
            if t["paper"]:
                self._close(sym, t, exit_px, "tiempo máximo (papel)")
            else:
                self._market_close(sym, t, "tiempo máximo")
            return
        if t["paper"]:
            if exit_px is not None:
                self._close(sym, t, exit_px, "stop (papel)")
            elif t["stop"] != old_stop:
                tg.send(f"🔁 <b>{sym}</b> {'LONG' if t['dir'] == 1 else 'SHORT'} · {t['tf']} · mueve tu stop a "
                        f"<code>{_px(t['stop'])}</code> ({result_r(t, t['stop']):+.2f}R asegurados)")
            return
        if t.get("sl_live") is not None and abs(t["stop"] - t["sl_live"]) >= 0.05 * t["risk"]:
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
            self._err("stop", sym, f"no se pudo mover el stop a {_px(new_p)}: {e}", quiet=True)
            tg.send(f"⚠️ <b>{sym}</b>: no se pudo mover el stop a {_px(new_p)} ({_esc(e)}). "
                    f"Se mantiene el anterior {_px(t['sl_live'])}.")
            return
        bx.cancel(sym, t["ids"].get("sl"))                                                      # ...y luego se cancela el viejo
        t["ids"]["sl"] = new_id
        t["sl_live"] = new_p
        with self.lock:
            self.save()
        r_lock = result_r(t, new_p)
        tg.send(f"🔁 <b>{sym}</b> {'LONG' if long else 'SHORT'} · trailing: stop movido a <code>{_px(new_p)}</code> "
                f"({r_lock:+.2f}R asegurados)")

    def _check_stop(self, sym, t):
        """Comprueba que el stop de BingX sigue vivo. Si ha desaparecido (cancelado a mano o por error), se vuelve a poner."""
        sl = t["ids"].get("sl")
        if not sl:
            return
        try:
            o = self.bx.get_order(sym, sl)
        except BingXError as e:
            log.warning("get_order %s: %s", sym, e)
            return
        status = str(o.get("status", "")).upper()
        if status in ("CANCELED", "CANCELLED", "EXPIRED", "REJECTED"):
            self._err("stop", sym, f"el stop de BingX ha desaparecido ({status}); se vuelve a poner")
            self._replace_stop(sym, t)

    def _replace_stop(self, sym, t):
        bx = self.bx
        long = t["dir"] == 1
        exit_side, pos_side = ("SELL", "LONG") if long else ("BUY", "SHORT")
        amt = self._amt_side(sym, long)
        if amt <= 0:
            return
        new_p = bx.fmt_price(sym, t["stop"])
        try:
            t["ids"]["sl"] = bx.order(sym, exit_side, pos_side, "STOP_MARKET", bx.fmt_qty(sym, amt), new_p)
            t["sl_live"] = new_p
            with self.lock:
                self.save()
            tg.send(f"🔁 <b>{sym}</b>: stop restaurado en <code>{_px(new_p)}</code>.")
        except BingXError as e:
            self._err("stop", sym, f"no se pudo restaurar el stop: {e}")
            self._market_close(sym, t, "sin stop")       # posicion sin proteccion: se cierra

    def _watch(self, sym, t):
        """Avisa si el precio se acerca al stop (a menos de PROX_R) o lo cruza. No cierra nada."""
        if config.PROX_R <= 0:
            return
        try:
            px = self.bx.price(sym)
        except BingXError:
            return
        t["last_close"] = px
        dist = t["dir"] * (px - t["stop"]) / t["risk"]          # R que faltan hasta el stop (<= 0: cruzado)
        arrow = "▲" if t["dir"] == 1 else "▼"
        mode = "PAPEL" if t["paper"] else "REAL"
        if dist <= 0:
            note = ("En papel la salida se registra al cierre de la vela, con precio = stop." if t["paper"]
                    else "El stop de BingX debería ejecutarse ya; si no, revisa la posición.")
            self._alert(f"hit|{sym}|{t['stop']}", f"🚨 {arrow} {sym} ({mode}): precio {_px(px)} cruzó el stop "
                        f"{_px(t['stop'])}. {note}", every=3600)
        elif dist <= config.PROX_R:
            self._alert(f"near|{sym}|{t['stop']}", f"⚠️ {arrow} {sym} ({mode}): a {dist:.2f}R del stop "
                        f"{_px(t['stop'])} · precio {_px(px)}", every=3600)

    def monitor(self):
        """Cada MONITOR_SECS: cierres en real, cierres pendientes, stop vivo y avisos de proximidad (real y papel)."""
        with self.lock:
            items = list(self.state["trades"].items())
        if not items:
            return
        pos = None
        if any(not t["paper"] for _, t in items):
            try:
                pos = self.bx.positions()
            except BingXError as e:
                log.warning("positions: %s", e)
        for sym, t in items:
            try:
                if t["paper"]:
                    self._watch(sym, t)
                    continue
                if pos is None:
                    continue
                if t.get("needs_close"):
                    self._market_close(sym, t, "reintento")
                    continue
                if time.time() - t["opened"] < 90:          # margen para que la posicion aparezca
                    continue
                side = "LONG" if t["dir"] == 1 else "SHORT"
                amt = sum(abs(float(p.get("positionAmt", 0) or 0)) for p in pos
                          if p.get("symbol") == sym and p.get("positionSide") in (side, "BOTH"))
                if amt > 0:
                    self._check_stop(sym, t)
                    self._watch(sym, t)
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
            except Exception as e:  # noqa
                log.exception("monitor %s: %s", sym, e)

    @staticmethod
    def _exit_kind(t, exit_px, how):
        if "tiempo" in how:
            return "tiempo"
        if "emergencia" in how:
            return "emergencia"
        gap = (t["dir"] == 1 and exit_px < t["stop"]) or (t["dir"] == -1 and exit_px > t["stop"])
        if gap:
            return "hueco"
        return "stop_inicial" if t["stop"] == t["stop0"] else "trailing"

    # ---------- cierre y estadisticas ----------
    def _close(self, sym, t, exit_px, how):
        gross = result_r(t, exit_px)
        net = gross - cost_r(t["entry"], t["stop0"], config.FEE_PCT, config.SLIP_PCT)
        kind = self._exit_kind(t, exit_px, how)
        rec = dict(symbol=sym, tf=t["tf"], dir=t["dir"], entry=t["entry"], exit=exit_px, r_gross=round(gross, 3),
                   r_net=round(net, 3), bars=t["bars"], paper=t["paper"], closed=int(time.time()),
                   kind=kind, mfe=round(t.get("mfe", 0.0), 3), mae=round(t.get("mae", 0.0), 3))
        with self.lock:
            self.state["trades"].pop(sym, None)
            self.state.setdefault("last_exit_bar", {})[sym] = int(t.get("last_bar", 0))
            self.state["closed"].append(rec)
            self.state["closed"] = self.state["closed"][-20000:]
            self.save()
        icon = "🏆" if net > 0.3 else "✅" if net > 0 else "❌"
        tg.send(f"{icon} <b>{sym}</b> {'LONG' if t['dir'] == 1 else 'SHORT'} · {t['tf']} cerrada ({_esc(how)}"
                f"{' · PAPEL' if t['paper'] else ''}) · salida: {kind}\n"
                f"Entrada {_px(t['entry'])} → salida {_px(exit_px)} · {t['bars']} velas · "
                f"máximo a favor {rec['mfe']:+.2f}R\n"
                f"Resultado: <b>{net:+.2f}R</b> neto ({gross:+.2f}R bruto)\n\n{self.stats_text()}")

    def stats_text(self):
        cl = self.state["closed"]
        errs = sum(1 for e in self.state["errors"] if e["t"] >= time.time() - 7 * 86400)
        tail = f"\n⚙️ Errores operativos (7 días): {errs}" + ("  ⛔ FRENO OPERATIVO ACTIVO" if self.frozen() else "")
        if not cl:
            return "📊 Sin operaciones cerradas todavía." + tail
        rs = [x["r_net"] for x in cl]
        n = len(rs)
        gp = sum(x for x in rs if x > 0)
        gl = -sum(x for x in rs if x < 0)
        pf = f"{gp / gl:.2f}" if gl > 0 else "∞"
        last = rs[-20:]
        return (f"📊 Acumulado: {n} operaciones · win {100 * sum(1 for x in rs if x > 0) / n:.0f}% · "
                f"R neto medio {sum(rs) / n:+.2f} · total {sum(rs):+.1f}R · PF {pf}\n"
                f"Últimas {len(last)}: {sum(last):+.1f}R" + tail)

    def open_text(self):
        lines = []
        for sym, t in self.state["trades"].items():
            unreal = result_r(t, t.get("last_close", t["entry"]))
            lines.append(f"{'▲' if t['dir'] == 1 else '▼'} <b>{sym}</b> {t['tf']}{' (papel)' if t['paper'] else ''} · "
                         f"entrada {_px(t['entry'])} · stop <code>{_px(t['stop'])}</code> · {unreal:+.2f}R · "
                         f"{t['bars']} velas" + (" · ⚠️ SIN STOP, cerrando" if t.get("needs_close") else ""))
        for sym in sorted(self.orphans):
            lines.append(f"⚠️ <b>{sym}</b>: posición de BingX no registrada por el bot")
        return "\n".join(lines) if lines else "Sin posiciones abiertas."
