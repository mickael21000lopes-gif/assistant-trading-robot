"""
Serveur "Mes Robots" : affiche sur ton téléphone les trades de tes 3 robots.

A lancer sur le PC Windows où tournent MetaTrader 5 et les robots :

    python serveur_mobile.py            (données réelles)
    python serveur_mobile.py --demo     (fausses données, pour essayer l'appli)

Puis, sur le téléphone (connecté au même Wi-Fi), ouvrir l'adresse affichée
dans la console, par ex. http://192.168.1.20:8765

Aucune dépendance en plus de ce que le robot utilise déjà
(MetaTrader5 est optionnel : sans lui, les fichiers CSV sont lus).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import secrets
import socket
import sys
import threading
import time
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
WEB_DIR = HERE / "web"
CONFIG_PATH = HERE / "robots_config.json"
DOCS_DIR = Path.home() / "Documents" / "assistant_trading_robot"

DEFAULT_CONFIG = {
    "port": 8765,
    # Code d'accès demandé par l'appli (généré au premier lancement).
    "code_acces": "",
    # Nombre de jours d'historique lus dans MT5.
    "jours_historique": 90,
    # Source des trades : "mt5" (historique MetaTrader 5, recommandé)
    # ou "csv" (fichiers écrits par les robots).
    "source": "mt5",
    "robots": [
        {
            "nom": "Robot 1",
            "magic": 52754804,
            "symboles": [],
            "commentaire": "",
            "csv": str(DOCS_DIR / "mt5_trades_live.csv"),
        },
        {
            "nom": "Robot 2",
            "magic": 0,
            "symboles": [],
            "commentaire": "",
            "csv": "",
        },
        {
            "nom": "Robot 3",
            "magic": 0,
            "symboles": [],
            "commentaire": "",
            "csv": "",
        },
    ],
}


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
def load_config() -> dict:
    if not CONFIG_PATH.exists():
        cfg = json.loads(json.dumps(DEFAULT_CONFIG))
        cfg["code_acces"] = f"{secrets.randbelow(10**6):06d}"
        CONFIG_PATH.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Fichier de configuration créé : {CONFIG_PATH}")
        return cfg
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    for k, v in DEFAULT_CONFIG.items():
        cfg.setdefault(k, v)
    if not cfg.get("code_acces"):
        cfg["code_acces"] = f"{secrets.randbelow(10**6):06d}"
        CONFIG_PATH.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    return cfg


def _num(v, default=0.0) -> float:
    try:
        if v is None or v == "":
            return default
        return float(str(v).replace(",", "."))
    except Exception:
        return default


# ---------------------------------------------------------------------------
# Source MT5 : historique des deals, regroupés par position
# ---------------------------------------------------------------------------
_mt5 = None
_mt5_lock = threading.Lock()


def _get_mt5():
    global _mt5
    if _mt5 is None:
        try:
            import MetaTrader5 as m  # type: ignore
            _mt5 = m
        except Exception:
            _mt5 = False
    return _mt5 or None


def _robot_matches(robot: dict, magic: int, symbol: str, comment: str) -> bool:
    rm = int(robot.get("magic") or 0)
    if rm and int(magic or 0) != rm:
        return False
    syms = [s.upper() for s in (robot.get("symboles") or []) if s]
    if syms and not any(symbol.upper().startswith(s) for s in syms):
        return False
    com = (robot.get("commentaire") or "").strip()
    if com and com.lower() not in (comment or "").lower():
        return False
    # Un robot sans aucun filtre ne prend rien (évite de compter tout le compte 3 fois).
    return bool(rm or syms or com)


def read_mt5(cfg: dict) -> tuple[list[dict], list[dict], dict, str | None]:
    mt5 = _get_mt5()
    if mt5 is None:
        return [], [], {}, "Module MetaTrader5 introuvable sur ce PC."
    with _mt5_lock:
        ok = mt5.account_info() is not None or (mt5.initialize() and mt5.account_info() is not None)
        if not ok:
            return [], [], {}, f"Connexion MT5 impossible : {mt5.last_error()}"
        acc = mt5.account_info()
        account = {
            "login": acc.login,
            "serveur": acc.server,
            "devise": acc.currency,
            "solde": acc.balance,
            "equity": acc.equity,
        }
        dt_to = datetime.now() + timedelta(days=1)
        dt_from = datetime.now() - timedelta(days=int(cfg.get("jours_historique", 90)))
        deals = mt5.history_deals_get(dt_from, dt_to) or []
        positions = mt5.positions_get() or []

    robots = cfg["robots"]
    by_pos: dict[int, dict] = {}
    for d in deals:
        if d.type not in (0, 1):  # 0 = BUY, 1 = SELL (on ignore dépôts, etc.)
            continue
        pid = int(d.position_id or d.order)
        t = by_pos.setdefault(pid, {"in": None, "out": [], "deals": []})
        t["deals"].append(d)
        if d.entry == 0:  # DEAL_ENTRY_IN
            t["in"] = d
        else:
            t["out"].append(d)

    trades = []
    for pid, t in by_pos.items():
        if not t["out"]:
            continue  # position encore ouverte
        din = t["in"] or t["deals"][0]
        dout = t["out"][-1]
        magic = int(din.magic)
        comment = str(din.comment or "")
        robot = next((r["nom"] for r in robots if _robot_matches(r, magic, din.symbol, comment)), None)
        if robot is None:
            continue
        profit = sum(float(d.profit) + float(d.commission) + float(d.swap) + float(getattr(d, "fee", 0.0)) for d in t["deals"])
        out_comment = str(dout.comment or "").lower()
        if "tp" in out_comment:
            res = "TP"
        elif "sl" in out_comment:
            res = "SL"
        else:
            res = "MANUEL"
        trades.append({
            "robot": robot,
            "ticket": pid,
            "symbole": din.symbol,
            "sens": "BUY" if din.type == 0 else "SELL",
            "lots": float(din.volume),
            "prix_entree": float(din.price),
            "prix_sortie": float(dout.price),
            "ouverture": datetime.fromtimestamp(din.time).isoformat(timespec="seconds"),
            "cloture": datetime.fromtimestamp(dout.time).isoformat(timespec="seconds"),
            "resultat": res,
            "profit": round(profit, 2),
        })

    open_pos = []
    for p in positions:
        robot = next((r["nom"] for r in robots if _robot_matches(r, int(p.magic), p.symbol, str(p.comment or ""))), None)
        if robot is None:
            continue
        open_pos.append({
            "robot": robot,
            "ticket": int(p.ticket),
            "symbole": p.symbol,
            "sens": "BUY" if p.type == 0 else "SELL",
            "lots": float(p.volume),
            "prix_entree": float(p.price_open),
            "prix_actuel": float(p.price_current),
            "sl": float(p.sl),
            "tp": float(p.tp),
            "ouverture": datetime.fromtimestamp(p.time).isoformat(timespec="seconds"),
            "profit": round(float(p.profit) + float(p.swap), 2),
        })
    return trades, open_pos, account, None


# ---------------------------------------------------------------------------
# Source CSV : fichiers écrits par les robots (mt5_trades_live.csv)
# ---------------------------------------------------------------------------
def read_csv_robot(robot: dict) -> tuple[list[dict], str | None]:
    path = Path(robot.get("csv") or "")
    if not robot.get("csv") or not path.exists():
        return [], f"{robot['nom']} : fichier CSV introuvable ({path})"
    with open(path, "r", encoding="utf-8", newline="") as f:
        head = f.readline()
        f.seek(0)
        delim = ";" if head.count(";") >= head.count(",") else ","
        rows = list(csv.DictReader(f, delimiter=delim))
    trades = []
    for r in rows:
        profit = r.get("profit", r.get("pnl_est", ""))
        if profit in ("", None):
            continue
        trades.append({
            "robot": robot["nom"],
            "ticket": r.get("ticket") or r.get("trade_id") or "",
            "symbole": r.get("symbol") or r.get("symbol_mt5") or r.get("symbol_ui") or "",
            "sens": (r.get("side") or "").upper(),
            "lots": _num(r.get("lots")),
            "prix_entree": _num(r.get("entry_price")),
            "prix_sortie": _num(r.get("close_price")),
            "ouverture": r.get("ts_open", ""),
            "cloture": r.get("ts_close", ""),
            "resultat": r.get("result", ""),
            "profit": round(_num(profit), 2),
        })
    return trades, None


def read_csv_open_state() -> list[dict]:
    """Trade ouvert sauvegardé par le robot (robot_trade_open.json), si présent."""
    p = DOCS_DIR / "robot_trade_open.json"
    try:
        if p.exists():
            t = json.loads(p.read_text(encoding="utf-8"))
            return [t]
    except Exception:
        pass
    return []


# ---------------------------------------------------------------------------
# Mode démo
# ---------------------------------------------------------------------------
def demo_data(cfg: dict):
    rng = random.Random(42)
    now = datetime.now().replace(second=0, microsecond=0)
    styles = [("EURUSD", 0.56, 0.0002), ("XAUUSD", 0.48, 0.5), ("GBPUSD", 0.52, 0.0003)]
    trades = []
    for i, robot in enumerate(cfg["robots"][:3]):
        sym, wr, step = styles[i % 3]
        t = now - timedelta(days=30)
        price = {"EURUSD": 1.08, "XAUUSD": 2350.0, "GBPUSD": 1.27}[sym]
        n = 0
        while t < now - timedelta(hours=2):
            t += timedelta(minutes=rng.randint(90, 900))
            if t.weekday() >= 5:
                continue
            n += 1
            win = rng.random() < wr
            side = rng.choice(["BUY", "SELL"])
            dur = timedelta(minutes=rng.randint(5, 240))
            pips = rng.uniform(8, 30)
            mv = pips * step * (1 if win else -1) * (1 if side == "BUY" else -1)
            profit = (rng.uniform(15, 60) if win else -rng.uniform(10, 40)) * (1.6 if sym == "XAUUSD" else 1)
            trades.append({
                "robot": robot["nom"], "ticket": 1000000 + i * 10000 + n, "symbole": sym,
                "sens": side, "lots": round(rng.choice([0.05, 0.1, 0.2]), 2),
                "prix_entree": round(price, 5), "prix_sortie": round(price + mv, 5),
                "ouverture": t.isoformat(timespec="seconds"),
                "cloture": (t + dur).isoformat(timespec="seconds"),
                "resultat": "TP" if win else "SL", "profit": round(profit, 2),
            })
            price += mv
            t += dur
    open_pos = [{
        "robot": cfg["robots"][0]["nom"], "ticket": 1999999, "symbole": "EURUSD", "sens": "BUY",
        "lots": 0.1, "prix_entree": 1.08412, "prix_actuel": 1.08467, "sl": 1.08210, "tp": 1.08690,
        "ouverture": (now - timedelta(minutes=37)).isoformat(timespec="seconds"), "profit": 5.06,
    }]
    account = {"login": 0, "serveur": "DÉMO", "devise": "EUR", "solde": 10000 + sum(t["profit"] for t in trades), "equity": 0}
    account["equity"] = account["solde"] + 5.06
    return trades, open_pos, account


# ---------------------------------------------------------------------------
# Assemblage
# ---------------------------------------------------------------------------
def collect(cfg: dict, demo: bool) -> dict:
    warnings = []
    if demo:
        trades, open_pos, account = demo_data(cfg)
    else:
        trades, open_pos, account = [], [], {}
        if cfg.get("source", "mt5") == "mt5":
            trades, open_pos, account, err = read_mt5(cfg)
            if err:
                warnings.append(err + " -> lecture des fichiers CSV à la place.")
        if cfg.get("source") == "csv" or warnings:
            trades = []
            for r in cfg["robots"]:
                t, err = read_csv_robot(r)
                trades += t
                if err:
                    warnings.append(err)
    trades.sort(key=lambda t: t["cloture"] or t["ouverture"], reverse=True)
    return {
        "demo": demo,
        "maj": datetime.now().isoformat(timespec="seconds"),
        "robots": [r["nom"] for r in cfg["robots"]],
        "compte": account,
        "positions": open_pos,
        "trades": trades,
        "alertes": warnings,
    }


# ---------------------------------------------------------------------------
# Serveur HTTP
# ---------------------------------------------------------------------------
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".webmanifest": "application/manifest+json",
    ".svg": "image/svg+xml",
    ".png": "image/png",
}


def make_handler(cfg: dict, demo: bool):
    cache = {"t": 0.0, "data": None}
    cache_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/api/trades":
                code = self.headers.get("X-Code") or parse_qs(url.query).get("code", [""])[0]
                if not secrets.compare_digest(str(code), str(cfg["code_acces"])):
                    time.sleep(1)  # freine les essais au hasard
                    return self._send(401, b'{"erreur":"code"}', CONTENT_TYPES[".json"])
                with cache_lock:
                    if cache["data"] is None or time.time() - cache["t"] > 5:
                        try:
                            cache["data"] = collect(cfg, demo)
                        except Exception as e:  # on ne plante jamais le serveur
                            cache["data"] = {"alertes": [f"Erreur : {e}"], "trades": [], "positions": [],
                                             "robots": [r["nom"] for r in cfg["robots"]], "compte": {},
                                             "maj": datetime.now().isoformat(timespec="seconds"), "demo": demo}
                        cache["t"] = time.time()
                    body = json.dumps(cache["data"], ensure_ascii=False).encode("utf-8")
                return self._send(200, body, CONTENT_TYPES[".json"])

            name = "index.html" if url.path in ("", "/") else url.path.lstrip("/")
            f = (WEB_DIR / name).resolve()
            if WEB_DIR.resolve() not in f.parents or not f.is_file():
                return self._send(404, b"introuvable", "text/plain; charset=utf-8")
            self._send(200, f.read_bytes(), CONTENT_TYPES.get(f.suffix, "application/octet-stream"))

    return Handler


def local_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def main():
    ap = argparse.ArgumentParser(description="Serveur mobile des robots de trading")
    ap.add_argument("--demo", action="store_true", help="affiche de fausses données pour essayer")
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config()
    port = args.port or int(cfg.get("port", 8765))
    srv = ThreadingHTTPServer(("0.0.0.0", port), make_handler(cfg, args.demo))
    print("=" * 60)
    print(" Mes Robots – serveur mobile" + ("  [MODE DÉMO]" if args.demo else ""))
    print(f" Sur le téléphone, ouvre :  http://{local_ip()}:{port}")
    print(f" Code d'accès           :  {cfg['code_acces']}")
    print(" (Ctrl+C pour arrêter)")
    print("=" * 60)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    sys.exit(main())
