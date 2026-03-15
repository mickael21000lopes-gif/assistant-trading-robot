import tkinter as tk
from tkinter import ttk
from datetime import datetime, timedelta
import time
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
import MetaTrader5 as mt5
import csv
import os
from typing import Optional
import subprocess

def _find_ollama_exe() -> str:
    """Return a usable ollama CLI path (Windows-friendly), or 'ollama' if already in PATH."""
    # If 'ollama' is already callable, keep it.
    try:
        import shutil
        found = shutil.which("ollama")
        if found:
            return found
    except Exception:
        pass

    # Common Windows install location
    try:
        local = os.environ.get("LOCALAPPDATA") or ""
        cand = os.path.join(local, "Programs", "Ollama", "ollama.exe")
        if cand and os.path.isfile(cand):
            return cand
    except Exception:
        pass

    return "ollama"

import json
import uuid
import threading
import joblib
import queue
import urllib.request
import urllib.error


class CollapsibleSection(tk.Frame):
    """Section repliable pour écran 1080p."""
    def __init__(self, master, title: str, expanded: bool = False):
        super().__init__(master)
        self._expanded = expanded
        self._title = title

        self.header = tk.Frame(self)
        self.header.pack(fill="x")

        self.btn = tk.Button(self.header, text=self._btn_text(), anchor="w", relief="flat", command=self.toggle)
        self.btn.pack(side="left", fill="x", expand=True)

        self.body = tk.Frame(self)
        if self._expanded:
            self.body.pack(fill="both", expand=True)

    def _btn_text(self):
        return ("▼ " if self._expanded else "► ") + self._title

    def toggle(self):
        self._expanded = not self._expanded
        if self._expanded:
            self.body.pack(fill="both", expand=True)
        else:
            self.body.forget()
        self.btn.configure(text=self._btn_text())

# =====================
# CONFIG
# =====================
SYMBOLS = ["EUR/USD", "GBP/USD"]

TF_MAP = {
    "1m": "M1",
    "5m": "M5",
    "15m": "M15",
    "30m": "M30",
    "1H": "H1",
    "4H": "H4",
    "1J": "D1",
    "1Semaine": "W1",
    "1Mois": "MN1",
}

SIGNAL_REFRESH_MS = 2_000
CONTEXT_REFRESH_MS = 10_000
OUTPUTSIZE = 300

W_SIGNAL = 0.70
W_CONTEXT = 0.30

BIAS_THRESHOLD = 65
DANGER_THRESHOLD = 65
SAFE_THRESHOLD = 35

BASE_DIR = Path(__file__).resolve().parent

# ✅ On évite le Bureau / OneDrive (Excel verrouille)
DOCS_DIR = Path.home() / "Documents" / "assistant_trading_robot"
DOCS_DIR.mkdir(parents=True, exist_ok=True)

# ✅ Fichier "LIVE" pour Excel (PowerQuery)
ROBOT_CSV_PATH = DOCS_DIR / "robot_trades_live_v11.csv"
ROBOT_CSV_BACKUP = DOCS_DIR / "robot_trades_live_v11_backup.csv"

# 🔁 Migration automatique (v10 -> v11)
ROBOT_CSV_OLD = DOCS_DIR / "robot_trades_live.csv"
ROBOT_CSV_OLD_BACKUP = DOCS_DIR / "robot_trades_live_backup.csv"

def migrate_v10_csv_to_v11_if_needed():
    """Si tu viens de v10, ton historique est dans robot_trades_live.csv.
    Cette fonction le copie vers robot_trades_live_v11.csv en gardant toutes les colonnes,
    et en ajoutant les nouvelles colonnes v11 (ai_prob, risk_pct_used, risk_amount, risk_mode)."""
    try:
        # Si v11 n'existe pas ou est vide (juste header), et que v10 existe -> migrate
        if not ROBOT_CSV_OLD.exists():
            return
        need = False
        if not ROBOT_CSV_PATH.exists():
            need = True
        else:
            try:
                # si moins de 2 lignes -> seulement header
                with open(ROBOT_CSV_PATH, 'r', encoding='utf-8', newline='') as f:
                    nlines = sum(1 for _ in f)
                if nlines <= 1:
                    need = True
            except Exception:
                need = True
        if not need:
            return

        delim = detect_csv_delimiter(ROBOT_CSV_OLD)
        with open(ROBOT_CSV_OLD, 'r', encoding='utf-8', newline='') as f_in:
            reader = csv.DictReader(f_in, delimiter=delim)
            rows = list(reader)

        # Écrit un v11 propre (header v11)
        with open(ROBOT_CSV_PATH, 'w', encoding='utf-8', newline='') as f_out:
            w = csv.writer(f_out, delimiter=';')
            w.writerow(ROBOT_HEADERS)
            for r in rows:
                # normalise schema/status si absent
                if 'schema_version' not in r or not str(r.get('schema_version','')).strip():
                    r['schema_version'] = SCHEMA_VERSION
                if 'status' not in r or not str(r.get('status','')).strip():
                    r['status'] = 'CLOSED'
                # colonnes v11 absentes -> vide
                r.setdefault('ai_prob', '')
                r.setdefault('risk_pct_used', '')
                r.setdefault('risk_amount', '')
                r.setdefault('risk_mode', 'legacy_v10')
                w.writerow([r.get(h, '') for h in ROBOT_HEADERS])

    except Exception:
        # on ne casse jamais le robot pour une migration
        return

# =====================
# IA (2 modèles) : probabilité TP pour BUY et pour SELL
# (créés par train_ia_buy.py / train_ia_sell.py)
# =====================
# === IA: 2 modèles (BUY/SELL) par MODE ===
# Compatibilité: le mode "Équilibré" réutilise model_ia_buy.joblib / model_ia_sell.joblib
IA_MODES = ["Aggressif", "Équilibré", "Strict"]
IA_MODEL_PATHS = {
    "Aggressif": (DOCS_DIR / "model_ia_agressif_buy.joblib",  DOCS_DIR / "model_ia_agressif_sell.joblib"),
    "Équilibré": (DOCS_DIR / "model_ia_buy.joblib",           DOCS_DIR / "model_ia_sell.joblib"),
    "Strict":    (DOCS_DIR / "model_ia_strict_buy.joblib",    DOCS_DIR / "model_ia_strict_sell.joblib"),
}


# === Auto mode (KMeans K=4) - regime -> IA mode mapping ===
REGIME_KMEANS_PATH = DOCS_DIR / "regime_kmeans_k4.joblib"
REGIME_MAP_PATH = DOCS_DIR / "regime_cluster_to_mode_k4.json"
REGIME_MODE_TRANSLATE = {"AGRESSIF": "Aggressif", "EQUILIBRE": "Équilibré", "STRICT": "Strict"}

# Seuil IA automatique par mode (utilisé par Auto-K4)
IA_THRESHOLDS_BY_MODE = {
    "Aggressif": 0.52,
    "Équilibré": 0.40,
    "Strict": 0.60,
}

def get_ia_model_paths(mode_name: str):
    """Retourne (buy_path, sell_path) pour le mode.
    Si des modèles '*_live11.joblib' existent (features live réduites), on les préfère.
    """
    buy_path, sell_path = IA_MODEL_PATHS.get(mode_name, IA_MODEL_PATHS["Équilibré"])
    buy_live = buy_path.with_name(buy_path.stem + "_live11.joblib")
    sell_live = sell_path.with_name(sell_path.stem + "_live11.joblib")
    if buy_live.exists() and sell_live.exists():
        return buy_live, sell_live
    return buy_path, sell_path
# ✅ Fichier pour les VRAIS trades MT5 (démo/réel)
MT5_TRADES_CSV_PATH = DOCS_DIR / "mt5_trades_live.csv"

# ✅ Sauvegarde du trade en cours (pour reprise après coupure)
TRADE_STATE_PATH = DOCS_DIR / "robot_trade_open.json"

MT5_PATH = r"C:\Program Files\MetaTrader 5\terminal64.exe"


# =====================
# MT5 CONNEXION (COMPTE DÉMO / RÉEL)
# =====================
# ⚠️ Mets ton mot de passe dans une variable d'environnement (plus sûr) :
# Windows (PowerShell) :
#   setx MT5_PASSWORD "TON_MOT_DE_PASSE"
# Puis ferme/réouvre ton terminal / VSCode.
MT5_LOGIN = 52754804
MT5_SERVER = "ICMarketsEU-Demo"
MT5_PASSWORD = os.environ.get("MT5_PASSWORD", "")
MT5_MAGIC = 52754804  # identifiant des ordres du robot (pour filtrer ses positions)

# Sons (option)
SOUND_ENTRY_PATH = BASE_DIR / "trade_signal.mp3"
SOUND_END_PATH = BASE_DIR / "trade_end.mp3"

ENTRY_CONFIRM_SECONDS = 4.0
END_CONFIRM_SECONDS = 2.0

try:
    import winsound
    HAS_WINSOUND = True
except Exception:
    HAS_WINSOUND = False

try:
    import ctypes
    HAS_MCI = True
except Exception:
    HAS_MCI = False


# =====================
# IA helpers (2 modèles)
# =====================
def load_ia_pack(path: Path):
    """Charge un pack joblib {model, feature_cols}. Retourne (model, cols) ou (None, None)."""
    try:
        if path.exists():
            pack = joblib.load(path)
            model = pack.get("model")
            cols = pack.get("feature_cols")
            if model is not None and cols:
                return model, list(cols)
    except Exception:
        pass
    return None, None


def ia_predict_proba(model, feature_cols, feature_row: dict, *, fill_value: float = 0.0, log_missing_fn=None):
    """Retourne P(classe=1). Rend le modèle robuste aux colonnes manquantes.
    - Construit X avec toutes les feature_cols attendues
    - Coerce en numérique
    - Remplace NaN/inf par fill_value (par défaut 0.0)
    """
    if model is None or not feature_cols:
        return None
    try:
        missing = [c for c in feature_cols if c not in feature_row]
        if log_missing_fn is not None and missing:
            # On log seulement un résumé (pas 57 colonnes)
            log_missing_fn(f"IA: {len(missing)}/{len(feature_cols)} features manquantes (ex: {missing[:6]})", level="warning")
        x = {c: feature_row.get(c, np.nan) for c in feature_cols}
        X = pd.DataFrame([x])

        # Force numérique (les valeurs non convertibles -> NaN)
        for c in feature_cols:
            X[c] = pd.to_numeric(X[c], errors="coerce")

        X = X.replace([np.inf, -np.inf], np.nan).fillna(float(fill_value))
        proba = model.predict_proba(X)
        return float(proba[:, 1][0])
    except Exception as e:
        if log_missing_fn is not None:
            log_missing_fn(f"IA predict_proba erreur: {e}", level="error")
        return None


# ===========
# ==========
# CSV : colonnes (schéma stable)
# =====================
# NOTE IMPORTANT :
# - On n'écrit plus de ligne "incomplète" à l'ouverture.
# - On écrit UNE ligne seulement à la clôture (TP/SL/ABANDON).
# => Plus de lignes sans résultat dans Excel.
ROBOT_HEADERS = [
    # meta
    "schema_version",
    "trade_id",
    "status",          # CLOSED
    # temps / symbol
    "ts_open", "ts_close", "duration_sec",
    "symbol_ui", "symbol_mt5", "side",
    "tf_signal", "tf_context",
    "candle_time_signal", "candle_time_context",
    "hour_open", "weekday_open",
    # trade
    "entry_price", "sl_price", "tp_price",
    "stop_pips", "tp_pips", "lots",
    "pip_size", "pip_value_1lot",
    "spread_price", "spread_pips",
    # scores
    "score_up_signal", "score_up_context", "score_up_final",
    "risk_against", "conf", "align", "vol_pen_signal",
    "setup_ok", "entry_confirm_seconds",
    "goal_pct", "goal_amount", "gain_pot",
    "goal_hit",  # 1 si TP, 0 si SL, vide si ABANDON
    # features signal
    "sig_rsi", "sig_ema9", "sig_ema21", "sig_atr",
    "sig_atr_mean80", "sig_trend_up",
    "sig_dist_ema21", "sig_dist_ema21_atr",
    "sig_body", "sig_range", "sig_wick_up", "sig_wick_down",
    "sig_volume", "sig_ret1", "sig_ret3", "sig_ret10",
    # features context
    "ctx_rsi", "ctx_ema9", "ctx_ema21", "ctx_atr",
    "ctx_atr_mean80", "ctx_trend_up",
    "ctx_dist_ema21", "ctx_dist_ema21_atr",
    "ctx_body", "ctx_range", "ctx_wick_up", "ctx_wick_down",
    "ctx_volume", "ctx_ret1", "ctx_ret3", "ctx_ret10",
    # close
    "result", "close_price",
    "pnl_est", "pips_real",
    "mfe_pips", "mae_pips",
    # robot stats
    "robot_balance_before", "robot_balance_after",
    "robot_profit_total", "robot_trades", "robot_winrate",
    # dynamic risk (v11)
    "ai_prob", "risk_pct_used", "risk_amount", "risk_mode"
]


SCHEMA_VERSION = "2.0"


def detect_csv_delimiter(path: Path) -> str:
    """Détecte automatiquement le séparateur du CSV (; , ou tab)."""
    try:
        with open(path, "r", encoding="utf-8", newline="") as f:
            sample = f.read(4096)
        c_semicolon = sample.count(";")
        c_comma = sample.count(",")
        c_tab = sample.count("\t")

        if c_semicolon >= c_comma and c_semicolon >= c_tab and c_semicolon > 0:
            return ";"
        if c_comma >= c_semicolon and c_comma >= c_tab and c_comma > 0:
            return ","
        if c_tab > 0:
            return "\t"
    except Exception:
        pass
    return ";"


def ensure_robot_csv():
    if ROBOT_CSV_PATH.exists():
        # si le fichier existe mais header différent, on n'écrase pas
        return
    with open(ROBOT_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(ROBOT_HEADERS)


def append_robot_trade(row: dict):
    """
    ✅ Ecriture stable en continu (Excel doit lire via PowerQuery).
    - On tente plusieurs fois (si Windows bloque brièvement)
    - Si ça bloque encore => backup
    """
    ensure_robot_csv()

    # force schéma v2
    row = dict(row)
    row["schema_version"] = SCHEMA_VERSION
    row["status"] = row.get("status") or "CLOSED"

    for _ in range(6):
        try:
            with open(ROBOT_CSV_PATH, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f, delimiter=";")
                w.writerow([row.get(h, "") for h in ROBOT_HEADERS])
                f.flush()
            return
        except PermissionError:
            time.sleep(0.2)

    # backup si blocage persistant
    new_file = not ROBOT_CSV_BACKUP.exists()
    with open(ROBOT_CSV_BACKUP, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        if new_file:
            w.writerow(ROBOT_HEADERS)
        w.writerow([row.get(h, "") for h in ROBOT_HEADERS])
        f.flush()



# =====================
# CSV MT5 (vrais trades)
# =====================
MT5_TRADE_HEADERS = [
    "ts_open", "ts_close", "duration_sec",
    "symbol", "side",
    "ticket", "lots",
    "entry_price", "sl_price", "tp_price",
    "result",            # TP / SL / CLOSE / UNKNOWN
    "profit",            # en EUR (devise du compte)
]

def ensure_mt5_csv():
    if MT5_TRADES_CSV_PATH.exists():
        return
    with open(MT5_TRADES_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(MT5_TRADE_HEADERS)

def append_mt5_trade(row: dict):
    ensure_mt5_csv()
    try:
        with open(MT5_TRADES_CSV_PATH, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow([row.get(h, "") for h in MT5_TRADE_HEADERS])
            f.flush()
    except Exception:
        pass

# =====================
# TRADE STATE (reprise après coupure)
# =====================
def save_open_trade_state(trade: dict):
    """Sauvegarde le trade en cours sur le disque (pour reprise après coupure)."""
    try:
        t = dict(trade)
        # on garde les champs utiles, et on supprime ce qui peut gêner
        with open(TRADE_STATE_PATH, "w", encoding="utf-8") as f:
            json.dump(t, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def load_open_trade_state():
    """Charge le trade sauvegardé (si existe), sinon None."""
    try:
        if not TRADE_STATE_PATH.exists():
            return None
        with open(TRADE_STATE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def clear_open_trade_state():
    """Supprime le fichier de trade sauvegardé."""
    try:
        if TRADE_STATE_PATH.exists():
            TRADE_STATE_PATH.unlink()
    except Exception:
        pass


# =====================
# HELPERS
# =====================
def _play_mp3_windows(filepath: str):
    if not HAS_MCI:
        return
    try:
        mci = ctypes.windll.winmm.mciSendStringW
        mci("close trade_sound", None, 0, None)
        mci(f'open "{filepath}" type mpegvideo alias trade_sound', None, 0, None)
        mci("play trade_sound", None, 0, None)
    except Exception:
        pass


def beep(kind: str):
    if kind == "entry":
        if SOUND_ENTRY_PATH.exists():
            _play_mp3_windows(str(SOUND_ENTRY_PATH))
            return
        if HAS_WINSOUND:
            winsound.Beep(1100, 120)
        return
    if kind == "end":
        if SOUND_END_PATH.exists():
            _play_mp3_windows(str(SOUND_END_PATH))
            return
        if HAS_WINSOUND:
            winsound.Beep(800, 120)
        return
    if not HAS_WINSOUND:
        return
    if kind == "danger":
        winsound.Beep(900, 160); winsound.Beep(700, 160)
    elif kind == "safe":
        winsound.Beep(950, 120)


def safe_float(s, default=0.0):
    """Convert UI string/number to float safely."""
    try:
        if s is None:
            return float(default)
        return float(str(s).strip().replace(",", "."))
    except Exception:
        return float(default)


def _mode_risk_limit(mode_name: str, risk_base: float, risk_high: float) -> float:
    """Return a 'risk limit' used as a gate.

    - Strict mode: more conservative (closer to risk_base)
    - Aggressive mode: more permissive (closer to risk_high)
    - Equilibré: mid
    """
    m = (mode_name or "").strip().lower()
    rb = float(risk_base)
    rh = float(risk_high)

    if rb > rh:
        rb, rh = rh, rb

    if "strict" in m:
        return rb
    if "agress" in m or "aggress" in m:
        return rh
    # équilibré / default
    return (rb + rh) / 2.0


def safe_int(s, default=0):
    try:
        return int(float(str(s).replace(",", ".")))
    except Exception:
        return default

def as_pydt(x):
    """Convert pandas Timestamp -> datetime.datetime, otherwise return as-is."""
    try:
        return x.to_pydatetime()
    except Exception:
        return x

def pip_size(symbol: str) -> float:
    if "JPY" in symbol:
        return 0.01
    if "XAU" in symbol:
        return 0.1
    return 0.0001


def ui_to_mt5_symbol(sym: str) -> str:
    return sym.replace("/", "").strip()


def tf_to_mt5_timeframe(tf_key: str):
    m = {
        "1m": mt5.TIMEFRAME_M1,
        "5m": mt5.TIMEFRAME_M5,
        "15m": mt5.TIMEFRAME_M15,
        "30m": mt5.TIMEFRAME_M30,
        "1H": mt5.TIMEFRAME_H1,
        "4H": mt5.TIMEFRAME_H4,
        "1J": mt5.TIMEFRAME_D1,
        "1Semaine": mt5.TIMEFRAME_W1,
        "1Mois": mt5.TIMEFRAME_MN1,
    }
    return m.get(tf_key, mt5.TIMEFRAME_M1)



def pick_filling_mode(symbol: str):
    """Choisit un type_filling compatible avec le symbole (fallback sûr)."""
    try:
        info = mt5.symbol_info(symbol)
        if info is None:
            return mt5.ORDER_FILLING_IOC
        fm = int(getattr(info, "filling_mode", 0) or 0)
        candidates = [mt5.ORDER_FILLING_IOC, mt5.ORDER_FILLING_RETURN, mt5.ORDER_FILLING_FOK]
        supported = []
        for c in candidates:
            try:
                if fm & int(c):
                    supported.append(c)
            except Exception:
                pass
        return supported[0] if supported else mt5.ORDER_FILLING_IOC
    except Exception:
        return mt5.ORDER_FILLING_IOC


def choose_supported_filling_mode(symbol: str, request_base: dict):
    """Teste plusieurs filling modes via order_check et retourne le premier accepté.
    Retourne (filling_mode, check_result).
    """
    candidates = [mt5.ORDER_FILLING_RETURN, mt5.ORDER_FILLING_IOC, mt5.ORDER_FILLING_FOK]
    fallback = pick_filling_mode(symbol)
    ordered = [fallback] + [c for c in candidates if c != fallback]
    last_check = None
    for fm in ordered:
        req = dict(request_base)
        req["type_filling"] = fm
        try:
            chk = mt5.order_check(req)
        except Exception:
            chk = None
        last_check = chk
        if chk is None:
            continue
        try:
            comment = str(getattr(chk, "comment", "") or "").lower()
            retcode = int(getattr(chk, "retcode", -1) or -1)
        except Exception:
            comment = ""
            retcode = -1
        if "unsupported filling" in comment:
            continue
        if retcode in (0, 10009):
            return fm, chk
        # Pour certains brokers, order_check peut répondre avec d'autres retcodes
        # mais pas à cause du filling. Dans ce cas, on garde quand même ce filling.
        return fm, chk
    return fallback, last_check

def mt5_ensure_initialized():
    """Connexion MT5 robuste:
    - tente d'abord mt5.initialize() sans login/path (terminal déjà ouvert)
    - fallback sur login/password/server si fournis
    - fallback sur MT5_PATH (ou chemins usuels)
    Met à jour MT5_INIT_LAST_ERROR si présent.
    """
    global MT5_INIT_LAST_ERROR
    tried_path = None
    try:
        # déjà lié ?
        try:
            ai = mt5.account_info()
            if ai is not None:
                MT5_INIT_LAST_ERROR = None
                return True
        except Exception:
            pass

        # reset lien
        try:
            mt5.shutdown()
        except Exception:
            pass

        ok = mt5.initialize()
        if ok:
            try:
                if mt5.account_info() is not None:
                    MT5_INIT_LAST_ERROR = None
                    return True
            except Exception:
                MT5_INIT_LAST_ERROR = (mt5.last_error(), tried_path)
        else:
            MT5_INIT_LAST_ERROR = (mt5.last_error(), tried_path)

        # fallback: identifiants
        try:
            if MT5_LOGIN and MT5_PASSWORD and MT5_SERVER:
                ok = mt5.initialize(login=int(MT5_LOGIN), password=str(MT5_PASSWORD), server=str(MT5_SERVER))
                tried_path = None
                if ok and mt5.account_info() is not None:
                    MT5_INIT_LAST_ERROR = None
                    return True
                MT5_INIT_LAST_ERROR = (mt5.last_error(), tried_path)
        except Exception:
            MT5_INIT_LAST_ERROR = (mt5.last_error(), tried_path)

        # fallback: path(s)
        candidates = []
        try:
            if MT5_PATH and os.path.exists(MT5_PATH):
                candidates.append(MT5_PATH)
        except Exception:
            pass
        common = [
            r"C:\\Program Files\\MetaTrader 5\\terminal64.exe",
            r"C:\\Program Files (x86)\\MetaTrader 5\\terminal.exe",
        ]
        for p in common:
            try:
                if p not in candidates and os.path.exists(p):
                    candidates.append(p)
            except Exception:
                pass

        for p in candidates:
            tried_path = p
            try:
                ok = mt5.initialize(path=p)
                if ok and mt5.account_info() is not None:
                    MT5_INIT_LAST_ERROR = None
                    return True
                MT5_INIT_LAST_ERROR = (mt5.last_error(), tried_path)
            except Exception:
                MT5_INIT_LAST_ERROR = (mt5.last_error(), tried_path)

        return False
    except Exception:
        try:
            MT5_INIT_LAST_ERROR = (mt5.last_error(), tried_path)
        except Exception:
            MT5_INIT_LAST_ERROR = (("exception",), tried_path)
        return False

        return mt5.account_info() is not None
    except Exception:
        return False


def mt5_find_symbol(base: str):
    info = mt5.symbol_info(base)
    if info is not None:
        mt5.symbol_select(base, True)
        return base
    for s in [base + "m", base + ".a", base + "a", base + "_", base + "-"]:
        info = mt5.symbol_info(s)
        if info is not None:
            mt5.symbol_select(s, True)
            return s
    syms = mt5.symbols_get()
    if not syms:
        return None
    bu = base.upper()
    for s in syms:
        if s.name.upper().startswith(bu):
            mt5.symbol_select(s.name, True)
            return s.name
    return None


def set_badge(label: tk.Label, level: str):
    colors = {"green": "#2ecc71", "orange": "#f39c12", "red": "#e74c3c", "grey": "#bdc3c7"}
    label.config(bg=colors.get(level, "#bdc3c7"))


def open_folder(path: Path):
    try:
        os.startfile(str(path))
    except Exception:
        try:
            subprocess.Popen(["explorer", str(path)])
        except Exception:
            pass


# =====================
# INDICATORS
# =====================
def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1/period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-12)
    return 100 - (100 / (1 + rs))


def atr(df_hlc: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df_hlc["high"]
    low = df_hlc["low"]
    close = df_hlc["close"]
    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/period, adjust=False).mean()


# =====================
# MT5 DATA
# =====================
def fetch_ohlc(symbol_ui: str, tf_key: str):
    if not mt5_ensure_initialized():
        return None, None, "MT5: impossible de se connecter."

    base = ui_to_mt5_symbol(symbol_ui)
    mt5_sym = mt5_find_symbol(base)
    if not mt5_sym:
        return None, None, f"MT5: symbole introuvable: {base}"

    tf = tf_to_mt5_timeframe(tf_key)
    rates = mt5.copy_rates_from_pos(mt5_sym, tf, 0, OUTPUTSIZE)
    if rates is None or len(rates) < 80:
        return None, mt5_sym, "MT5: pas assez d'historique."

    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    df = df[["time", "open", "high", "low", "close", "tick_volume"]].rename(columns={"tick_volume": "volume"})
    return df, mt5_sym, None


def fetch_ohlc_range(symbol_ui: str, tf_key: str, dt_from: datetime, dt_to: datetime):
    """Récupère l'historique MT5 entre deux dates (utile même le week-end).

    ⚠️ Certains brokers renvoient peu/0 bougies via copy_rates_range si l'historique n'est pas
    totalement en cache. Dans ce cas, on "fallback" sur copy_rates_from_pos puis on filtre.
    """
    if not mt5_ensure_initialized():
        return None, None, "MT5: impossible de se connecter."

    base = ui_to_mt5_symbol(symbol_ui)
    mt5_sym = mt5_find_symbol(base)
    if not mt5_sym:
        return None, None, f"MT5: symbole introuvable: {base}"

    tf = tf_to_mt5_timeframe(tf_key)

    # 1) Tentative standard
    try:
        rates = mt5.copy_rates_range(mt5_sym, tf, dt_from, dt_to)
    except Exception:
        rates = None

    def _rates_to_df(r):
        df = pd.DataFrame(r)
        df["time"] = pd.to_datetime(df["time"], unit="s")
        df = df[["time", "open", "high", "low", "close", "tick_volume"]].rename(columns={"tick_volume": "volume"})
        return df

    if rates is not None and len(rates) >= 120:
        df = _rates_to_df(rates)
        return df, mt5_sym, None

    # 2) Fallback robuste : certains serveurs limitent fortement le nombre de bougies par appel.
    #    On récupère donc l'historique par "chunks" (du plus récent vers le plus ancien) puis on filtre.
    dt_from_pd = pd.to_datetime(dt_from)
    dt_to_pd = pd.to_datetime(dt_to)

    all_chunks = []
    pos = 0
    chunk = 50_000  # ~173 jours en M5 ; ~34 jours en M1
    max_total = 600_000  # garde-fou mémoire

    oldest = None
    while True:
        try:
            rates2 = mt5.copy_rates_from_pos(mt5_sym, tf, pos, chunk)
        except Exception:
            rates2 = None

        if rates2 is None or len(rates2) == 0:
            break

        df_part = _rates_to_df(rates2)
        all_chunks.append(df_part)

        part_oldest = df_part["time"].min()
        oldest = part_oldest if oldest is None else min(oldest, part_oldest)

        if oldest <= dt_from_pd:
            break

        pos += len(rates2)

        if len(rates2) < chunk:
            break

        if pos >= max_total:
            break

    if not all_chunks:
        return None, mt5_sym, "MT5: aucune bougie disponible (historique non téléchargé)."

    df_all = pd.concat(all_chunks, ignore_index=True)
    df_all.sort_values("time", inplace=True)
    df_all.reset_index(drop=True, inplace=True)

    # Filtre période demandée
    df = df_all[(df_all["time"] >= dt_from_pd) & (df_all["time"] <= dt_to_pd)].copy()

    if len(df) < 120:
        # Message diagnostic clair (dates réellement dispo)
        tmin = df_all["time"].min()
        tmax = df_all["time"].max()
        return None, mt5_sym, f"MT5: pas assez d'historique sur la période. Dispo env. de {tmin:%Y-%m-%d} à {tmax:%Y-%m-%d} (tf={tf_key})."

    return df, mt5_sym, None


def fetch_ohlc_range_df(mt5_symbol: str, timeframe, dt_from: datetime, dt_to: datetime):
    """Bougies entre 2 dates (utilisé pour retrouver si SL/TP a été touché pendant une coupure)."""
    if not mt5_ensure_initialized():
        return None
    try:
        rates = mt5.copy_rates_range(mt5_symbol, timeframe, dt_from, dt_to)
        if rates is None or len(rates) == 0:
            return None
        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s")
        df = df[["time", "open", "high", "low", "close", "tick_volume"]].rename(columns={"tick_volume": "volume"})
        return df
    except Exception:
        return None


def compute_score(df: pd.DataFrame):
    close = df["close"]
    last_price = float(close.iloc[-1])

    ema_fast = ema(close, 9)
    ema_slow = ema(close, 21)
    r = rsi(close, 14)
    a = atr(df[["high", "low", "close"]].copy(), 14)

    trend_up = ema_fast.iloc[-1] > ema_slow.iloc[-1]
    mom = float(r.iloc[-1])

    a_last = float(a.iloc[-1])
    a_mean = float(a.tail(80).mean())
    vol_penalty = 0.0 if a_mean <= 1e-12 else np.clip((a_last / a_mean - 1.0) * 20.0, 0.0, 20.0)

    score_up = 50.0
    score_up += 18.0 if trend_up else -18.0
    score_up += (mom - 50.0) * 0.55
    score_up -= float(vol_penalty)

    score_up = float(np.clip(score_up, 0, 100))
    score_down = 100.0 - score_up

    extra = {
        "trend_up": bool(trend_up),
        "rsi": mom,
        "atr": a_last,
        "atr_mean80": a_mean,
        "vol_penalty": float(vol_penalty),
        "ema9": float(ema_fast.iloc[-1]),
        "ema21": float(ema_slow.iloc[-1]),
    }
    return last_price, score_up, score_down, extra


def compute_features(df: pd.DataFrame):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    vol = df["volume"] if "volume" in df.columns else pd.Series([0.0]*len(df), index=df.index)

    ema9 = ema(close, 9)
    ema21 = ema(close, 21)
    r = rsi(close, 14)
    a = atr(df[["high", "low", "close"]].copy(), 14)

    o = float(open_.iloc[-1])
    c = float(close.iloc[-1])
    h = float(high.iloc[-1])
    l = float(low.iloc[-1])

    body = abs(c - o)
    rng = max(1e-12, (h - l))
    wick_up = h - max(o, c)
    wick_down = min(o, c) - l

    def ret_n(n):
        if len(close) < n + 1:
            return 0.0
        prev = float(close.iloc[-1 - n])
        if abs(prev) < 1e-12:
            return 0.0
        return (float(close.iloc[-1]) - prev) / prev

    atr_last = float(a.iloc[-1])
    atr_mean80 = float(a.tail(80).mean()) if len(a) >= 80 else float(a.mean())
    trend_up = int(ema9.iloc[-1] > ema21.iloc[-1])

    dist_ema21 = abs(float(close.iloc[-1]) - float(ema21.iloc[-1]))
    dist_ema21_atr = dist_ema21 / (atr_last + 1e-12)

    return {
        "rsi": float(r.iloc[-1]),
        "ema9": float(ema9.iloc[-1]),
        "ema21": float(ema21.iloc[-1]),
        "atr": atr_last,
        "atr_mean80": atr_mean80,
        "trend_up": trend_up,
        "dist_ema21": float(dist_ema21),
        "dist_ema21_atr": float(dist_ema21_atr),
        "body": float(body),
        "range": float(rng),
        "wick_up": float(wick_up),
        "wick_down": float(wick_down),
        "volume": float(vol.iloc[-1]) if hasattr(vol, "iloc") and len(vol) else 0.0,
        "ret1": float(ret_n(1)),
        "ret3": float(ret_n(3)),
        "ret10": float(ret_n(10)),
    }


def entry_setup(df: pd.DataFrame, side: str, atr_mult: float = 0.25):
    close = df["close"]
    ema9 = ema(close, 9)
    ema21 = ema(close, 21)
    r = rsi(close, 14)
    a = atr(df[["high", "low", "close"]].copy(), 14)

    price = float(close.iloc[-1])
    e21 = float(ema21.iloc[-1])
    atr_last = float(a.iloc[-1])
    dist = abs(price - e21)
    pullback_ok = dist <= (atr_mult * atr_last)

    if side == "BUY":
        return (ema9.iloc[-1] > ema21.iloc[-1]) and pullback_ok and (float(r.iloc[-1]) >= 48.0)
    if side == "SELL":
        return (ema9.iloc[-1] < ema21.iloc[-1]) and pullback_ok and (float(r.iloc[-1]) <= 52.0)
    return False


def clamp(v, lo, hi):
    return float(np.clip(v, lo, hi))


def confidence_score(final_up: float, align: float, vol_pen: float, setup_ok: bool, bias_side: str):
    base = final_up if bias_side == "UP" else (100.0 - final_up)
    base = 50 + (base - 50) * clamp(align, 0.0, 1.0)
    base -= clamp(vol_pen * 0.6, 0, 10)
    if setup_ok:
        base += 6
    return int(clamp(base, 1, 99))


def trend_label(score_up: float):
    if score_up >= BIAS_THRESHOLD:
        return "🟢 Tendance HAUSSIÈRE"
    if (100.0 - score_up) >= BIAS_THRESHOLD:
        return "🔴 Tendance BAISSIÈRE"
    return "🟠 Tendance NEUTRE"


def risk_label(risk):
    if risk is None:
        return "—"
    if risk >= DANGER_THRESHOLD:
        return "🔴 Risque contre toi : ÉLEVÉ"
    if risk <= SAFE_THRESHOLD:
        return "🟢 Risque contre toi : FAIBLE"
    return "🟠 Risque contre toi : MOYEN"




def tk_bool(v):
    """Robust bool for Tkinter variables (handles 0/1, True/False, '0'/'1')."""
    try:
        if hasattr(v, 'get'):
            v = v.get()
    except Exception:
        pass
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(int(v))
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("1", "true", "yes", "y", "on"):
            return True
        if s in ("0", "false", "no", "n", "off", ""):
            return False
    return bool(v)

# =====================
# APP
# =====================
class Assistant(tk.Tk):

    def _tk_bool(self, v):
        """Robust bool for Tkinter variables (handles 0/1, True/False, '0'/'1')."""
        try:
            if hasattr(v, 'get'):
                v = v.get()
        except Exception:
            pass
        if isinstance(v, bool):
            return v
        if isinstance(v, (int, float)):
            return bool(int(v))
        if isinstance(v, str):
            s = v.strip().lower()
            return s in ('1', 'true', 'yes', 'on', 'y', 'vrai')
        return bool(v)
    def __init__(self):
        super().__init__()

        self.title("Assistant Trading (MT5) – AUTO + Robot (CSV propre + reprise coupure)")
        self.attributes("-topmost", False)
        try:
            self.state("zoomed")  # plein écran Windows
        except Exception:
            pass
        self.minsize(1200, 800)
        self.geometry("980x1220")

        container = tk.Frame(self)
        container.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(container, highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=True)

        scrollbar = ttk.Scrollbar(container, orient="vertical", command=self.canvas.yview)
        scrollbar.pack(side="right", fill="y")
        self.canvas.configure(yscrollcommand=scrollbar.set)

        self.content = tk.Frame(self.canvas)
        self.canvas.create_window((0, 0), window=self.content, anchor="nw")

        self.content.bind("<Configure>", lambda _: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind_all("<MouseWheel>", lambda e: self.canvas.yview_scroll(int(-1 * (e.delta / 120)), "units"))

        # ===== State =====
        self.position = "FLAT"
        self.auto_mode = tk.BooleanVar(value=True)

        self.symbol = tk.StringVar(value="EUR/USD")
        self.tf_signal = tk.StringVar(value="1m")
        self.tf_context = tk.StringVar(value="1H")

        # ===== Compte Robot =====
        self.robot_balance_start_var = tk.StringVar(value="1000")
        self.robot_riskpct_var = tk.StringVar(value="1")
        self.robot_goalpct_var = tk.StringVar(value="5")


        # ===== Risque dynamique (IA) =====
        self.dyn_risk_on = tk.BooleanVar(value=True)
        self.dyn_risk_min_var = tk.StringVar(value="0.5")
        self.dyn_risk_max_var = tk.StringVar(value="2.0")
        self.dyn_risk_pmin_var = tk.StringVar(value="60")
        self.dyn_risk_expo_var = tk.StringVar(value="1.5")

        # ===== Backtest Dataset (week-end / hors marché) =====
        self.bt_days_back_var = tk.StringVar(value="90")     # jours d'historique
        self.bt_max_trades_var = tk.StringVar(value="3000")  # limite de trades générés
        self.bt_step_var = tk.StringVar(value="5")      # pas (bougies) pour accélérer
        self.bt_max_forward_var = tk.StringVar(value="500")  # bougies max pour chercher TP/SL (speed)
        self.bt_running = False
        self.bt_status_var = tk.StringVar(value="Backtest: prêt.")
        self.bt_last_file = None

        # Valeurs pip (simple)
        self.stop_pips_var = tk.StringVar(value="10")
        self.tp_pips_var = tk.StringVar(value="15")
        self.pipvalue_var = tk.StringVar(value="10")
        self.pipsize_override = tk.StringVar(value="")

        # ===== Robot simulation =====
        self.robot_on = tk.BooleanVar(value=True)
        self.live_mode = tk.BooleanVar(value=False)  # ✅ trading réel MT5 (démo/real)
        # ===== IA (2 modèles BUY/SELL) =====
        self.ia_on = tk.BooleanVar(value=True)
        self.ia_threshold_var = tk.StringVar(value="0.60")  # trade si proba >= seuil
        self.ia_delta_var = tk.StringVar(value="0.03")  # Option B: écart min BUY vs SELL
        self.ia_mode = tk.StringVar(value="Équilibré")
        self.ia_auto_cluster_k4 = tk.BooleanVar(value=False)  # 🧭 Auto IA (K=4) selon régime marché
        self.regime_cluster_var = tk.StringVar(value="-")
        self.regime_mode_var = tk.StringVar(value="-")
        self._auto_k4_loaded = False
        self._auto_k4_pack = None  # dict: {regime_feature_cols, scaler, kmeans}
        self._auto_k4_map = None   # dict: cluster(str)->mode(str)
        self._auto_k4_current_mode = self.ia_mode.get()
        self._auto_k4_candidate_mode = None
        self._auto_k4_candidate_count = 0
        self._auto_k4_last_switch_ts = 0.0
        self._auto_k4_cooldown_sec = 10 * 60  # 10 minutes
        self._auto_k4_confirm_n = 5           # persistance required before switching
        buy_path, sell_path = get_ia_model_paths(self.ia_mode.get())
        if str(buy_path).endswith("_live11.joblib") and str(sell_path).endswith("_live11.joblib"):
            self.boot_log("🟢 IA: modèles LIVE11 détectés (features réduites, compatibles LIVE)")
        self.ia_model_buy, self.ia_cols_buy = load_ia_pack(buy_path)
        self.ia_model_sell, self.ia_cols_sell = load_ia_pack(sell_path)
        self._ia_mode_last_loaded = self.ia_mode.get()

        def _on_ia_mode_change(*_args):
            try:
                new_mode = self.ia_mode.get()
                if new_mode != getattr(self, "_ia_mode_last_loaded", None):
                    self._ia_mode_last_loaded = new_mode
                    self.reload_ia_models(new_mode)
            except Exception as e:
                try:
                    self.add_log(f"Erreur changement Mode IA: {e}", "error")
                except Exception:
                    pass

        try:
            self.ia_mode.trace_add("write", _on_ia_mode_change)
        except Exception:
            try:
                self.ia_mode.trace("w", _on_ia_mode_change)
            except Exception:
                pass
        self.ia_p_buy = None
        self.ia_p_sell = None
        self.ia_choice = None

        self.live_riskpct_var = tk.StringVar(value="0.5")  # risque % par trade (réel)
        self.live_goalpct_var = tk.StringVar(value="5")  # objectif % (MT5)
        self.mt5_balance_var = tk.StringVar(value="—")  # capital MT5 (auto)
        self.mt5_equity_var = tk.StringVar(value="—")
        self.mt5_profit_var = tk.StringVar(value="—")
        self.mt5_currency_var = tk.StringVar(value="—")
        self.robot_trade = None
        self.mt5_symbol = None
        self.live_trade = None  # {'ticket':..., 'ts_open':..., 'side':...}

        # ✅ Stats robot
        self.robot_balance = safe_float(self.robot_balance_start_var.get(), 1000.0)
        self.robot_trades = 0
        self.robot_wins = 0
        self.robot_profit = 0.0

        # ✅ Historique UI (on affiche tout ce qui est "CLOSED")
        self.robot_history = []
        self.robot_history_max = 2000  # affichage max (gros mais ok)
        self.last_csv_mtime = 0.0

        # Cache
        self.cache_signal = None
        self.cache_context = None
        self.signal_metrics = None
        self.context_metrics = None
        self.sig_feats = None
        self.ctx_feats = None
        self.sig_candle_time = None
        self.ctx_candle_time = None

        self.last_signal_fetch = 0.0
        self.last_context_fetch = 0.0
        self.last_mt5_balance_fetch = 0.0
        self.last_err = ""
        # Logs bugs (heure + cause)
        self.bug_log = []
        self.bug_var = tk.StringVar(value="Aucun bug")
        self.bug_detail_var = tk.StringVar(value="")


        # Sons state
        self.entry_true_since = None
        self.entry_false_since = None
        self.entry_confirmed = False

        
        # =====================
        # BARRE APPLICATION (toolbar)
        # =====================
        toolbar = ttk.Frame(self.content)
        toolbar.pack(fill="x", padx=10, pady=(8, 0))

        # Menus simples (boutons)
        ttk.Button(toolbar, text="📂 Ouvrir dossier CSV", command=lambda: open_folder(DOCS_DIR)).pack(side="left")
        ttk.Button(toolbar, text="♻ Reset simulation", command=self.reset_robot_account).pack(side="left", padx=(8, 0))

        # Zone BUGS dans la barre
        ttk.Label(toolbar, text="Dernier bug:").pack(side="left", padx=(18, 6))
        self.bug_combo = ttk.Combobox(toolbar, textvariable=self.bug_var, state="readonly", width=55, values=["Aucun bug"])
        self.bug_combo.pack(side="left")

        def _on_bug_selected(_evt=None):
            sel = self.bug_var.get()
            if "—" in sel:
                self.bug_detail_var.set(sel.split("—", 1)[1].strip())
            else:
                self.bug_detail_var.set(sel)

        self.bug_combo.bind("<<ComboboxSelected>>", _on_bug_selected)

        # Statut robot (point couleur) en haut à droite
        self.status_dot_label = ttk.Label(toolbar, text="Statut")
        self.status_dot_label.pack(side="right", padx=(6, 0))
        self.status_dot = tk.Canvas(toolbar, width=14, height=14, highlightthickness=0)
        self.status_dot.pack(side="right")
        self._dot = self.status_dot.create_oval(2, 2, 12, 12, fill="#bdc3c7", outline="")

        # Détail bug (petit texte sous la barre)
        self.bug_detail = ttk.Label(self.content, textvariable=self.bug_detail_var, wraplength=920, justify="left", foreground="#555")
        self.bug_detail.pack(fill="x", padx=10, pady=(2, 6))

        # =====================
        # STATUTS (Application / MT5 / Compte Démo / Auto-trading / IA)
        # =====================
        status_frame = ttk.LabelFrame(self.content, text="Statuts")
        status_frame.pack(fill="x", padx=10, pady=(0, 6))

        grid_s = tk.Frame(status_frame)
        grid_s.pack(fill="x", padx=10, pady=6)

        self.app_status = tk.StringVar(value="Application: —")
        self.mt5_status2 = tk.StringVar(value="MT5: —")
        self.mt5_demo_status = tk.StringVar(value="Compte MT5 démo: —")
        self.autotrade_status = tk.StringVar(value="Auto-trading MT5: —")
        self.ia_status2 = tk.StringVar(value="IA: —")
        self.orders_status = tk.StringVar(value="Ordres MT5: envoyés 0 | OK 0 | refusés 0")

        def _add_status_row(r, var):
            lbl = ttk.Label(grid_s, textvariable=var, font=("Segoe UI", 10, "bold"))
            lbl.grid(row=r, column=0, sticky="w", pady=2)
            dot = tk.Canvas(grid_s, width=14, height=14, highlightthickness=0)
            dot.grid(row=r, column=1, padx=6)
            oval = dot.create_oval(2, 2, 12, 12, fill="#bdc3c7", outline="")
            return dot, oval

        self.dot_app2, self.dot_app2_oval = _add_status_row(0, self.app_status)
        self.dot_mt52, self.dot_mt52_oval = _add_status_row(1, self.mt5_status2)
        self.dot_demo, self.dot_demo_oval = _add_status_row(2, self.mt5_demo_status)
        self.dot_autotrade, self.dot_autotrade_oval = _add_status_row(3, self.autotrade_status)
        self.dot_ia2, self.dot_ia2_oval = _add_status_row(4, self.ia_status2)
        self.dot_orders, self.dot_orders_oval = _add_status_row(5, self.orders_status)

        # =====================
        # JOURNAL D'ERREURS (déroulant)
        # =====================
        log_frame = ttk.LabelFrame(self.content, text="Journal (erreurs / alertes)")
        log_frame.pack(fill="x", padx=10, pady=(0, 8))

        self.log_text = tk.Text(log_frame, height=10, wrap="word", state="disabled")
        self.log_text.pack(fill="both", expand=True, padx=6, pady=6)


        # --- Chat IA (API locale, ex: Ollama) ---
        self.llm_enabled = tk.BooleanVar(value=True)
        self.llm_host = tk.StringVar(value="http://localhost:11434")
        self.llm_model = tk.StringVar(value="llama3")
        self.auto_send_errors = tk.BooleanVar(value=False)

        self._llm_queue = queue.Queue()
        self._llm_busy = False
        self._last_error_context = ""

        # === MT5 Compte + Trades (UI) ===
        # Placé au-dessus du Chat IA pour être toujours visible sans déplier une section.
        mt5_panel = ttk.LabelFrame(self, text="MT5 - Compte & Trades")
        mt5_panel.pack(fill="x", padx=10, pady=(0, 8))

        # Vars affichage compte
        self.mt5_balance_var = tk.StringVar(value="—")
        self.mt5_equity_var = tk.StringVar(value="—")
        self.mt5_free_margin_var = tk.StringVar(value="—")
        self.mt5_margin_var = tk.StringVar(value="—")
        self.mt5_profit_var = tk.StringVar(value="—")

        metrics = ttk.Frame(mt5_panel)
        metrics.pack(fill="x", padx=6, pady=(4, 6))
        for col in range(10):
            metrics.grid_columnconfigure(col, weight=1)

        ttk.Label(metrics, text="Balance (€):").grid(row=0, column=0, sticky="w")
        ttk.Label(metrics, textvariable=self.mt5_balance_var).grid(row=0, column=1, sticky="w", padx=(0, 12))

        ttk.Label(metrics, text="Equity (€):").grid(row=0, column=2, sticky="w")
        ttk.Label(metrics, textvariable=self.mt5_equity_var).grid(row=0, column=3, sticky="w", padx=(0, 12))

        ttk.Label(metrics, text="Free margin (€):").grid(row=0, column=4, sticky="w")
        ttk.Label(metrics, textvariable=self.mt5_free_margin_var).grid(row=0, column=5, sticky="w", padx=(0, 12))

        ttk.Label(metrics, text="Margin (€):").grid(row=0, column=6, sticky="w")
        ttk.Label(metrics, textvariable=self.mt5_margin_var).grid(row=0, column=7, sticky="w", padx=(0, 12))

        ttk.Label(metrics, text="Profit flottant (€):").grid(row=0, column=8, sticky="w")
        ttk.Label(metrics, textvariable=self.mt5_profit_var).grid(row=0, column=9, sticky="w")

        lists = ttk.Frame(mt5_panel)
        lists.pack(fill="x", padx=6, pady=(0, 6))

        # Derniers 5 trades
        last_box = ttk.LabelFrame(lists, text="5 derniers trades")
        last_box.pack(side="left", fill="both", expand=True, padx=(0, 6))
        self.mt5_last_tree = ttk.Treeview(
            last_box,
            columns=("time", "symbol", "type", "vol", "profit"),
            show="headings",
            height=5
        )
        self.mt5_last_tree.heading("time", text="Heure")
        self.mt5_last_tree.heading("symbol", text="Symbole")
        self.mt5_last_tree.heading("type", text="Type")
        self.mt5_last_tree.heading("vol", text="Vol")
        self.mt5_last_tree.heading("profit", text="P/L €")
        self.mt5_last_tree.column("time", width=140, anchor="w")
        self.mt5_last_tree.column("symbol", width=80, anchor="w")
        self.mt5_last_tree.column("type", width=70, anchor="w")
        self.mt5_last_tree.column("vol", width=60, anchor="e")
        self.mt5_last_tree.column("profit", width=80, anchor="e")
        y1 = ttk.Scrollbar(last_box, orient="vertical", command=self.mt5_last_tree.yview)
        self.mt5_last_tree.configure(yscrollcommand=y1.set)
        self.mt5_last_tree.pack(side="left", fill="both", expand=True)
        y1.pack(side="right", fill="y")

        # Historique global (scroll)
        hist_box = ttk.LabelFrame(lists, text="Historique global (scroll)")
        hist_box.pack(side="left", fill="both", expand=True)
        self.mt5_hist_tree = ttk.Treeview(
            hist_box,
            columns=("time", "symbol", "type", "vol", "profit"),
            show="headings",
            height=5
        )
        self.mt5_hist_tree.heading("time", text="Heure")
        self.mt5_hist_tree.heading("symbol", text="Symbole")
        self.mt5_hist_tree.heading("type", text="Type")
        self.mt5_hist_tree.heading("vol", text="Vol")
        self.mt5_hist_tree.heading("profit", text="P/L €")
        self.mt5_hist_tree.column("time", width=140, anchor="w")
        self.mt5_hist_tree.column("symbol", width=80, anchor="w")
        self.mt5_hist_tree.column("type", width=70, anchor="w")
        self.mt5_hist_tree.column("vol", width=60, anchor="e")
        self.mt5_hist_tree.column("profit", width=80, anchor="e")
        y2 = ttk.Scrollbar(hist_box, orient="vertical", command=self.mt5_hist_tree.yview)
        self.mt5_hist_tree.configure(yscrollcommand=y2.set)
        self.mt5_hist_tree.pack(side="left", fill="both", expand=True)
        y2.pack(side="right", fill="y")

        # Bouton refresh manuel (utile si MT5/connexion lente)
        btns = ttk.Frame(mt5_panel)
        btns.pack(fill="x", padx=6, pady=(0, 6))
        ttk.Button(btns, text="Rafraîchir MT5", command=self.refresh_mt5_balance_var).pack(side="left")
        ttk.Button(btns, text="Rafraîchir trades", command=self.refresh_mt5_trades_ui).pack(side="left", padx=(6, 0))
        ttk.Button(btns, text="TEST BUY", command=lambda: self.mt5_test_order("BUY")).pack(side="left", padx=(10, 0))
        ttk.Button(btns, text="TEST SELL", command=lambda: self.mt5_test_order("SELL")).pack(side="left", padx=(6, 0))
        chat_frame = ttk.LabelFrame(self, text="Chat IA (local)")
        chat_frame.pack(fill="x", padx=10, pady=(0, 8))

        top = ttk.Frame(chat_frame)
        top.pack(fill="x", padx=6, pady=(4, 0))
        ttk.Checkbutton(top, text="Activer", variable=self.llm_enabled).pack(side="left")
        ttk.Checkbutton(top, text="Auto-envoi erreurs", variable=self.auto_send_errors).pack(side="left", padx=(8, 0))
        ttk.Label(top, text="Host:").pack(side="left", padx=(12, 2))
        ttk.Entry(top, textvariable=self.llm_host, width=26).pack(side="left")
        ttk.Label(top, text="Model:").pack(side="left", padx=(8, 2))
        ttk.Entry(top, textvariable=self.llm_model, width=14).pack(side="left")

        btns = ttk.Frame(chat_frame)
        btns.pack(fill="x", padx=6, pady=4)
        ttk.Button(btns, text="Envoyer dernier log", command=self._chat_send_last_error).pack(side="left")
        ttk.Button(btns, text="Auto-patch (proposer)", command=self._chat_autopatch).pack(side="left", padx=(6, 0))

        self.chat_text = tk.Text(chat_frame, height=8, wrap="word", state="disabled")
        self.chat_text.pack(fill="both", expand=True, padx=6, pady=(0, 6))

        entry_row = ttk.Frame(chat_frame)
        entry_row.pack(fill="x", padx=6, pady=(0, 6))
        self.chat_entry = ttk.Entry(entry_row)
        self.chat_entry.pack(side="left", fill="x", expand=True)
        ttk.Button(entry_row, text="Envoyer", command=self._chat_send_user).pack(side="left", padx=(6, 0))
        self.chat_entry.bind("<Return>", lambda e: self._chat_send_user())

        self.after(200, self._llm_poll_queue)

        self.log_messages = []
        self.orders_sent = 0
        self.orders_ok = 0
        self.orders_refused = 0
        # Debug / diag
        self.debug_mode = tk.BooleanVar(value=False)
        self._last_debug_ts = 0.0
        self._debug_heartbeat_sec = 10.0  # log debug toutes les X secondes quand activé
        # Cache trade_allowed (évite faux négatifs intermittents)
        self._trade_allowed_last_true_ts = 0.0
        self._trade_allowed_cached = False
        # Setup gate
        self.setup_strict = tk.BooleanVar(value=True)
        self.setup_fallback_conf_min = tk.IntVar(value=55)  # fallback permissif
        self.setup_fallback_risk_base = tk.IntVar(value=60)
        self.setup_fallback_risk_high = tk.IntVar(value=75)
        self.setup_fallback_ia_high = tk.DoubleVar(value=0.60)
        self.setup_fallback_auto_risk_by_ia = tk.BooleanVar(value=True)
        # Régime de marché (palier 4 light)
        self.regime_auto = tk.BooleanVar(value=True)
        self.regime_trend_bonus_risk = tk.IntVar(value=10)   # +10 tolérance risque si trend aligné
        self.regime_trend_ia_discount = tk.DoubleVar(value=0.02)  # baisse IA high en trend aligné
        self.regime_slope_thr = tk.DoubleVar(value=0.00008)  # seuil pente EMA sur TF tendance


# =====================
        # UI - TOP
        # =====================
        top = ttk.LabelFrame(self.content, text="Mode simple")
        top.pack(fill="x", padx=10, pady=8)

        r1 = tk.Frame(top); r1.pack(fill="x", padx=10, pady=6)
        ttk.Label(r1, text="Symbole:").pack(side="left")
        ttk.Combobox(r1, textvariable=self.symbol, values=SYMBOLS, state="readonly", width=12).pack(side="left", padx=6)
        ttk.Label(r1, text="TF Entrée:").pack(side="left", padx=(14, 0))
        ttk.Combobox(r1, textvariable=self.tf_signal, values=list(TF_MAP.keys()), state="readonly", width=7).pack(side="left", padx=6)
        ttk.Label(r1, text="TF Tendance:").pack(side="left", padx=(14, 0))
        ttk.Combobox(r1, textvariable=self.tf_context, values=list(TF_MAP.keys()), state="readonly", width=9).pack(side="left", padx=6)

        r3 = tk.Frame(top); r3.pack(fill="x", padx=10, pady=(0, 6))
        r4 = tk.Frame(top); r4.pack(fill="x", padx=10, pady=(0, 6))
        ttk.Checkbutton(r3, text="AUTO (choisit BUY/SELL)", variable=self.auto_mode).pack(side="left")
        ttk.Checkbutton(r3, text="🧠 IA ON", variable=self.ia_on).pack(side="left", padx=(12, 0))
        ttk.Checkbutton(r3, text="Setup strict", variable=self.setup_strict).pack(side="left", padx=(12, 0))
        ttk.Label(r3, text="Conf min:").pack(side="left", padx=(12, 2))
        ttk.Entry(r3, width=4, textvariable=self.setup_fallback_conf_min).pack(side="left")

        ttk.Checkbutton(r3, text="Auto risk/IA", variable=self.setup_fallback_auto_risk_by_ia).pack(side="left", padx=(12, 0))
        ttk.Label(r3, text="Risk base:").pack(side="left", padx=(12, 2))
        ttk.Entry(r3, width=4, textvariable=self.setup_fallback_risk_base).pack(side="left")
        ttk.Label(r3, text="Risk high:").pack(side="left", padx=(12, 2))
        ttk.Entry(r3, width=4, textvariable=self.setup_fallback_risk_high).pack(side="left")
        ttk.Label(r3, text="IA high:").pack(side="left", padx=(12, 2))
        ttk.Entry(r3, width=5, textvariable=self.setup_fallback_ia_high).pack(side="left")
        ttk.Checkbutton(r3, text="Régime auto", variable=self.regime_auto).pack(side="left", padx=(12, 0))
        ttk.Label(r3, text="Bonus risk:").pack(side="left", padx=(12, 2))
        ttk.Entry(r3, width=3, textvariable=self.regime_trend_bonus_risk).pack(side="left")
        ttk.Label(r3, text="IA-:").pack(side="left", padx=(12, 2))
        ttk.Entry(r3, width=4, textvariable=self.regime_trend_ia_discount).pack(side="left")
        ttk.Label(r3, text="Seuil IA:").pack(side="left", padx=(10, 0))
        ttk.Entry(r3, textvariable=self.ia_threshold_var, width=6).pack(side="left", padx=6)
        ttk.Label(r3, text="Delta:").pack(side="left", padx=(6, 0))
        ttk.Entry(r3, textvariable=self.ia_delta_var, width=6).pack(side="left", padx=6)
        ttk.Checkbutton(r4, text="🤖 Robot ON (simulation)", variable=self.robot_on).pack(side="left", padx=(16, 0))
        ttk.Checkbutton(r4, text="💰 TRADING RÉEL MT5", variable=self.live_mode).pack(side="left", padx=(12, 0))
        ttk.Checkbutton(r4, text="Debug (logs)", variable=self.debug_mode).pack(side="left", padx=(12, 0))
        ttk.Label(r4, text="Mode IA:").pack(side="left", padx=(14, 4))
        ttk.Combobox(r4, textvariable=self.ia_mode, values=IA_MODES, state="readonly", width=10).pack(side="left")
        ttk.Checkbutton(r4, text="🧭 Auto IA (K=4)", variable=self.ia_auto_cluster_k4).pack(side="left", padx=(12, 0))
        ttk.Label(r4, text="K4:").pack(side="left", padx=(12, 2))
        ttk.Label(r4, textvariable=self.regime_cluster_var, width=2).pack(side="left")
        ttk.Label(r4, text="→").pack(side="left", padx=(6, 2))
        ttk.Label(r4, textvariable=self.regime_mode_var, width=10).pack(side="left")

        ttk.Button(r3, text="🛑 Stop trade robot", command=self.stop_robot_trade).pack(side="left", padx=(16, 0))
        ttk.Label(r3, text=f"Fichier LIVE: {ROBOT_CSV_PATH.name}", foreground="#555").pack(side="left", padx=(12, 0))

        pad = {"padx": 10, "pady": 6}
        # ✅ Affiche le gain/perte actuel du robot (simulation) quand il est en trade
        self.lbl_price = ttk.Label(self.content, text="PnL robot (démo): —", font=("Segoe UI", 14)); self.lbl_price.pack(**pad)

        # ✅ On garde seulement ces 2 infos utiles pour le robot (démo)
        self.lbl_risk = ttk.Label(self.content, text="Risque (démo): ...", font=("Segoe UI", 12)); self.lbl_risk.pack(**pad)
        self.lbl_conf = ttk.Label(self.content, text="Confiance (démo): ...", font=("Segoe UI", 12)); self.lbl_conf.pack(**pad)
        self.lbl_ia = ttk.Label(self.content, text="IA: —", font=("Segoe UI", 12)); self.lbl_ia.pack(**pad)

        # =====================
        # COMPTE ROBOT
        # =====================
        robot_sec = CollapsibleSection(self.content, title="Robot / Simulation / MT5", expanded=True)
        robot_sec.pack(fill="x", padx=6, pady=4)
        robot_frame = ttk.LabelFrame(robot_sec.body, text="Compte Robot (simulation)")
        grid_r = tk.Frame(robot_frame)
        grid_r.pack(fill="x", padx=10, pady=8)

        def add_robot_row(r, label, var, hint=""):
            ttk.Label(grid_r, text=label).grid(row=r, column=0, sticky="w", padx=6, pady=3)
            ttk.Entry(grid_r, textvariable=var, width=10).grid(row=r, column=1, sticky="w", padx=6, pady=3)
            ttk.Label(grid_r, text=hint, foreground="#555").grid(row=r, column=2, sticky="w")

        add_robot_row(0, "Capital robot (départ):", self.robot_balance_start_var, "ex: 1000")
        add_robot_row(1, "Risque robot (%):", self.robot_riskpct_var, "ex: 1")
        add_robot_row(2, "Objectif robot (%):", self.robot_goalpct_var, "ex: 5")
        # ===== Risque dynamique (IA) =====
        dyn_frame = ttk.LabelFrame(robot_frame, text="Risque dynamique (IA) – taille de lot adaptative")
        dyn_frame.pack(fill="x", padx=10, pady=(6, 8))

        dyn_grid = tk.Frame(dyn_frame)
        dyn_grid.pack(fill="x", padx=10, pady=8)

        ttk.Checkbutton(dyn_grid, text="Activer le risque dynamique (IA)", variable=self.dyn_risk_on).grid(row=0, column=0, sticky="w", padx=6, pady=3, columnspan=3)

        ttk.Label(dyn_grid, text="Risque min (%):").grid(row=1, column=0, sticky="w", padx=6, pady=3)
        ttk.Entry(dyn_grid, textvariable=self.dyn_risk_min_var, width=10).grid(row=1, column=1, sticky="w", padx=6, pady=3)
        ttk.Label(dyn_grid, text="ex: 0.5", foreground="#555").grid(row=1, column=2, sticky="w")

        ttk.Label(dyn_grid, text="Risque max (%):").grid(row=2, column=0, sticky="w", padx=6, pady=3)
        ttk.Entry(dyn_grid, textvariable=self.dyn_risk_max_var, width=10).grid(row=2, column=1, sticky="w", padx=6, pady=3)
        ttk.Label(dyn_grid, text="ex: 2.0", foreground="#555").grid(row=2, column=2, sticky="w")

        ttk.Label(dyn_grid, text="Seuil proba min (%):").grid(row=3, column=0, sticky="w", padx=6, pady=3)
        ttk.Entry(dyn_grid, textvariable=self.dyn_risk_pmin_var, width=10).grid(row=3, column=1, sticky="w", padx=6, pady=3)
        ttk.Label(dyn_grid, text="en dessous → risque min", foreground="#555").grid(row=3, column=2, sticky="w")

        ttk.Label(dyn_grid, text="Courbe (expo):").grid(row=4, column=0, sticky="w", padx=6, pady=3)
        ttk.Entry(dyn_grid, textvariable=self.dyn_risk_expo_var, width=10).grid(row=4, column=1, sticky="w", padx=6, pady=3)
        ttk.Label(dyn_grid, text="ex: 1.5 (plus grand = plus conservateur)", foreground="#555").grid(row=4, column=2, sticky="w")

        # ---- Compte MT5 (démo/réel) + réglages ----
        live_frame = ttk.LabelFrame(robot_frame, text="Compte MT5 (démo / réel)")
        live_frame.pack(fill="x", padx=10, pady=(0, 8))

        grid_l = tk.Frame(live_frame)
        grid_l.pack(fill="x", padx=10, pady=8)

        ttk.Label(grid_l, text="Capital MT5 (auto):").grid(row=0, column=0, sticky="w", padx=6, pady=3)
        ttk.Label(grid_l, textvariable=self.mt5_balance_var, font=("Segoe UI", 10, "bold")).grid(row=0, column=1, sticky="w", padx=6, pady=3)
        ttk.Label(grid_l, text="(ex: 200€ en démo)", foreground="#555").grid(row=0, column=2, sticky="w")

        ttk.Label(grid_l, text="Risque MT5 (%):").grid(row=1, column=0, sticky="w", padx=6, pady=3)
        ttk.Entry(grid_l, textvariable=self.live_riskpct_var, width=10).grid(row=1, column=1, sticky="w", padx=6, pady=3)
        ttk.Label(grid_l, text="ex: 0.5", foreground="#555").grid(row=1, column=2, sticky="w")

        ttk.Label(grid_l, text="Objectif MT5 (%):").grid(row=2, column=0, sticky="w", padx=6, pady=3)
        ttk.Entry(grid_l, textvariable=self.live_goalpct_var, width=10).grid(row=2, column=1, sticky="w", padx=6, pady=3)
        ttk.Label(grid_l, text="ex: 5", foreground="#555").grid(row=2, column=2, sticky="w")

        btns = tk.Frame(robot_frame); btns.pack(fill="x", padx=10, pady=(0, 6))
        ttk.Button(btns, text="Reset Compte Robot (sans effacer l'historique)", command=self.reset_robot_account).pack(side="left")

        self.lbl_robot_account = ttk.Label(robot_frame, text="Robot compte: —", font=("Segoe UI", 10))
        self.lbl_robot_account.pack(anchor="w", padx=10, pady=(4, 2))

        hist_frame = ttk.LabelFrame(robot_frame, text="Historique Robot (trades terminés)")
        hist_frame.pack(fill="x", padx=10, pady=(6, 8))

        self.robot_hist = ttk.Treeview(hist_frame, columns=("time", "res", "pnl"), show="headings", height=10)
        self.robot_hist.heading("time", text="Heure")
        self.robot_hist.heading("res", text="Résultat")
        self.robot_hist.heading("pnl", text="Gain (€)")

        self.robot_hist.column("time", width=130, anchor="w")
        self.robot_hist.column("res", width=120, anchor="center")
        self.robot_hist.column("pnl", width=110, anchor="e")

        self.robot_hist.pack(side="left", fill="both", expand=True, padx=(6, 0), pady=6)

        hist_scroll = ttk.Scrollbar(hist_frame, orient="vertical", command=self.robot_hist.yview)
        hist_scroll.pack(side="right", fill="y", padx=6, pady=6)
        self.robot_hist.configure(yscrollcommand=hist_scroll.set)

        
        
        # =====================
        # MT5 - Historique trades (réel)
        # =====================
        mt5_hist_frame = ttk.LabelFrame(robot_frame, text="Historique MT5 (trades réels)")
        mt5_hist_frame.pack(fill="both", expand=True, padx=6, pady=(6, 6))
        mt5_hist_frame.columnconfigure(0, weight=1)

        # 5 derniers trades (sans scrollbar)
        last5_frame = ttk.Frame(mt5_hist_frame)
        last5_frame.grid(row=0, column=0, sticky="nsew", padx=6, pady=(6, 4))
        ttk.Label(last5_frame, text="5 derniers trades :", font=("Segoe UI", 10, "bold")).grid(row=0, column=0, sticky="w")

        self.mt5_last5_tree = ttk.Treeview(
            last5_frame,
            columns=("time", "symbol", "side", "vol", "pnl"),
            show="headings",
            height=5
        )
        for col, w, anchor in [
            ("time", 120, "w"),
            ("symbol", 70, "w"),
            ("side", 60, "center"),
            ("vol", 60, "e"),
            ("pnl", 110, "e"),
        ]:
            self.mt5_last5_tree.heading(col, text=col.upper())
            self.mt5_last5_tree.column(col, width=w, anchor=anchor, stretch=False)
        self.mt5_last5_tree.grid(row=1, column=0, sticky="nsew", pady=(4, 0))
        last5_frame.columnconfigure(0, weight=1)

        # Historique complet (5 visibles + scrollbar)
        all_frame = ttk.Frame(mt5_hist_frame)
        all_frame.grid(row=1, column=0, sticky="nsew", padx=6, pady=(6, 6))
        ttk.Label(all_frame, text="Historique global :", font=("Segoe UI", 10, "bold")).grid(row=0, column=0, sticky="w")

        self.mt5_all_tree = ttk.Treeview(
            all_frame,
            columns=("time", "symbol", "side", "vol", "pnl"),
            show="headings",
            height=5
        )
        for col, w, anchor in [
            ("time", 120, "w"),
            ("symbol", 70, "w"),
            ("side", 60, "center"),
            ("vol", 60, "e"),
            ("pnl", 110, "e"),
        ]:
            self.mt5_all_tree.heading(col, text=col.upper())
            self.mt5_all_tree.column(col, width=w, anchor=anchor, stretch=False)

        mt5_scroll = ttk.Scrollbar(all_frame, orient="vertical", command=self.mt5_all_tree.yview)
        self.mt5_all_tree.configure(yscrollcommand=mt5_scroll.set)
        self.mt5_all_tree.grid(row=1, column=0, sticky="nsew", pady=(4, 0))
        mt5_scroll.grid(row=1, column=1, sticky="ns", pady=(4, 0))
        all_frame.columnconfigure(0, weight=1)

# =====================
        # BACKTEST DATASET (week-end)
        # =====================
        bt_frame = ttk.LabelFrame(self.content, text="Backtest Dataset (week-end / marché fermé)")
        bt_frame.pack(fill="x", padx=10, pady=8)

        bt_grid = tk.Frame(bt_frame)
        bt_grid.pack(fill="x", padx=10, pady=8)

        def add_bt_row(r, label, var, hint=""):
            ttk.Label(bt_grid, text=label).grid(row=r, column=0, sticky="w", padx=6, pady=3)
            ttk.Entry(bt_grid, textvariable=var, width=10).grid(row=r, column=1, sticky="w", padx=6, pady=3)
            ttk.Label(bt_grid, text=hint, foreground="#555").grid(row=r, column=2, sticky="w")

        add_bt_row(0, "Historique (jours):", self.bt_days_back_var, "ex: 30 / 90 / 180")
        add_bt_row(1, "Max trades:", self.bt_max_trades_var, "limite de lignes générées")
        add_bt_row(2, "Pas (bougies):", self.bt_step_var, "ex: 3 / 5 / 10 (plus grand = plus rapide)")
        add_bt_row(2, "Max bougies (TP/SL):", self.bt_max_forward_var, "ex: 300-800 (plus petit = plus rapide)")

        bt_btns = tk.Frame(bt_frame); bt_btns.pack(fill="x", padx=10, pady=(0, 6))
        ttk.Button(bt_btns, text="Générer Dataset (CSV)", command=self.start_backtest).pack(side="left")
        ttk.Button(bt_btns, text="Ouvrir dernier CSV", command=self.open_last_backtest_csv).pack(side="left", padx=8)
        ttk.Label(bt_btns, textvariable=self.bt_status_var, foreground="#333").pack(side="left", padx=12)

# Robot status
        self.lbl_robot = ttk.Label(self.content, text="Robot: —", font=("Segoe UI", 11))
        self.lbl_robot.pack(padx=10, pady=(0, 6))

        self.lbl_status = ttk.Label(self.content, text="", font=("Segoe UI", 9), wraplength=920, justify="left")
        self.lbl_status.pack(padx=10, pady=(0, 10))

        ensure_robot_csv()

        # ✅ Charger les stats depuis CSV (après démarrage)
        self.load_robot_from_csv()
        self.refresh_robot_account_label()
        self.refresh_robot_history_ui()

        # ✅ Reprendre un trade si coupure
        self.try_recover_open_trade()

        self.after(200, self.loop)

    def set_pos(self, p):
        self.position = p

    def current_pip_size(self):
        override = self.pipsize_override.get().strip()
        return safe_float(override, pip_size(self.symbol.get())) if override else pip_size(self.symbol.get())

    # =====================
    # MT5 : capital (auto)
    # =====================
    def _mt5_value_to_eur(self, value: float, currency: str):
        """Retourne (valeur_convertie, suffix). Si conversion impossible, garde la devise d'origine."""
        try:
            cur = (currency or "").upper().strip()
            if cur == "EUR" or cur == "":
                return float(value), "€"
            # Cas courant : compte en USD -> EUR via EURUSD
            if cur == "USD":
                tick = None
                for sym in ("EURUSD", "EURUSD.", "EURUSDm", "EURUSDpro", "EURUSD-ECN"):
                    try:
                        t = mt5.symbol_info_tick(sym)
                        if t is not None:
                            tick = t
                            break
                    except Exception:
                        continue
                if tick is not None:
                    rate = float(getattr(tick, "bid", 0.0) or 0.0)
                    if rate > 0:
                        return float(value) / rate, "€"
            return float(value), cur
        except Exception:
            return float(value), (currency or "").upper() or "—"

    def refresh_mt5_balance_var(self):
        """Rafraîchit l'encart MT5 Compte (Balance/Equity/Margins/Profit)."""
        try:
            if not mt5_ensure_initialized():
                self.mt5_balance_var.set("—")
                self.mt5_equity_var.set("—")
                self.mt5_free_margin_var.set("—")
                self.mt5_margin_var.set("—")
                self.mt5_profit_var.set("—")
                return

            # force le voyant MT5 sur ON
            try:
                self.mt5_connected.set(True)
            except Exception:
                pass

            info = mt5.account_info()
            if info is None:
                self.mt5_balance_var.set("—")
                self.mt5_equity_var.set("—")
                self.mt5_free_margin_var.set("—")
                self.mt5_margin_var.set("—")
                self.mt5_profit_var.set("—")
                return

            # MT5 renvoie déjà dans la devise du compte (souvent EUR)
            self.mt5_balance_var.set(f"{float(info.balance):,.2f}".replace(',', ' '))
            self.mt5_equity_var.set(f"{float(info.equity):,.2f}".replace(',', ' '))
            self.mt5_free_margin_var.set(f"{float(info.margin_free):,.2f}".replace(',', ' '))
            self.mt5_margin_var.set(f"{float(info.margin):,.2f}".replace(',', ' '))
            self.mt5_profit_var.set(f"{float(info.profit):,.2f}".replace(',', ' '))
        except Exception as e:
            self.boot_log(f"[MT5] refresh compte: {e}")

    def refresh_mt5_trades_ui(self, days: int = 60, max_rows: int = 400):
        """Rafraîchit les tables: 5 derniers trades + historique scroll."""
        try:
            if not mt5_ensure_initialized():
                return

            from datetime import datetime, timedelta
            now = datetime.now()
            since = now - timedelta(days=int(days))

            deals = mt5.history_deals_get(since, now)
            if deals is None:
                deals = []

            # Filtrer les trades clôturés (entry OUT) si dispo
            closed = []
            for d in deals:
                try:
                    if hasattr(mt5, 'DEAL_ENTRY_OUT') and getattr(d, 'entry', None) != mt5.DEAL_ENTRY_OUT:
                        continue
                except Exception:
                    pass
                closed.append(d)

            closed.sort(key=lambda x: getattr(x, 'time', 0), reverse=True)

            def fmt_time(ts):
                try:
                    return datetime.fromtimestamp(int(ts)).strftime('%Y-%m-%d %H:%M:%S')
                except Exception:
                    return str(ts)

            def fmt_type(d):
                t = getattr(d, 'type', None)
                if t == getattr(mt5, 'DEAL_TYPE_BUY', -999):
                    return 'BUY'
                if t == getattr(mt5, 'DEAL_TYPE_SELL', -999):
                    return 'SELL'
                return str(t)

            # clear
            for it in self.mt5_last_tree.get_children():
                self.mt5_last_tree.delete(it)
            for it in self.mt5_hist_tree.get_children():
                self.mt5_hist_tree.delete(it)

            # last 5
            for d in closed[:5]:
                self.mt5_last_tree.insert('', 'end', values=(
                    fmt_time(getattr(d, 'time', 0)),
                    getattr(d, 'symbol', ''),
                    fmt_type(d),
                    f"{float(getattr(d, 'volume', 0.0)):.2f}",
                    f"{float(getattr(d, 'profit', 0.0)):+.2f}",
                ))

            # global (limit)
            for d in closed[:int(max_rows)]:
                self.mt5_hist_tree.insert('', 'end', values=(
                    fmt_time(getattr(d, 'time', 0)),
                    getattr(d, 'symbol', ''),
                    fmt_type(d),
                    f"{float(getattr(d, 'volume', 0.0)):.2f}",
                    f"{float(getattr(d, 'profit', 0.0)):+.2f}",
                ))

        except Exception as e:
            self.boot_log(f"[MT5] refresh trades: {e}")
    def mt5_test_order(self, side: str = 'BUY'):
        """Test BUY/SELL: trace tout le chemin MT5 et capture les exceptions."""
        import traceback
        try:
            try:
                import MetaTrader5 as mt5
            except Exception as e:
                self.add_log(f"[TEST] MT5 import error: {e}")
                return

            symbol = self.symbol.get().replace('/', '') if hasattr(self, 'symbol') else 'EURUSD'
            live = bool(tk_bool(self.live_mode.get())) if hasattr(self, 'live_mode') else False
            self.add_log(f"[TEST] >>> mt5_test_order side={side} symbol={symbol} live={live}")

            if not mt5_ensure_initialized():
                self.add_log(f"[TEST] MT5 initialize failed: {mt5.last_error()}")
                return

            ti = mt5.terminal_info()
            if ti is not None:
                self.add_log(f"[TEST] terminal_info: connected={getattr(ti,'connected',None)} trade_allowed={getattr(ti,'trade_allowed',None)}")

            acc = mt5.account_info()
            if acc is None:
                self.add_log(f"[TEST] MT5 account_info None: {mt5.last_error()}")
                return
            self.add_log(f"[TEST] account: login={getattr(acc,'login',None)} balance={getattr(acc,'balance',None)} equity={getattr(acc,'equity',None)}")

            if not mt5.symbol_select(symbol, True):
                self.add_log(f"[TEST] symbol_select failed for {symbol}: {mt5.last_error()}")
                return

            info = mt5.symbol_info(symbol)
            if info is None:
                self.add_log(f"[TEST] symbol_info None for {symbol}: {mt5.last_error()}")
                return
            tick = mt5.symbol_info_tick(symbol)
            if tick is None:
                self.add_log(f"[TEST] symbol_info_tick None for {symbol}: {mt5.last_error()}")
                return

            vol = float(getattr(info, 'volume_min', 0.01) or 0.01)
            price = float(tick.ask) if side == 'BUY' else float(tick.bid)
            order_type = mt5.ORDER_TYPE_BUY if side == 'BUY' else mt5.ORDER_TYPE_SELL
            request_base = {
                'action': mt5.TRADE_ACTION_DEAL,
                'symbol': symbol,
                'volume': float(vol),
                'type': order_type,
                'price': float(price),
                'deviation': 20,
                'magic': 202603,
                'comment': f'TEST_{side}',
                'type_time': mt5.ORDER_TIME_GTC,
            }

            filling, chk = choose_supported_filling_mode(symbol, request_base)
            request = dict(request_base)
            request['type_filling'] = filling
            self.add_log(f"[TEST] Filling OK: {filling}")
            self.add_log(f"[TEST] request: {request}")

            if not live:
                self.add_log(f"[TEST] order_check {side} {symbol} vol={vol:.2f} -> {chk}")
                return

            res = mt5.order_send(request)
            self.add_log(f"[TEST] order_send {side} {symbol} vol={vol:.2f} -> retcode={getattr(res,'retcode',None)} comment={getattr(res,'comment',None)}")
            self.add_log(f"[TEST] result={res}")
        except Exception as e:
            self.add_log(f"[TEST] EXCEPTION in mt5_test_order({side}): {e}")
            self.add_log(traceback.format_exc())


    def set_dot2(self, canvas, oval, state: str):
        colors = {"green": "#2ecc71", "orange": "#f39c12", "red": "#e74c3c", "grey": "#bdc3c7"}
        try:
            canvas.itemconfig(oval, fill=colors.get(state, "#bdc3c7"))
        except Exception:
            pass


    def boot_log(self, message: str, level: str = "info"):
        """Log safe during startup (before widgets are ready)."""
        try:
            self.add_log(message, level)
        except Exception:
            try:
                print(f"[{level.upper()}] {message}")
            except Exception:
                pass
    def add_log(self, message: str, level: str = "info"):
        # level: info / warning / error
        ts = datetime.now().strftime("%H:%M:%S")
        prefix = {"info": "ℹ️", "warning": "🟠", "error": "🔴"}.get(level, "ℹ️")
        line = f"[{ts}] {prefix} {message}"

        # mémorise automatiquement le dernier blocage/erreur pour le chat IA
        try:
            msg = str(message).strip()
            if msg.startswith("BLOCK") or ("Traceback" in msg) or ("Exception" in msg) or ("NameError" in msg) or ("SyntaxError" in msg) or ("UnboundLocalError" in msg) or ("AttributeError" in msg):
                self._last_error_context = msg
                if getattr(self, "auto_send_errors", None) and self.auto_send_errors.get():
                    # envoi auto au LLM (sans bloquer l'UI)
                    self._chat_append("app", msg)
                    self._llm_send_async(
                        "Analyse ce blocage/erreur et donne une action concrète (1-2 étapes).\n\n" + msg,
                        system_hint="Tu es l'assistant technique intégré à une application Python Tkinter de trading MT5 (MetaTrader5). Réponds en FR, très concret et actionnable. NE PAS inventer (pas de réglementations/AMF, pas de produit fictif comme 'Tradi'). Si une info manque, dis-le et propose comment la vérifier dans le code/logs. Priorité: diagnostiquer l'erreur affichée et proposer 1-3 étapes ou un patch minimal. Tu diagnostiques des logs/erreurs: donne une action concrète (1-2 étapes)."
                    )
        except Exception:
            pass

        try:
            # évite le spam: ne répète pas 10 fois la même ligne d'affilée
            if self.log_messages and self.log_messages[-1] == line:
                return
            self.log_messages.append(line)
            self.log_messages = self.log_messages[-80:]

            self.log_text.config(state="normal")
            self.log_text.delete("1.0", tk.END)
            self.log_text.insert(tk.END, "\n".join(self.log_messages) + "\n")
            self.log_text.config(state="disabled")
            self.log_text.see(tk.END)
        except Exception:
            pass


    # =====================
    # PnL instantané (robot simulation)
    # =====================
    def log(self, msg: str):
        """Alias de compatibilité: certains callbacks utilisent self.log."""
        self.add_log(str(msg))

    def demo_unrealized_pnl_eur(self, price_now: float):
        """Retourne (pnl_eur, pips) du trade démo en cours, sinon (None, None)."""
        if self.robot_trade is None:
            return None, None
        try:
            side = self.robot_trade.get("side", "")
            entry = float(self.robot_trade.get("entry_price", 0.0))
            pip_sz = float(self.robot_trade.get("pip_size", self.current_pip_size()))
            pip_value_1lot = float(self.robot_trade.get("pip_value_1lot", safe_float(self.pipvalue_var.get(), 10.0)))
            lots = float(self.robot_trade.get("lots", 0.0))

            move = (float(price_now) - entry)
            if side == "SELL":
                move = -move
            pips = move / (pip_sz + 1e-12)
            pnl = lots * pips * pip_value_1lot
            return float(pnl), float(pips)
        except Exception:
            return None, None

    # =====================
    # CSV -> stats + historique
    # =====================
    def load_robot_from_csv(self):
        if not ROBOT_CSV_PATH.exists():
            return

        # évite de relire inutilement
        try:
            mtime = ROBOT_CSV_PATH.stat().st_mtime
            if mtime == self.last_csv_mtime and self.robot_trades > 0:
                return
            self.last_csv_mtime = mtime
        except Exception:
            pass

        delim = detect_csv_delimiter(ROBOT_CSV_PATH)
        start_balance = safe_float(self.robot_balance_start_var.get(), 1000.0)

        profit_total = 0.0
        trades = 0
        wins = 0
        last_balance_after = None
        history = []

        try:
            with open(ROBOT_CSV_PATH, "r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f, delimiter=delim)

                for row in reader:
                    # on accepte les anciens fichiers : si la colonne "result" n'existe pas,
                    # on saute la ligne (elle ne peut pas être un trade terminé fiable)
                    res = (row.get("result") or "").strip().upper()
                    pnl = safe_float(row.get("pnl_est", ""), None)

                    # si pnl absent mais robot_balance_after existe, on calcule pnl via balance_before/after
                    if pnl is None:
                        b0 = safe_float(row.get("robot_balance_before", ""), None)
                        b1 = safe_float(row.get("robot_balance_after", ""), None)
                        if isinstance(b0, (int, float)) and isinstance(b1, (int, float)):
                            pnl = float(b1 - b0)

                    # ✅ historique : only closed trades (TP/SL/ABANDON)
                    if res in ("TP", "SL", "ABANDON") and pnl is not None:
                        trades += 1
                        profit_total += float(pnl)
                        if float(pnl) > 0:
                            wins += 1

                        t = (row.get("ts_close") or row.get("ts_open") or "").strip()
                        if len(t) >= 19:
                            t = t[11:19]
                        history.append({
                            "time": t if t else datetime.now().strftime("%H:%M:%S"),
                            "result": res,
                            "pnl": float(pnl),
                        })

                    bal_after_str = (row.get("robot_balance_after") or "").strip()
                    if bal_after_str != "":
                        last_balance_after = safe_float(bal_after_str, None)

        except Exception:
            return

        self.robot_profit = float(profit_total)
        self.robot_trades = int(trades)
        self.robot_wins = int(wins)

        if isinstance(last_balance_after, (int, float)):
            self.robot_balance = float(last_balance_after)
        else:
            self.robot_balance = float(start_balance + profit_total)

        self.robot_history = history

    # =====================
    # Reprise après coupure
    # =====================
    def try_recover_open_trade(self):
        t = load_open_trade_state()
        if not t:
            return

        # Récupère un trade "en cours"
        self.robot_trade = dict(t)
        self.robot_trade.setdefault("mfe_pips", 0.0)
        self.robot_trade.setdefault("mae_pips", 0.0)
        self.robot_trade.setdefault("_best_move_pips", float(self.robot_trade.get("mfe_pips", 0.0) or 0.0))
        self.robot_trade.setdefault("_worst_move_pips", -float(self.robot_trade.get("mae_pips", 0.0) or 0.0))

        self.lbl_robot.config(text="Robot: trade récupéré après coupure ✅ (vérification SL/TP...)")

    def attempt_reconcile_open_trade(self):
        """Si on a un trade en cours récupéré et que TP/SL a été touché pendant l'arrêt, on clôture."""
        if not self.robot_trade or not self.mt5_symbol:
            return

        ts_open_str = self.robot_trade.get("ts_open", "")
        try:
            ts_open = datetime.fromisoformat(ts_open_str)
        except Exception:
            return

        now_dt = datetime.now()
        df = fetch_ohlc_range_df(self.mt5_symbol, mt5.TIMEFRAME_M1, ts_open, now_dt)
        if df is None or len(df) == 0:
            return

        side = self.robot_trade.get("side", "BUY")
        sl = float(self.robot_trade.get("sl_price", 0.0))
        tp = float(self.robot_trade.get("tp_price", 0.0))

        if sl <= 0 or tp <= 0:
            return

        # ✅ Détection solide : on vérifie les highs/lows, pas seulement le "dernier prix"
        if side == "BUY":
            hit_sl_any = (df["low"] <= sl).any()
            hit_tp_any = (df["high"] >= tp).any()
        else:
            hit_sl_any = (df["high"] >= sl).any()
            hit_tp_any = (df["low"] <= tp).any()

        if not (hit_sl_any or hit_tp_any):
            return

        # si les deux touchés : choix prudent = SL
        if hit_sl_any and hit_tp_any:
            self.force_close_trade(result="SL", close_price=sl, reason="Coupure: SL/TP touchés -> SL par prudence")
            return

        if hit_tp_any:
            self.force_close_trade(result="TP", close_price=tp, reason="Coupure: TP touché")
        else:
            self.force_close_trade(result="SL", close_price=sl, reason="Coupure: SL touché")

    # =====================
    # Compte robot / UI
    # =====================
    def reset_robot_account(self):
        """
        ✅ Reset le capital + les stats,
        MAIS conserve l'historique visuel.
        """
        if self.robot_trade is not None:
            self.lbl_robot.config(text="Robot: impossible de reset pendant un trade en cours.")
            return

        self.robot_balance = safe_float(self.robot_balance_start_var.get(), 1000.0)
        self.robot_trades = 0
        self.robot_wins = 0
        self.robot_profit = 0.0

        self.refresh_robot_account_label()
        self.lbl_robot.config(text="Robot: compte reset ✅ (historique conservé)")

    def refresh_robot_account_label(self):
        winrate = (self.robot_wins / self.robot_trades) * 100 if self.robot_trades > 0 else 0.0
        self.lbl_robot_account.config(
            text=(
                f"Robot compte | Gain total (€): {self.robot_profit:.2f} | "
                f"Capital: {self.robot_balance:.2f} | "
                f"Trades: {self.robot_trades} | Winrate: {winrate:.1f}%"
            )
        )

    def refresh_robot_history_ui(self):
        for iid in self.robot_hist.get_children():
            self.robot_hist.delete(iid)

        for it in reversed(self.robot_history[-self.robot_history_max:]):
            t = it.get("time", "")
            res = it.get("result", "")
            pnl = it.get("pnl", 0.0)
            pnl_txt = f"{pnl:+.2f}"
            self.robot_hist.insert("", "end", values=(t, res, pnl_txt))

    def add_robot_history(self, ts_close: datetime, result: str, pnl: float):
        self.robot_history.append({
            "time": ts_close.strftime("%H:%M:%S"),
            "result": result,
            "pnl": float(pnl),
        })
        self.refresh_robot_history_ui()

    def update_robot_account(self, pnl):
        self.robot_trades += 1
        self.robot_profit += pnl
        self.robot_balance += pnl
        if pnl > 0:
            self.robot_wins += 1
        self.refresh_robot_account_label()
    def dyn_risk_pct_from_prob(self, prob: float, mode: str = "robot"):
        """Mappe une probabilité [0..1] vers un risque % [min..max] avec une courbe expo."""
        try:
            if prob is None:
                return None
            p = float(prob)
            p = max(0.0, min(1.0, p))
            rmin = max(0.0, safe_float(self.dyn_risk_min_var.get(), 0.5))
            rmax = max(rmin, safe_float(self.dyn_risk_max_var.get(), 2.0))
            pmin = max(0.0, min(99.0, safe_float(self.dyn_risk_pmin_var.get(), 60.0))) / 100.0
            expo = max(0.1, safe_float(self.dyn_risk_expo_var.get(), 1.5))

            if p <= pmin:
                return float(rmin)
            # échelle entre pmin..1
            x = (p - pmin) / max(1e-9, (1.0 - pmin))
            x = max(0.0, min(1.0, x))
            x = x ** expo
            return float(rmin + x * (rmax - rmin))
        except Exception:
            return None

    def robot_calc_lots_for_stop(self, stop_pips: float, ai_prob: float = None):
        bal = float(self.robot_balance)

        # Base risque (manuel)
        base_risk_pct = max(0.0, safe_float(self.robot_riskpct_var.get(), 1.0))

        risk_mode = "FIXED"
        risk_pct_used = base_risk_pct

        # Dynamic risk
        if self.dyn_risk_on.get():
            dyn = self.dyn_risk_pct_from_prob(ai_prob)
            if dyn is not None:
                risk_pct_used = float(dyn)
                risk_mode = "DYNAMIC"

        riskpct = float(risk_pct_used) / 100.0
        pip_value_1lot = max(0.0001, safe_float(self.pipvalue_var.get(), 10.0))
        risk_amount = bal * riskpct
        lots = risk_amount / (stop_pips * pip_value_1lot) if stop_pips > 0 else 0.0
        return float(lots), float(risk_amount), float(pip_value_1lot), float(risk_pct_used), str(risk_mode)

    def robot_goal_ok(self, tp_pips: float, lots: float, pip_value_1lot: float):
        goalpct = max(0.0, safe_float(self.robot_goalpct_var.get(), 5.0)) / 100.0
        goal_amount = float(self.robot_balance) * goalpct
        gain_pot = lots * tp_pips * pip_value_1lot
        return gain_pot >= goal_amount, float(gain_pot), float(goal_amount), float(goalpct * 100.0)

    def get_spread_info(self):
        if not self.mt5_symbol:
            return None, None
        try:
            tick = mt5.symbol_info_tick(self.mt5_symbol)
            if tick is None:
                return None, None
            bid = float(tick.bid); ask = float(tick.ask)
            if bid <= 0 or ask <= 0:
                return None, None
            spread_price = ask - bid
            spread_pips = spread_price / (self.current_pip_size() + 1e-12)
            return float(spread_price), float(spread_pips)
        except Exception:
            return None, None

    # =====================
    # Robot trade
    # =====================
    def robot_open_trade(self, row_base: dict):
        if self.robot_trade is not None:
            return
        self.robot_trade = dict(row_base)
        self.robot_trade.setdefault("trade_id", str(uuid.uuid4()))
        self.robot_trade.setdefault("mfe_pips", 0.0)
        self.robot_trade.setdefault("mae_pips", 0.0)
        self.robot_trade.setdefault("_best_move_pips", 0.0)
        self.robot_trade.setdefault("_worst_move_pips", 0.0)

        # ✅ IMPORTANT : on ne l'écrit PAS dans le CSV ici
        save_open_trade_state(self.robot_trade)
        beep("entry")

    def stop_robot_trade(self):
        """Bouton: abandonner le trade (utile si tu relances / modifies)."""
        if self.robot_trade is None:
            self.lbl_robot.config(text="Robot: aucun trade en cours.")
            return

        # on clôture au prix actuel
        price_now = None
        if self.cache_signal is not None:
            try:
                price_now = float(self.cache_signal["close"].iloc[-1])
            except Exception:
                price_now = None

        if price_now is None:
            self.lbl_robot.config(text="Robot: impossible d'abandonner (prix inconnu).")
            return

        self.force_close_trade(result="ABANDON", close_price=float(price_now), reason="Stop manuel")

    def robot_update_mfe_mae(self, price_now: float):
        if self.robot_trade is None:
            return
        side = self.robot_trade["side"]
        entry = float(self.robot_trade["entry_price"])
        pip_sz = float(self.robot_trade["pip_size"])
        move = (price_now - entry)
        if side == "SELL":
            move = -move
        move_pips = move / (pip_sz + 1e-12)

        best = float(self.robot_trade.get("_best_move_pips", 0.0))
        worst = float(self.robot_trade.get("_worst_move_pips", 0.0))
        if move_pips > best:
            best = move_pips
        if move_pips < worst:
            worst = move_pips

        self.robot_trade["_best_move_pips"] = best
        self.robot_trade["_worst_move_pips"] = worst
        self.robot_trade["mfe_pips"] = float(best)
        self.robot_trade["mae_pips"] = float(-worst)

        save_open_trade_state(self.robot_trade)

    def force_close_trade(self, result: str, close_price: float, reason: str = ""):
        if self.robot_trade is None:
            return

        # résultat
        result = (result or "").upper().strip()
        if result not in ("TP", "SL", "ABANDON"):
            result = "ABANDON"

        goal_hit = 1 if result == "TP" else (0 if result == "SL" else "")

        ts_close = datetime.now()
        try:
            ts_open = datetime.fromisoformat(self.robot_trade["ts_open"])
        except Exception:
            ts_open = ts_close

        duration = (ts_close - ts_open).total_seconds()

        side = self.robot_trade["side"]
        pip_sz = float(self.robot_trade["pip_size"])
        pip_value_1lot = float(self.robot_trade["pip_value_1lot"])
        lots = float(self.robot_trade["lots"])

        move = (close_price - float(self.robot_trade["entry_price"]))
        if side == "SELL":
            move = -move
        pips_real = move / (pip_sz + 1e-12)
        pnl_est = lots * pips_real * pip_value_1lot

        balance_before = float(self.robot_balance)
        self.update_robot_account(pnl_est)
        balance_after = float(self.robot_balance)
        winrate = (self.robot_wins / self.robot_trades) * 100 if self.robot_trades > 0 else 0.0

        self.add_robot_history(ts_close, result, pnl_est)

        row = dict(self.robot_trade)
        row["schema_version"] = SCHEMA_VERSION
        row["status"] = "CLOSED"
        row["trade_id"] = row.get("trade_id") or str(uuid.uuid4())

        row["ts_close"] = ts_close.isoformat(timespec="seconds")
        row["duration_sec"] = float(duration)
        row["result"] = result
        row["goal_hit"] = goal_hit
        row["close_price"] = float(close_price)
        row["pips_real"] = float(pips_real)
        row["pnl_est"] = float(pnl_est)

        row["robot_balance_before"] = balance_before
        row["robot_balance_after"] = balance_after
        row["robot_profit_total"] = float(self.robot_profit)
        row["robot_trades"] = int(self.robot_trades)
        row["robot_winrate"] = float(winrate)

        # on enlève les champs internes si présents
        row.pop("_best_move_pips", None)
        row.pop("_worst_move_pips", None)

        append_robot_trade(row)

        msg_reason = f" | {reason}" if reason else ""
        self.lbl_robot.config(text=f"Robot: trade terminé ✅ ({result}) | capital: {balance_after:.2f}{msg_reason}")
        self.robot_trade = None
        clear_open_trade_state()
        beep("end")

        # recharge depuis CSV (assure cohérence interface)
        self.load_robot_from_csv()
        self.refresh_robot_account_label()
        self.refresh_robot_history_ui()

    def robot_check_close(self, price_now: float):
        if self.robot_trade is None:
            return

        self.robot_update_mfe_mae(price_now)

        side = self.robot_trade["side"]
        sl = float(self.robot_trade["sl_price"])
        tp = float(self.robot_trade["tp_price"])

        hit_sl = (price_now <= sl) if side == "BUY" else (price_now >= sl)
        hit_tp = (price_now >= tp) if side == "BUY" else (price_now <= tp)

        if not (hit_sl or hit_tp):
            self.lbl_robot.config(text=f"Robot: trade en cours ({side}) | MFE {self.robot_trade['mfe_pips']:.1f}p | MAE {self.robot_trade['mae_pips']:.1f}p")
            return

        result = "TP" if hit_tp else "SL"
        self.force_close_trade(result=result, close_price=float(price_now))

# =====================
# TRADING RÉEL MT5
# =====================
def live_has_position(self):
    """Retourne True si le robot a déjà une position ouverte sur ce symbole."""
    if not self.mt5_symbol:
        return False
    try:
        poss = mt5.positions_get(symbol=self.mt5_symbol)
        if poss is None:
            return False
        for p in poss:
            # filtre magic si dispo
            if hasattr(p, "magic") and int(getattr(p, "magic", 0)) != int(MT5_MAGIC):
                continue
            # position du robot
            return True
        return False
    except Exception:
        return False

def live_pip_value_1lot(self):
    """Estime la valeur d'un pip pour 1 lot, en devise du compte (EUR).
    Utilise les infos MT5 (tick_value/tick_size)."""
    if not self.mt5_symbol:
        return 10.0
    info = mt5.symbol_info(self.mt5_symbol)
    if info is None:
        return 10.0
    tick_value = float(getattr(info, "trade_tick_value", 0.0) or 0.0)
    tick_size = float(getattr(info, "trade_tick_size", 0.0) or 0.0)
    ps = float(self.current_pip_size())
    if tick_size <= 0 or tick_value <= 0:
        return safe_float(self.pipvalue_var.get(), 10.0)
    return float(tick_value * (ps / tick_size))

def live_calc_lots(self, stop_pips: float, ai_prob: float = None):
    """Calcule les lots selon le risque % sur le solde MT5.
    Si risque dynamique ON, utilise ai_prob pour adapter le risque."""
    acc = mt5.account_info()
    balance = float(getattr(acc, "balance", 0.0) or 0.0) if acc else 0.0

    base_risk_pct = max(0.0, safe_float(self.live_riskpct_var.get(), 0.5))
    risk_mode = "FIXED"
    risk_pct_used = base_risk_pct

    if getattr(self, "dyn_risk_on", None) is not None and self.dyn_risk_on.get():
        dyn = self.dyn_risk_pct_from_prob(ai_prob)
        if dyn is not None:
            risk_pct_used = float(dyn)
            risk_mode = "DYNAMIC"

    riskpct = float(risk_pct_used) / 100.0
    risk_amount = balance * riskpct
    pip_value_1lot = self.live_pip_value_1lot()
    lots = risk_amount / (max(1e-6, stop_pips) * max(1e-6, pip_value_1lot))
    # bornes simples
    lots = max(0.01, min(lots, 5.0))
    return float(lots), float(risk_amount), float(pip_value_1lot)

def live_send_order(self, side: str, sl_price: float, tp_price: float, stop_pips: float, ai_prob: float = None):
    """Envoie un ordre MARKET avec SL/TP (démo/réel)."""
    if not self.mt5_symbol:
        self.lbl_robot.config(text="MT5: symbole non prêt.")
        return False

    if self.live_has_position() or self.live_trade is not None:
        self.lbl_robot.config(text="MT5: position déjà ouverte (robot).")
        return False

    info = mt5.symbol_info(self.mt5_symbol)
    if info is None:
        self.lbl_robot.config(text="MT5: info symbole introuvable.")
        return False

    if not getattr(info, "visible", True):
        mt5.symbol_select(self.mt5_symbol, True)

    tick = mt5.symbol_info_tick(self.mt5_symbol)
    if tick is None:
        self.lbl_robot.config(text="MT5: tick indisponible.")
        return False

    lots, risk_amount, pip_value_1lot = self.live_calc_lots(stop_pips, ai_prob=ai_prob)
    price = float(tick.ask) if side == "BUY" else float(tick.bid)
    order_type = mt5.ORDER_TYPE_BUY if side == "BUY" else mt5.ORDER_TYPE_SELL

    volume_min = float(getattr(info, "volume_min", 0.01) or 0.01)
    volume_max = float(getattr(info, "volume_max", 100.0) or 100.0)
    volume_step = float(getattr(info, "volume_step", 0.01) or 0.01)

    lots = max(volume_min, min(float(lots), volume_max))
    lots = round(lots / volume_step) * volume_step
    lots = float(f"{lots:.2f}")

    request_base = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": self.mt5_symbol,
        "volume": float(lots),
        "type": order_type,
        "price": float(price),
        "sl": float(sl_price),
        "tp": float(tp_price),
        "deviation": 20,
        "magic": int(MT5_MAGIC),
        "comment": "RobotPython",
        "type_time": mt5.ORDER_TIME_GTC,
    }

    filling, chk = choose_supported_filling_mode(self.mt5_symbol, request_base)
    request = dict(request_base)
    request["type_filling"] = filling
    try:
        self.add_log(f"[LIVE] Filling OK: {filling} | order_check={chk}", "info")
    except Exception:
        pass

    self.orders_sent += 1
    try:
        self.add_log(f"[LIVE] order_send {side} {self.mt5_symbol} vol={float(lots):.2f} price={float(price):.5f} sl={float(sl_price):.5f} tp={float(tp_price):.5f}", "info")
    except Exception:
        pass
    result = mt5.order_send(request)

    if result is None:
        self.orders_refused += 1
        self.lbl_robot.config(text="MT5: order_send a échoué (None).")
        try:
            self.add_log("Ordre refusé: order_send=None", "error")
        except Exception:
            pass
        return False

    if result.retcode != mt5.TRADE_RETCODE_DONE:
        self.orders_refused += 1
        try:
            self.add_log(f"Ordre refusé: retcode={result.retcode} | {getattr(result, 'comment', '')}", "error")
        except Exception:
            pass
        self.lbl_robot.config(text=f"MT5: ordre refusé (code {result.retcode}).")
        return False

    self.orders_ok += 1
    try:
        self.add_log(f"[LIVE] order_send DONE retcode={getattr(result, 'retcode', None)} comment={getattr(result, 'comment', '')}", "info")
    except Exception:
        pass
    ticket = int(getattr(result, "order", 0) or 0)
    if ticket <= 0 and hasattr(result, "deal"):
        ticket = int(getattr(result, "deal", 0) or 0)

    self.live_trade = {
        "ticket": ticket,
        "side": side,
        "ia_used": int(tk_bool(self.ia_on.get())),
        "ai_prob": (float(ai_prob) if ai_prob is not None else np.nan),
        "lots": float(lots),
        "entry_price": float(price),
        "sl_price": float(sl_price),
        "tp_price": float(tp_price),
        "ts_open": datetime.now().isoformat(timespec="seconds"),
    }

    self.lbl_robot.config(text=f"✅ MT5: ordre envoyé ({side}) | lots {lots:.2f} | risque ~{risk_amount:.2f}€")
    return True


def live_check_closed_and_log(self):
    """Si une position robot se ferme, on l'enregistre dans mt5_trades_live.csv"""
    if self.live_trade is None:
        return
    # si position encore ouverte -> rien
    if self.live_has_position():
        return

    ts_close = datetime.now()
    ts_open = None
    try:
        ts_open = datetime.fromisoformat(self.live_trade["ts_open"])
    except Exception:
        ts_open = ts_close

    # récupérer profit via historique des deals
    profit = None
    try:
        deals = mt5.history_deals_get(ts_open, ts_close)
        if deals:
            # on prend les deals du symbole + magic, et on somme
            p = 0.0
            for d in deals:
                if getattr(d, "symbol", "") != self.mt5_symbol:
                    continue
                if hasattr(d, "magic") and int(getattr(d, "magic", 0)) != int(MT5_MAGIC):
                    continue
                p += float(getattr(d, "profit", 0.0) or 0.0)
            profit = p
    except Exception:
        profit = None

    # résultat estimé : si profit positif => TP sinon SL (approx)
    if profit is None:
        res = "UNKNOWN"
        profit_val = ""
    else:
        res = "TP" if profit > 0 else ("SL" if profit < 0 else "CLOSE")
        profit_val = float(profit)

    dur = (ts_close - ts_open).total_seconds()

    append_mt5_trade({
        "ts_open": self.live_trade.get("ts_open", ""),
        "ts_close": ts_close.isoformat(timespec="seconds"),
        "duration_sec": float(dur),
        "symbol": self.mt5_symbol,
        "side": self.live_trade.get("side", ""),
        "ticket": int(self.live_trade.get("ticket", 0) or 0),
        "lots": float(self.live_trade.get("lots", 0.0) or 0.0),
        "entry_price": float(self.live_trade.get("entry_price", 0.0) or 0.0),
        "sl_price": float(self.live_trade.get("sl_price", 0.0) or 0.0),
        "tp_price": float(self.live_trade.get("tp_price", 0.0) or 0.0),
        "result": res,
        "profit": profit_val,
    })

    self.lbl_robot.config(text=f"✅ MT5: position fermée ({res}) | profit {profit_val if profit is not None else '—'}")
    self.live_trade = None

    # =====================
    # Loop
    # =====================



# =====================
# Statut + Bugs (méthodes liées à Assistant)
# =====================
def set_status_dot(self, state: str):
    """Point de statut en haut (toolbar).
    state = green (en trade) | orange (aucun trade) | grey (MT5 déconnecté)
    """
    colors = {"green": "#2ecc71", "orange": "#f39c12", "grey": "#bdc3c7"}
    try:
        self.status_dot.itemconfig(self._dot, fill=colors.get(state, "#bdc3c7"))
    except Exception:
        pass


def log_bug(self, msg: str):
    ts = datetime.now().strftime("%H:%M:%S")
    item = f"{ts} — {msg}"
    try:
        self.bug_log.append(item)
        self.bug_log = self.bug_log[-50:]  # garde 50 derniers

        values = list(reversed(self.bug_log)) if self.bug_log else ["Aucun bug"]
        self.bug_combo["values"] = values
        self.bug_var.set(values[0] if values else "Aucun bug")
        self.bug_detail_var.set(msg)
    except Exception:
        pass


def on_bug_selected(self, _evt=None):
    sel = self.bug_var.get()
    if "—" in sel:
        self.bug_detail_var.set(sel.split("—", 1)[1].strip())
    else:
        self.bug_detail_var.set(sel)


def mt5_force_reconnect(self):
    """Reconnexion douce (utilise la même logique que mt5_ensure_initialized)."""
    try:
        mt5.shutdown()
    except Exception:
        pass
    return bool(mt5_ensure_initialized())


# =====================
# FIX: binding des fonctions live_* et loop comme méthodes
# =====================
def build_decision_snapshot(
    self,
    *,
    side: str,
    setup_ok: bool,
    setup_gate: bool,
    ia_ok: bool,
    ia_choice,
    ia_best,
    conf,
    conf_min,
    risk_against,
    risk_limit,
    trend_align: bool,
    goal_ok: bool,
    entry_signal_live: bool,
    entry_signal_sim: bool,
    mt5_trade_allowed: bool,
    has_live_position: bool,
    has_live_trade: bool,
    has_robot_trade: bool,
    live_mode: bool,
    robot_on: bool,
    ia_on: bool,
):
    return {
        "ts": datetime.now().strftime("%H:%M:%S"),
        "side": str(side),
        "setup_ok": bool(setup_ok),
        "setup_gate": bool(setup_gate),
        "ia_ok": bool(ia_ok),
        "ia_choice": ia_choice,
        "ia_best": None if ia_best is None else float(ia_best),
        "conf": float(conf) if conf is not None else None,
        "conf_min": float(conf_min) if conf_min is not None else None,
        "risk_against": None if risk_against is None else float(risk_against),
        "risk_limit": None if risk_limit is None else float(risk_limit),
        "trend_align": bool(trend_align),
        "goal_ok": bool(goal_ok),
        "entry_signal_live": bool(entry_signal_live),
        "entry_signal_sim": bool(entry_signal_sim),
        "mt5_trade_allowed": bool(mt5_trade_allowed),
        "has_live_position": bool(has_live_position),
        "has_live_trade": bool(has_live_trade),
        "has_robot_trade": bool(has_robot_trade),
        "live_mode": bool(live_mode),
        "robot_on": bool(robot_on),
        "ia_on": bool(ia_on),
    }


def get_block_reason(snapshot: dict) -> str:
    side = snapshot.get("side", "FLAT")

    if side not in ("BUY", "SELL"):
        return "BLOCK_NO_SIDE"

    if not snapshot.get("setup_gate", False):
        return "BLOCK_SETUP"

    if snapshot.get("ia_on", False) and not snapshot.get("ia_ok", False):
        return "BLOCK_IA"

    conf = snapshot.get("conf")
    conf_min = snapshot.get("conf_min")
    if conf is not None and conf_min is not None and conf < conf_min:
        return "BLOCK_CONF"

    risk_against = snapshot.get("risk_against")
    risk_limit = snapshot.get("risk_limit")
    if risk_against is not None and risk_limit is not None and risk_against > risk_limit:
        return "BLOCK_RISK"

    if snapshot.get("live_mode", False):
        if not snapshot.get("mt5_trade_allowed", False):
            return "BLOCK_MT5_AUTOTRADE"
        if snapshot.get("has_live_position", False):
            return "BLOCK_LIVE_POSITION_OPEN"
        if snapshot.get("has_live_trade", False):
            return "BLOCK_LIVE_TRADE_STATE"
    else:
        if not snapshot.get("robot_on", False):
            return "BLOCK_ROBOT_OFF"
        if snapshot.get("has_robot_trade", False):
            return "BLOCK_SIM_TRADE_OPEN"
        if not snapshot.get("goal_ok", False):
            return "BLOCK_GOAL"

    if snapshot.get("live_mode", False):
        if not snapshot.get("entry_signal_live", False):
            return "BLOCK_LIVE_GATE"
        return "ALLOW_LIVE"

    if snapshot.get("entry_signal_sim", False):
        return "ALLOW_SIM"

    return "BLOCK_UNKNOWN"


def log_decision_snapshot(self, snapshot: dict):
    msg = (
        f"[DECISION] side={snapshot['side']} | "
        f"setup_ok={int(snapshot['setup_ok'])} | "
        f"setup_gate={int(snapshot['setup_gate'])} | "
        f"ia_ok={int(snapshot['ia_ok'])} | "
        f"ia_choice={snapshot['ia_choice']} | "
        f"ia_best={snapshot['ia_best']} | "
        f"conf={snapshot['conf']}/{snapshot['conf_min']} | "
        f"risk={snapshot['risk_against']}/{snapshot['risk_limit']} | "
        f"trend_align={int(snapshot['trend_align'])} | "
        f"goal_ok={int(snapshot['goal_ok'])} | "
        f"live={int(snapshot['entry_signal_live'])} | "
        f"sim={int(snapshot['entry_signal_sim'])}"
    )
    self.add_log(msg, "info")
def _assistant_loop(self):
    now = time.time()

    # ===== Statut Application =====
    try:
        self.app_status.set("Application: OK")
        self.set_dot2(self.dot_app2, self.dot_app2_oval, "green")
    except Exception:
        pass

    sym = self.symbol.get()


    # ✅ Mise à jour du capital MT5 (toutes les 5 secondes)
    if now - getattr(self, 'last_mt5_balance_fetch', 0.0) >= 5.0:
        self.refresh_mt5_balance_var()
        self.last_mt5_balance_fetch = now

        # ✅ Mise à jour historique MT5 (toutes les 10 secondes)
        if now - getattr(self, 'last_mt5_trades_fetch', 0.0) >= 10.0:
            self.refresh_mt5_trades_ui()
            self.last_mt5_trades_fetch = now
    if now - self.last_signal_fetch >= SIGNAL_REFRESH_MS / 1000.0:
        df, mt5_sym, err = fetch_ohlc(sym, self.tf_signal.get())
        if err:
            self.last_err = f"Signal: {err}"
            self.log_bug(self.last_err)
        else:
            self.cache_signal = df
            self.mt5_symbol = mt5_sym
            self.last_signal_fetch = now
            self.last_err = ""
            self.signal_metrics = compute_score(df)
            self.sig_feats = compute_features(df)
            self.sig_candle_time = df["time"].iloc[-1].isoformat(timespec="seconds")

    if now - self.last_context_fetch >= CONTEXT_REFRESH_MS / 1000.0:
        df, mt5_sym, err = fetch_ohlc(sym, self.tf_context.get())
        if err:
            self.last_err = f"Contexte: {err}"
            self.log_bug(self.last_err)
        else:
            self.cache_context = df
            self.mt5_symbol = mt5_sym
            self.last_context_fetch = now
            self.context_metrics = compute_score(df)
            self.ctx_feats = compute_features(df)
            self.ctx_candle_time = df["time"].iloc[-1].isoformat(timespec="seconds")

    self.lbl_status.config(text=("MT5: OK" if not self.last_err else f"MT5: {self.last_err}"))

    # Statut (point) — logique "intelligente"
    # ✅ Gris seulement si MT5 est vraiment déconnecté (account_info indisponible)
    # ✅ Sinon: vert si trade en cours (démo ou réel), orange si aucun trade
    mt5_connected = bool(mt5_ensure_initialized())

    # ===== Statuts MT5 / Compte / Auto-trading =====
    if not mt5_connected:
        self.mt5_status2.set("MT5: Non connecté")
        self.set_dot2(self.dot_mt52, self.dot_mt52_oval, "red")

        self.mt5_demo_status.set("Compte MT5 démo: — (MT5 déconnecté)")
        self.set_dot2(self.dot_demo, self.dot_demo_oval, "red")

        self.autotrade_status.set("Auto-trading MT5: — (MT5 déconnecté)")
        self.set_dot2(self.dot_autotrade, self.dot_autotrade_oval, "red")

        self.add_log("MT5 non connecté", "error")
    else:
        # lecture data
        if self.cache_signal is None:
            self.mt5_status2.set("MT5: Connecté, en attente des données…")
            self.set_dot2(self.dot_mt52, self.dot_mt52_oval, "orange")
        else:
            self.mt5_status2.set("MT5: Connecté + lecture OK")
            self.set_dot2(self.dot_mt52, self.dot_mt52_oval, "green")

        # compte démo ?
        try:
            acc = mt5.account_info()
            srv = str(getattr(acc, "server", "") or "")
            login = str(getattr(acc, "login", "") or "")
            is_demo = ("demo" in srv.lower()) or ("dem" in srv.lower())
            expected_srv = str(MT5_SERVER)
            expected_login = str(MT5_LOGIN)

            if expected_srv and expected_srv == srv and expected_login and expected_login == login and is_demo:
                self.mt5_demo_status.set(f"Compte MT5 démo: OK ({login} / {srv})")
                self.set_dot2(self.dot_demo, self.dot_demo_oval, "green")
            elif is_demo:
                self.mt5_demo_status.set(f"Compte MT5 démo: Probable ({login} / {srv})")
                self.set_dot2(self.dot_demo, self.dot_demo_oval, "orange")
            else:
                self.mt5_demo_status.set(f"Compte MT5 démo: NON ({login} / {srv})")
                self.set_dot2(self.dot_demo, self.dot_demo_oval, "red")
                self.add_log("Compte MT5 détecté non-démo (vérifie le serveur)", "warning")
        except Exception as e:
            self.mt5_demo_status.set("Compte MT5 démo: Inconnu (erreur)")
            self.set_dot2(self.dot_demo, self.dot_demo_oval, "orange")
            self.add_log(f"Impossible de lire account_info: {e}", "warning")

        # auto-trading MT5 (capacité à trader automatiquement)
        if not tk_bool(self.live_mode.get()):
            self.autotrade_status.set("Auto-trading MT5: OFF (mode réel désactivé)")
            self.set_dot2(self.dot_autotrade, self.dot_autotrade_oval, "grey")
        else:
            try:
                ti = mt5.terminal_info()
                trade_allowed_now = False
                try:
                    trade_allowed_now = bool(getattr(ti, 'trade_allowed', False)) if ti is not None else False
                except Exception:
                    trade_allowed_now = False
                if trade_allowed_now:
                    self._trade_allowed_last_true_ts = time.time()
                    self._trade_allowed_cached = True
                else:
                    # garde un 'vrai' pendant 30s pour éviter micro-faux négatifs
                    self._trade_allowed_cached = (time.time() - float(self._trade_allowed_last_true_ts)) <= 30.0
                trade_allowed = bool(getattr(ti, "trade_allowed", True)) if ti else True
                # certains brokers: account_info peut aussi avoir trade_allowed
                acc = mt5.account_info()
                acc_trade_allowed = bool(getattr(acc, "trade_allowed", True)) if acc else True

                if trade_allowed and acc_trade_allowed:
                    self.autotrade_status.set("Auto-trading MT5: ON (autorisé)")
                    self.set_dot2(self.dot_autotrade, self.dot_autotrade_oval, "green")
                else:
                    self.autotrade_status.set("Auto-trading MT5: ON mais bloqué (AutoTrading MT5?)")
                    self.set_dot2(self.dot_autotrade, self.dot_autotrade_oval, "orange")
                    self.add_log("Trading auto bloqué: AutoTrading MT5 désactivé (ou info indisponible)", "warning")
            except Exception as e:
                self.autotrade_status.set("Auto-trading MT5: Erreur")
                self.set_dot2(self.dot_autotrade, self.dot_autotrade_oval, "orange")
                self.add_log(f"terminal_info/account_info erreur: {e}", "warning")


    if not mt5_connected:
        self.set_status_dot("grey")
        # reconnexion automatique en boucle (douce)
        try:
            self.mt5_force_reconnect()
        except Exception:
            pass
    else:
        in_trade = (self.robot_trade is not None)

        # Si le trading réel est activé, on regarde aussi les positions MT5 sur le symbole
        if tk_bool(self.live_mode.get()) and self.mt5_symbol:
            try:
                pos = mt5.positions_get(symbol=self.mt5_symbol)
                if pos and len(pos) > 0:
                    in_trade = True
            except Exception as e:
                self.log_bug(f"MT5 positions_get: {e}")

        self.set_status_dot("green" if in_trade else "orange")

    # ✅ si on a récupéré un trade (coupure), on tente de détecter SL/TP touché via bougies
    if self.robot_trade is not None:
        self.attempt_reconcile_open_trade()

    # recharge auto si CSV a changé (ex: si tu l'ouvres et tu modifies)
    self.load_robot_from_csv()
    self.refresh_robot_account_label()
    # pas besoin de refresh UI à chaque loop : seulement si tu veux
    # => on le fait doucement (sinon ça consomme)
    # ici : toutes les ~2s max
    if int(now) % 2 == 0:
        self.refresh_robot_history_ui()

    if self.signal_metrics is None or self.context_metrics is None or self.sig_feats is None or self.ctx_feats is None:
        self.after(500, self.loop)
        return

    price_s, su_s, sd_s, extra_s = self.signal_metrics
    price_c, su_c, sd_c, extra_c = self.context_metrics

    score_up_final = float(np.clip(W_SIGNAL * su_s + W_CONTEXT * su_c, 0, 100))
    score_down_final = 100.0 - score_up_final

    # ✅ Alignement signal / contexte (0..1)
    align = 1.0 - min(abs(su_s - su_c) / 60.0, 1.0)

    # ✅ Pénalité de volatilité (issue du score signal)
    vol_pen = float(extra_s.get("vol_penalty", 0.0))

    # Choix direction (AUTO) basé sur les scores (toujours défini)
    if score_up_final >= BIAS_THRESHOLD:
        side = "BUY"
    elif score_down_final >= BIAS_THRESHOLD:
        side = "SELL"
    else:
        side = "FLAT"

    # Risque contre toi (informatif)
    if side == "BUY":
        risk_against = score_down_final
    elif side == "SELL":
        risk_against = score_up_final
    else:
        risk_against = None

    pnl_eur, pnl_pips = self.demo_unrealized_pnl_eur(price_s)
    if pnl_eur is None:
        self.lbl_price.config(text="PnL robot (démo): —")
    else:
        self.lbl_price.config(text=f"PnL robot (démo): {pnl_eur:+.2f} €")


    # =====================
    # IA (2 modèles BUY/SELL) : calcule P(TP) pour BUY et SELL
    # =====================
    spread_price_tmp, spread_pips_tmp = self.get_spread_info()
    try:
        th_ia = float(str(self.ia_threshold_var.get()).replace(",", "."))
    except Exception:
        th_ia = 0.60

    # features minimalistes (le modèle ignore/complète ce qu'il ne connaît pas)
    hour_open = None
    weekday_open = None
    try:
        # self.sig_candle_time est une string ISO (ex: '2026-02-23T12:34:00')
        if self.sig_candle_time:
            dt_sig = datetime.fromisoformat(str(self.sig_candle_time))
            hour_open = int(dt_sig.hour)
            weekday_open = int(dt_sig.weekday())
    except Exception:
        pass

    stop_pips_now = max(0.0001, safe_float(self.stop_pips_var.get(), 10.0))
    tp_pips_now = max(0.0, safe_float(self.tp_pips_var.get(), 15.0))

    
    # --- Auto IA mode (K=4) selon le régime marché ---
    try:
        if getattr(self, "ia_auto_cluster_k4", None) is not None and self.ia_auto_cluster_k4.get():
            self.auto_k4_update_mode(align)
    except Exception as e:
        try:
            self.add_log(f"[AUTO-K4] Erreur update mode: {e}", "error")
        except Exception:
            pass

    feature_base = {
        # scores
        "score_up_signal": safe_float(su_s, np.nan),
        "score_up_context": safe_float(su_c, np.nan),
        "score_up_final": safe_float(score_up_final, np.nan),
        "align": safe_float(align, np.nan),
        "vol_pen_signal": safe_float(vol_pen, np.nan),
        # trade params
        "stop_pips": stop_pips_now,
        "tp_pips": tp_pips_now,
        "spread_pips": safe_float(spread_pips_tmp, np.nan),
        "spread_price": safe_float(spread_price_tmp, np.nan),
        "hour_open": hour_open,
        "weekday_open": weekday_open,
    }

    # DEBUG: log des features réellement fournies au modèle (1 seule fois)
    if not getattr(self, '_ia_live_features_logged', False):
        try:
            keys = sorted(list(feature_base.keys()))
            self.add_log(f"IA LIVE FEATURES ({len(keys)}): {keys}", level='info')
        except Exception:
            pass
        self._ia_live_features_logged = True

    # proba IA pour BUY / SELL
    self.ia_p_buy = ia_predict_proba(self.ia_model_buy, self.ia_cols_buy, {**feature_base, "side": "BUY"}, fill_value=0.0, log_missing_fn=self.add_log)
    self.ia_p_sell = ia_predict_proba(self.ia_model_sell, self.ia_cols_sell, {**feature_base, "side": "SELL"}, fill_value=0.0, log_missing_fn=self.add_log)

    ia_has = (self.ia_p_buy is not None) and (self.ia_p_sell is not None)
    ia_ok = True

    # Option B: seuil + delta (évite les signaux ambigus)
    try:
        delta_ia = float(str(self.ia_delta_var.get()).replace(",", "."))
    except Exception:
        delta_ia = 0.03

    trend_align = False
    regime_label_live = "—"
    if tk_bool(self.ia_on.get()) and ia_has:
        # Choix direction = proba la plus haute
        if float(self.ia_p_buy) >= float(self.ia_p_sell):
            self.ia_choice = "BUY"
            ia_best = float(self.ia_p_buy)
        else:
            self.ia_choice = "SELL"
            ia_best = float(self.ia_p_sell)

        # --- Régime (K=4) : on le calcule APRÈS avoir choisi BUY/SELL
        try:
            trend_up_1h = bool(ctx.get("ctx_trend_up", False))
        except Exception:
            trend_up_1h = False
        if self.ia_choice == "BUY":
            trend_align = trend_up_1h
        elif self.ia_choice == "SELL":
            trend_align = (not trend_up_1h)

        try:
            if self.regime_cluster is not None:
                Xr = self._compute_regime_vector_from_ctx(ctx)
                regime_k = int(self.regime_cluster.predict([Xr])[0])
                regime_label_live = str(self.cluster_to_mode.get(str(regime_k), regime_k))
                self.last_regime_k = regime_k
                self.last_regime_label = regime_label_live
        except Exception:
            pass

        diff = abs(float(self.ia_p_buy) - float(self.ia_p_sell))

        # ✅ Règle IA:
        # - Si AUTO (choisit BUY/SELL) => on exige un signal "clair" (écart BUY/SELL >= Delta)
        # - Si side imposé (signal robot BUY ou SELL) => on exige seulement que la proba du side dépasse le seuil
        if self.auto_mode.get():
            ia_ok = (ia_best >= th_ia) and ((diff >= delta_ia) or (ia_best >= (th_ia + 0.10)))
        else:
            if side == "BUY":
                ia_ok = (float(self.ia_p_buy) >= th_ia)
            elif side == "SELL":
                ia_ok = (float(self.ia_p_sell) >= th_ia)
            else:
                ia_ok = (ia_best >= th_ia)

        # ✅ Si AUTO: on laisse l'IA choisir seulement si le signal est "clair"
        if self.auto_mode.get() and ia_ok:
            side = self.ia_choice
    else:
        self.ia_choice = None

    # UI IA
    if (self.ia_p_buy is None) or (self.ia_p_sell is None):
        self.lbl_ia.config(text=f"IA: modèle(s) non chargé(s) (crée les joblib par mode: agressif/équilibré/strict)")
    else:
        best_txt = f"{int(100*max(self.ia_p_buy, self.ia_p_sell))}%" if ia_has else "—"
        self.lbl_ia.config(text=f"IA P(TP) BUY={int(100*self.ia_p_buy)}% | SELL={int(100*self.ia_p_sell)}% | Choix={self.ia_choice} | Best={best_txt} | Seuil={int(100*th_ia)}% | Δ={int(100*delta_ia)}%")
    # ===== Statut IA =====
    if not tk_bool(self.ia_on.get()):
        self.ia_status2.set("IA: Désactivée")
        self.set_dot2(self.dot_ia2, self.dot_ia2_oval, "grey")
    else:
        if (self.ia_model_buy is None) or (self.ia_model_sell is None) or (self.ia_p_buy is None) or (self.ia_p_sell is None):
            self.ia_status2.set("IA: ON mais modèle absent / proba indisponible")
            self.set_dot2(self.dot_ia2, self.dot_ia2_oval, "orange")
            self.add_log("IA activée mais modèle non détecté (joblib manquant) ou predict impossible", "warning")
        else:
            # opérationnel
            self.ia_status2.set("IA: Opérationnelle")
            self.set_dot2(self.dot_ia2, self.dot_ia2_oval, "green")


    # --- Statut ordres MT5 (audit) ---
    try:
        self.orders_status.set(f"Ordres MT5: envoyés {self.orders_sent} | OK {self.orders_ok} | refusés {self.orders_refused}")
        if self.orders_refused > 0:
            self.set_dot2(self.dot_orders, self.dot_orders_oval, "orange")
        elif self.orders_ok > 0:
            self.set_dot2(self.dot_orders, self.dot_orders_oval, "green")
        else:
            self.set_dot2(self.dot_orders, self.dot_orders_oval, "grey")
    except Exception:
        pass

    setup_ok = False

    # --- Regime / trend alignment (avoid UnboundLocalError) ---
    try:
        regime_label_live = str(self.mode_var.get())
    except Exception:
        regime_label_live = "—"
    trend_align = bool(align)

    # Setup validity (TP/SL coherence etc.)
    if side in ("BUY", "SELL"):
        try:
            setup_ok = entry_setup(self.cache_signal, side, atr_mult=0.25)
        except Exception:
            setup_ok = False

        # If "Setup strict" is OFF, we allow trading even if the heuristic setup check fails.
        # This is important for LIVE11 reduced-features mode where some legacy setup flags
        # may not be available or too restrictive.
        try:
            if (not setup_ok) and (not self._tk_bool(self.setup_strict)):
                setup_ok = True
        except Exception:
            pass
    # Risk against (for risk filter + UI)
    if side == "BUY":
        risk_against = float(score_down_final)
    elif side == "SELL":
        risk_against = float(score_up_final)
    else:
        risk_against = None

    # Confidence (needed for setup_ok_final gate)
    if score_up_final >= score_down_final:
        conf = confidence_score(score_up_final, align, vol_pen, bool(setup_ok) and side == "BUY", "UP")
    else:
        conf = confidence_score(score_up_final, align, vol_pen, bool(setup_ok) and side == "SELL", "DOWN")

    # --- thresholds / gates (LIVE11)
    conf = float(conf) if conf is not None else 0.0
    conf_min = float(safe_float(self.setup_fallback_conf_min.get(), 55.0))
    risk_base = float(safe_float(self.setup_fallback_risk_base.get(), 60.0))
    risk_high = float(safe_float(self.setup_fallback_risk_high.get(), 75.0))
    mode_name = str(self.mode_var.get()) if hasattr(self, "mode_var") else ""
    risk_limit = _mode_risk_limit(mode_name, risk_base, risk_high)

    # Bonus de tolérance risque si régime auto + trend aligné (évite les faux 'DANGER')
    try:
        if tk_bool(self.regime_auto.get()) and bool(trend_align):
            risk_limit += float(safe_float(self.regime_trend_bonus_risk.get(), 0.0))
    except Exception:
        pass
    risk_against_val = float(risk_against) if risk_against is not None else 0.0

    # setup_ok_final = gate for opening trades
    strict_enabled = tk_bool(self.setup_strict.get()) if hasattr(self, "setup_strict") else False
    setup_gate = bool(setup_ok) if strict_enabled else True
    setup_ok_final = setup_gate and bool(ia_ok) and (conf >= conf_min) and (risk_against_val <= risk_limit)
    if tk_bool(self.regime_auto.get()):
        setup_ok_final = setup_ok_final and bool(trend_align)
    # UI (risk/conf)
    self.lbl_risk.config(text=risk_label(risk_against).replace("Risque contre toi", "Risque (démo)"))
    self.lbl_conf.config(text=f"Confiance (démo): {conf}/100")


    stop_pips = max(0.0001, safe_float(self.stop_pips_var.get(), 10.0))
    tp_pips = max(0.0, safe_float(self.tp_pips_var.get(), 15.0))
    pip_sz = float(self.current_pip_size())

    # Proba utilisée pour le risque dynamique = proba IA du side choisi (si dispo)
    ai_prob_for_risk = None
    try:
        if side == "BUY" and self.ia_p_buy is not None:
            ai_prob_for_risk = float(self.ia_p_buy)
        elif side == "SELL" and self.ia_p_sell is not None:
            ai_prob_for_risk = float(self.ia_p_sell)
    except Exception:
        ai_prob_for_risk = None

    lots_robot, risk_amount_robot, pip_value_1lot, risk_pct_used, risk_mode = self.robot_calc_lots_for_stop(stop_pips, ai_prob=ai_prob_for_risk)
    goal_ok, gain_pot, goal_amount, goal_pct = self.robot_goal_ok(tp_pips, lots_robot, pip_value_1lot)

    action = "⏳ Attends."
    if side in ("BUY", "SELL"):
        if (risk_against is not None) and (risk_against >= DANGER_THRESHOLD):
            action = "⚠️ Évite."
        else:
            # Si l'IA est activée et disponible : on bloque sous le seuil
            if tk_bool(self.ia_on.get()) and (self.ia_p_buy is not None) and (self.ia_p_sell is not None) and (not ia_ok):
                action = "⛔ IA trop faible (sous le seuil)."
            else:
                if not goal_ok:
                    action = "⛔ Objectif robot NON atteint."
                else:
                    if setup_ok and conf >= conf_min:
                        action = "✅ Entrée possible."
                    elif conf >= conf_min:
                        action = "🟠 Biais bon, attends."
                    else:
                        action = "⏳ Pas clair."
    else:
        action = "⏳ WAIT (AUTO)"

    # Robot close check (avec prix actuel)
    if tk_bool(self.robot_on.get()) and (not tk_bool(self.live_mode.get())):
        self.robot_check_close(float(price_s))
    elif not tk_bool(self.live_mode.get()):
        self.lbl_robot.config(text="Robot: OFF")

    # ✅ Trading réel : si la position se ferme, on log
    if tk_bool(self.live_mode.get()):
        self.live_check_closed_and_log()

    
    # ✅ Trading réel : on autorise si checkbox activée

    # --- DEBUG: explain why entries are blocked
    if tk_bool(self.debug_mode.get()):
        reasons = []
        if side not in ("BUY", "SELL"):
            reasons.append("side!=BUY/SELL")
        if not setup_ok_final:
            reasons.append("setup_ok_final=False")
        try:
            if conf < conf_min:
                reasons.append(f"conf={conf}<conf_min")
        except Exception:
            reasons.append("conf=ERR")
        try:
            if tk_bool(self.ia_on.get()) and (not ia_ok):
                reasons.append("ia_ok=False")
        except Exception:
            reasons.append("ia_ok=ERR")
        try:
            if risk_against is not None and risk_against >= DANGER_THRESHOLD:
                reasons.append(f"risk={risk_against}>=DANGER")
        except Exception:
            reasons.append("risk=ERR")
        try:
            if self.live_has_position():
                reasons.append("already_has_position")
        except Exception:
            reasons.append("live_has_position=ERR")
        if reasons:
            # Main block line (legacy)
            self.add_log("BLOCK: " + " | ".join(reasons), "warning")

            # Extra debug: show high-level categories (conf / risk / ia / setup / other)
            try:
                if hasattr(self, "debug_mode") and tk_bool(self.debug_mode.get()):
                    cats = set()
                    for _r in reasons:
                        rlow = str(_r).lower()
                        if "conf" in rlow:
                            cats.add("conf")
                        if "risk" in rlow or "danger" in rlow:
                            cats.add("risk")
                        if "ia" in rlow:
                            cats.add("ia")
                        if "setup" in rlow or "strict" in rlow:
                            cats.add("setup")
                    if not cats:
                        cats.add("other")
                    for c in sorted(cats):
                        self.add_log(f"BLOCK REASON = {c}", "warning")
            except Exception:
                pass

    entry_signal_live = (
        tk_bool(self.live_mode.get())
        and (side in ("BUY", "SELL"))
        and setup_ok_final
        and conf >= conf_min
        and (not tk_bool(self.ia_on.get()) or (self.ia_p_buy is None) or (self.ia_p_sell is None) or ia_ok)
        and (risk_against is None or risk_against < DANGER_THRESHOLD)
        and (not self.live_has_position())
        and (self.live_trade is None)
        and bool(self._trade_allowed_cached)
    )

    # ✅ Simulation (robot)
    entry_signal_sim = (
        tk_bool(self.robot_on.get())
        and (not tk_bool(self.live_mode.get()))  # si trading réel ON, on n'ouvre pas de trade fictif
        and (side in ("BUY", "SELL"))
        and setup_ok
        and conf >= conf_min
        and (not tk_bool(self.ia_on.get()) or (self.ia_p_buy is None) or (self.ia_p_sell is None) or ia_ok)
        and (risk_against is None or risk_against < DANGER_THRESHOLD)
        and goal_ok
        and (self.robot_trade is None)
    )

    entry_signal = entry_signal_live or entry_signal_sim


    # ===== Debug: expliquer pourquoi aucun trade n'est envoyé =====
    try:
        if tk_bool(self.debug_mode.get()):
            now_t = time.time()
            hb = float(getattr(self, '_debug_heartbeat_sec', 10.0))
            if now_t - float(self._last_debug_ts) >= hb:
                self._last_debug_ts = now_t
                self.add_log(
                    "DEBUG gates => " +
                    f"live_mode={tk_bool(self.live_mode.get())} | robot_on={tk_bool(self.robot_on.get())} | side={side} | setup_ok_raw={setup_ok} | setup_ok={setup_ok_final} | conf={conf} | " +
                    f"ia_on={tk_bool(self.ia_on.get())} | ia_ok={ia_ok} | risk={risk_against} | has_pos={self.live_has_position()} | live_trade={self.live_trade is not None} | " +
                    f"trade_allowed={self._trade_allowed_cached} | ia_best={float(ia_best):.2f} | regime={regime_label_live} | align={trend_align}",
                    "info"
                )
    except Exception:
        pass
    spread_price, spread_pips = self.get_spread_info()


    t = time.time()
    if entry_signal:
        self.entry_false_since = None
        if self.entry_true_since is None:
            self.entry_true_since = t

        if (not self.entry_confirmed) and (t - self.entry_true_since >= ENTRY_CONFIRM_SECONDS):
            self.entry_confirmed = True
            beep("entry")

            entry_price = float(price_s)
            if side == "BUY":
                sl_price = entry_price - (stop_pips * pip_sz)
                tp_price = entry_price + (tp_pips * pip_sz)
            else:
                sl_price = entry_price + (stop_pips * pip_sz)
                tp_price = entry_price - (tp_pips * pip_sz)

            now_dt = datetime.now()

            # ✅ Si trading réel activé => on envoie un vrai ordre MT5
            if entry_signal_live:
                try:
                    self.add_log(f"[AUTO] SIGNAL {side} | conf={conf:.1f} | ia_best={float(ia_best):.2f} | risk={float(risk_against_val):.2f} | lots≈{float(lots_robot):.2f}", "info")
                except Exception:
                    pass
                ok = self.live_send_order(side, float(sl_price), float(tp_price), float(stop_pips), ai_prob=ai_prob_for_risk)
                if ok:
                    # on évite d'ouvrir un trade fictif
                    self.robot_trade = None
                else:
                    # si ordre refusé, on repasse en attente
                    self.entry_confirmed = False
                # on stop ici (pas de simulation)
                self.after(300, self.loop)
                return

            row_base = {
                "schema_version": SCHEMA_VERSION,
                "trade_id": str(uuid.uuid4()),
                "status": "OPEN",
                "ts_open": now_dt.isoformat(timespec="seconds"),
                "ts_close": "",
                "duration_sec": "",

                "symbol_ui": self.symbol.get(),
                "symbol_mt5": self.mt5_symbol or "",
                "side": side,
                "tf_signal": self.tf_signal.get(),
                "tf_context": self.tf_context.get(),
                "candle_time_signal": self.sig_candle_time or "",
                "candle_time_context": self.ctx_candle_time or "",
                "hour_open": int(now_dt.hour),
                "weekday_open": int(now_dt.weekday()),

                "entry_price": float(entry_price),
                "sl_price": float(sl_price),
                "tp_price": float(tp_price),
                "stop_pips": float(stop_pips),
                "tp_pips": float(tp_pips),
                "lots": float(lots_robot),
                "pip_size": float(pip_sz),
                "pip_value_1lot": float(pip_value_1lot),

                # dynamic risk (v11) - backtest: risque FIXE (pas de dyn IA)
                "ai_prob": (float(ai_prob) if ai_prob is not None else ""),
                "risk_pct_used": float(risk_pct_used),
                "risk_amount": float(risk_amount_robot),
                "risk_mode": str(risk_mode),
                "spread_price": float(spread_price) if spread_price is not None else "",
                "spread_pips": float(spread_pips) if spread_pips is not None else "",

                "score_up_signal": float(su_s),
                "score_up_context": float(su_c),
                "score_up_final": float(score_up_final),
                "risk_against": safe_float(risk_against, 999.0) if risk_against is not None else "",
                "conf": float(conf),
                "align": float(align),
                "vol_pen_signal": float(vol_pen),
                "setup_ok": int(setup_ok),
                "entry_confirm_seconds": float(ENTRY_CONFIRM_SECONDS),
                "goal_pct": float(goal_pct),
                "goal_amount": float(goal_amount),
                "gain_pot": float(gain_pot),
                "goal_hit": "",

                "sig_rsi": float(self.sig_feats["rsi"]),
                "sig_ema9": float(self.sig_feats["ema9"]),
                "sig_ema21": float(self.sig_feats["ema21"]),
                "sig_atr": float(self.sig_feats["atr"]),
                "sig_atr_mean80": float(self.sig_feats["atr_mean80"]),
                "sig_trend_up": int(self.sig_feats["trend_up"]),
                "sig_dist_ema21": float(self.sig_feats["dist_ema21"]),
                "sig_dist_ema21_atr": float(self.sig_feats["dist_ema21_atr"]),
                "sig_body": float(self.sig_feats["body"]),
                "sig_range": float(self.sig_feats["range"]),
                "sig_wick_up": float(self.sig_feats["wick_up"]),
                "sig_wick_down": float(self.sig_feats["wick_down"]),
                "sig_volume": float(self.sig_feats["volume"]),
                "sig_ret1": float(self.sig_feats["ret1"]),
                "sig_ret3": float(self.sig_feats["ret3"]),
                "sig_ret10": float(self.sig_feats["ret10"]),

                "ctx_rsi": float(self.ctx_feats["rsi"]),
                "ctx_ema9": float(self.ctx_feats["ema9"]),
                "ctx_ema21": float(self.ctx_feats["ema21"]),
                "ctx_atr": float(self.ctx_feats["atr"]),
                "ctx_atr_mean80": float(self.ctx_feats["atr_mean80"]),
                "ctx_trend_up": int(self.ctx_feats["trend_up"]),
                "ctx_dist_ema21": float(self.ctx_feats["dist_ema21"]),
                "ctx_dist_ema21_atr": float(self.ctx_feats["dist_ema21_atr"]),
                "ctx_body": float(self.ctx_feats["body"]),
                "ctx_range": float(self.ctx_feats["range"]),
                "ctx_wick_up": float(self.ctx_feats["wick_up"]),
                "ctx_wick_down": float(self.ctx_feats["wick_down"]),
                "ctx_volume": float(self.ctx_feats["volume"]),
                "ctx_ret1": float(self.ctx_feats["ret1"]),
                "ctx_ret3": float(self.ctx_feats["ret3"]),
                "ctx_ret10": float(self.ctx_feats["ret10"]),

                "result": "",
                "close_price": "",
                "pnl_est": "",
                "pips_real": "",
                "mfe_pips": "",
                "mae_pips": "",

                "robot_balance_before": float(self.robot_balance),
                "robot_balance_after": "",
                "robot_profit_total": float(self.robot_profit),
                "robot_trades": int(self.robot_trades),
                "robot_winrate": float((self.robot_wins / self.robot_trades) * 100) if self.robot_trades > 0 else 0.0,
            }

            self.robot_open_trade(row_base)
            self.lbl_robot.config(text=f"Robot: trade ouvert ✅ ({side}) | lots {lots_robot:.2f} | objectif {goal_pct:.1f}%")
    else:
        self.entry_true_since = None
        if self.entry_confirmed:
            if self.entry_false_since is None:
                self.entry_false_since = t
            if t - self.entry_false_since >= END_CONFIRM_SECONDS:
                self.entry_confirmed = False
        else:
            self.entry_false_since = None

    self.after(300, self.loop)

Assistant.set_status_dot = set_status_dot
Assistant.log_bug = log_bug
Assistant.on_bug_selected = on_bug_selected
Assistant.mt5_force_reconnect = mt5_force_reconnect

Assistant.live_has_position = live_has_position
Assistant.live_pip_value_1lot = live_pip_value_1lot
Assistant.live_calc_lots = live_calc_lots
Assistant.live_send_order = live_send_order

# =====================
# BACKTEST DATASET (génération sur historique)
# =====================
def _ensure_csv_path(path: Path):
    if path.exists():
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(ROBOT_HEADERS)

def _append_trade_to_csv(path: Path, row: dict):
    _ensure_csv_path(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow([row.get(h, "") for h in ROBOT_HEADERS])
        f.flush()

def _assistant_open_last_backtest_csv(self):
    if not getattr(self, "bt_last_file", None):
        self.bt_status_var.set("Backtest: aucun fichier pour l'instant.")
        return
    try:
        os.startfile(str(self.bt_last_file))
        self.bt_status_var.set(f"Backtest: ouvert {Path(self.bt_last_file).name}")
    except Exception:
        self.bt_status_var.set("Backtest: impossible d'ouvrir le fichier.")

def _assistant_start_backtest(self):
    if getattr(self, "bt_running", False):
        self.bt_status_var.set("Backtest: déjà en cours…")
        return
    self.bt_running = True
    self.bt_status_var.set("Backtest: démarrage…")
    th = threading.Thread(target=_assistant_run_backtest, args=(self,), daemon=True)
    th.start()


def _assistant_run_backtest(self):
    """BACKTEST BRUT (diagnostic)
    Objectif: générer un dataset quoi qu'il arrive, sans filtres stricts (IA/setup_ok/align/spread).
    - 1 trade par point (avec 'step')
    - sortie: TP/SL si touché dans max_fwd bougies, sinon TIMEOUT (close au dernier prix)
    """
    try:
        if not mt5_ensure_initialized():
            self.bt_status_var.set("Backtest: MT5 non connecté.")
            self.bt_running = False
            return

        sym_ui = self.symbol.get()
        tf_sig = self.tf_signal.get()
        tf_ctx = self.tf_context.get()

        days_back = int(max(1, safe_float(self.bt_days_back_var.get(), 60)))
        max_trades = int(max(10, safe_float(self.bt_max_trades_var.get(), 1500)))

        # paramètres vitesse
        step = int(max(1, safe_float(getattr(self, "bt_step_var", None).get() if getattr(self, "bt_step_var", None) is not None else 1, 1)))
        max_fwd = int(max(50, safe_float(getattr(self, "bt_max_forward_var", None).get() if getattr(self, "bt_max_forward_var", None) is not None else 500, 500)))

        dt_to = datetime.now()
        dt_from = dt_to - pd.Timedelta(days=days_back)

        self.bt_status_var.set(f"Backtest BRUT: téléchargement historique {days_back}j…")
        df_sig, mt5_sym, err = fetch_ohlc_range(sym_ui, tf_sig, dt_from, dt_to)
        if err or df_sig is None or len(df_sig) < 200:
            self.bt_status_var.set(
                f"Backtest: historique insuffisant ({len(df_sig) if df_sig is not None else 0} bougies). "
                "Ouvre MT5 et charge l'historique (PageUp), puis réessaie."
            )
            self.bt_running = False
            return

        # contexte optionnel (pas de filtre)
        df_ctx, _, _ = fetch_ohlc_range(sym_ui, tf_ctx, dt_from, dt_to)
        ctx_times = df_ctx["time"].values if (df_ctx is not None and len(df_ctx) > 120) else None

        # fichier sortie
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = DOCS_DIR / f"backtest_{ui_to_mt5_symbol(sym_ui)}_{tf_sig}_{tf_ctx}_{stamp}.csv"
        _ensure_csv_path(out_path)
        self.bt_last_file = out_path

        # arrays
        sig_high = df_sig["high"].astype(float).to_numpy()
        sig_low = df_sig["low"].astype(float).to_numpy()
        sig_close = df_sig["close"].astype(float).to_numpy()

        # paramètres SL/TP
        stop_pips = max(0.0001, safe_float(self.stop_pips_var.get(), 10.0))
        tp_pips = max(0.0, safe_float(self.tp_pips_var.get(), 15.0))
        pip_sz = float(self.current_pip_size())

        # compte robot local (pour colonnes)
        robot_balance = safe_float(self.robot_balance_start_var.get(), 1000.0)
        robot_trades = 0
        robot_wins = 0
        robot_profit = 0.0

        def calc_lots_for_stop(balance: float, stop_pips_: float):
            riskpct = max(0.0, safe_float(self.robot_riskpct_var.get(), 1.0)) / 100.0
            pip_value_1lot = max(0.0001, safe_float(self.pipvalue_var.get(), 10.0))
            risk_amount = balance * riskpct
            lots = risk_amount / (stop_pips_ * pip_value_1lot) if stop_pips_ > 0 else 0.0
            return float(lots), float(risk_amount), float(pip_value_1lot)

        def get_ctx_slice(tstamp):
            if df_ctx is None or ctx_times is None:
                return None
            pos = np.searchsorted(ctx_times, np.array(tstamp, dtype=ctx_times.dtype), side="right") - 1
            if pos < 80:
                return None
            start = max(0, pos - (OUTPUTSIZE - 1))
            return df_ctx.iloc[start : pos + 1].copy()

        n = len(df_sig)
        warmup = min(120, n - 3)
        if warmup < 80:
            self.bt_status_var.set(f"Backtest: pas assez de bougies (n={n}).")
            self.bt_running = False
            return

        bt_start_time = time.time()
        trades_written = 0

        for i in range(warmup, n - 2, step):
            if trades_written >= max_trades:
                break

            start_i = max(0, i - (OUTPUTSIZE - 1))
            df_win = df_sig.iloc[start_i : i + 1].copy()
            if len(df_win) < 80:
                continue

            t_sig = as_pydt(df_sig["time"].iloc[i])
            df_ctx_win = get_ctx_slice(t_sig)
            df_ctx_used = df_ctx_win if (df_ctx_win is not None and len(df_ctx_win) >= 80) else df_win

            # scores (informatifs)
            _, su_s, _, extra_s = compute_score(df_win)
            _, su_c, _, _ = compute_score(df_ctx_used)
            score_up_final = float(np.clip(W_SIGNAL * su_s + W_CONTEXT * su_c, 0, 100))
            score_down_final = 100.0 - score_up_final
            align = 1.0 - min(abs(su_s - su_c) / 60.0, 1.0)
            vol_pen = float(extra_s.get("vol_penalty", 0.0))

            # side brut: direction dominante (score) + filtre IA optionnel (comparaison IA ON/OFF)
            side_score = "BUY" if (score_up_final >= 50.0) else "SELL"
            side = side_score

            # --- IA (si activée): on calcule P(TP) BUY/SELL et on filtre réellement ---
            th_ia = float(np.clip(safe_float(self.ia_threshold_var.get(), 0.60), 0.0, 1.0))
            hour_open = int(as_pydt(df_sig["time"].iloc[i]).hour)
            weekday_open = int(as_pydt(df_sig["time"].iloc[i]).weekday())

            feature_base = {
                "score_up_signal": safe_float(su_s, np.nan),
                "score_up_context": safe_float(su_c, np.nan),
                "score_up_final": safe_float(score_up_final, np.nan),
                "align": safe_float(align, np.nan),
                "vol_pen_signal": safe_float(vol_pen, np.nan),
                "stop_pips": float(stop_pips),
                "tp_pips": float(tp_pips),
                "spread_pips": 0.0,
                "spread_price": 0.0,
                "hour_open": hour_open,
                "weekday_open": weekday_open,
            }

            ai_prob_buy = ia_predict_proba(self.ia_model_buy, self.ia_cols_buy, {**feature_base, "side": "BUY"})
            ai_prob_sell = ia_predict_proba(self.ia_model_sell, self.ia_cols_sell, {**feature_base, "side": "SELL"})
            ia_has = (ai_prob_buy is not None) and (ai_prob_sell is not None)

            ia_used = 1 if tk_bool(self.ia_on.get()) else 0
            ia_choice = side_score
            ia_best = None
            ia_gate_pass = 1

            if tk_bool(self.ia_on.get()) and ia_has:
                ia_choice = "BUY" if float(ai_prob_buy) >= float(ai_prob_sell) else "SELL"
                ia_best = float(ai_prob_buy) if ia_choice == "BUY" else float(ai_prob_sell)
                ia_gate_pass = 1 if ia_best >= th_ia else 0
                if not ia_gate_pass:
                    # IA activée : on saute ce trade (comparaison IA vs sans IA)
                    continue
                side = ia_choice
            risk_against = score_down_final if side == "BUY" else score_up_final
            conf = confidence_score(score_up_final, align, vol_pen, True, "UP" if side == "BUY" else "DOWN")

            lots, risk_amount, pip_value_1lot = calc_lots_for_stop(robot_balance, stop_pips)
            if lots <= 0:
                continue

            entry_price = float(sig_close[i])
            if side == "BUY":
                sl_price = entry_price - (stop_pips * pip_sz)
                tp_price = entry_price + (tp_pips * pip_sz)
            else:
                sl_price = entry_price + (stop_pips * pip_sz)
                tp_price = entry_price - (tp_pips * pip_sz)

            j_end = min(n, i + 1 + max_fwd)
            hi_arr = sig_high[i + 1 : j_end]
            lo_arr = sig_low[i + 1 : j_end]

            if side == "BUY":
                best = float(((hi_arr - entry_price) / (pip_sz + 1e-12)).max(initial=0.0))
                worst = float(((lo_arr - entry_price) / (pip_sz + 1e-12)).min(initial=0.0))
                hit_sl_arr = lo_arr <= sl_price
                hit_tp_arr = hi_arr >= tp_price
            else:
                best = float(((entry_price - lo_arr) / (pip_sz + 1e-12)).max(initial=0.0))
                worst = float(((entry_price - hi_arr) / (pip_sz + 1e-12)).min(initial=0.0))
                hit_sl_arr = hi_arr >= sl_price
                hit_tp_arr = lo_arr <= tp_price

            hit_any = hit_sl_arr | hit_tp_arr
            if hit_any.any():
                k = int(hit_any.argmax())
                exit_idx = (i + 1) + k
                if bool(hit_sl_arr[k]) and bool(hit_tp_arr[k]):
                    result = "SL"
                    close_price = sl_price
                elif bool(hit_tp_arr[k]):
                    result = "TP"
                    close_price = tp_price
                else:
                    result = "SL"
                    close_price = sl_price
            else:
                # TIMEOUT
                exit_idx = j_end - 1
                close_price = float(sig_close[exit_idx])
                if side == "BUY":
                    result = "TP" if close_price >= entry_price else "SL"
                else:
                    result = "TP" if close_price <= entry_price else "SL"

            mfe_pips = float(best)
            mae_pips = float(-worst)

            ts_open = as_pydt(df_sig["time"].iloc[i])
            ts_close = as_pydt(df_sig["time"].iloc[exit_idx])
            duration = (ts_close - ts_open).total_seconds()

            move = (float(close_price) - entry_price)
            if side == "SELL":
                move = -move
            pips_real = move / (pip_sz + 1e-12)
            pnl_est = lots * pips_real * pip_value_1lot

            balance_before = float(robot_balance)
            robot_trades += 1
            robot_profit += pnl_est
            robot_balance += pnl_est
            if pnl_est > 0:
                robot_wins += 1
            winrate = (robot_wins / robot_trades) * 100.0 if robot_trades > 0 else 0.0

            sig_feats = compute_features(df_win)
            ctx_feats = compute_features(df_ctx_used)

            row = {
                "ts_open": ts_open.isoformat(timespec="seconds"),
                "ts_close": ts_close.isoformat(timespec="seconds"),
                "duration_sec": float(duration),
                "symbol_ui": sym_ui,
                "symbol_mt5": mt5_sym or "",
                "side": side,
                "tf_signal": tf_sig,
                "tf_context": tf_ctx,
                "entry_price": float(entry_price),
                "sl_price": float(sl_price),
                "tp_price": float(tp_price),
                "stop_pips": float(stop_pips),
                "tp_pips": float(tp_pips),
                "lots": float(lots),
                "pip_size": float(pip_sz),
                "pip_value_1lot": float(pip_value_1lot),
                "score_up_signal": float(su_s),
                "score_up_context": float(su_c),
                "score_up_final": float(score_up_final),
                "risk_against": safe_float(risk_against, 999.0),
                "conf": float(conf),
                "align": float(align),
                "vol_pen_signal": float(vol_pen),
                "setup_ok": 1,
                "sig_rsi": float(sig_feats["rsi"]),
                "sig_ema9": float(sig_feats["ema9"]),
                "sig_ema21": float(sig_feats["ema21"]),
                "sig_atr": float(sig_feats["atr"]),
                "ctx_rsi": float(ctx_feats["rsi"]),
                "ctx_ema9": float(ctx_feats["ema9"]),
                "ctx_ema21": float(ctx_feats["ema21"]),
                "ctx_atr": float(ctx_feats["atr"]),
                "result": result,
                "close_price": float(close_price),
                "pnl_est": float(pnl_est),
                "pips_real": float(pips_real),
                "mfe_pips": float(mfe_pips),
                "mae_pips": float(mae_pips),
                "robot_balance_before": float(balance_before),
                "robot_balance_after": float(robot_balance),
                "robot_profit_total": float(robot_profit),
                "robot_trades": int(robot_trades),
                "robot_winrate": float(winrate),
            }

            _append_trade_to_csv(out_path, row)
            trades_written += 1

            if trades_written % 200 == 0:
                elapsed = int(time.time() - bt_start_time)
                self.bt_status_var.set(f"Backtest BRUT: {trades_written}/{max_trades} trades | {elapsed}s | i={i}/{n} | step={step}")

        self.bt_status_var.set(f"Backtest: terminé ✅ {trades_written} trades | fichier: {out_path.name}")
    except Exception as e:
        try:
            self.bt_status_var.set(f"Backtest: erreur: {e}")
        except Exception:
            pass
    finally:
        self.bt_running = False


# =====================
# Bind methods (fix launch)
# =====================
Assistant.loop = _assistant_loop
Assistant.start_backtest = _assistant_start_backtest
Assistant.open_last_backtest_csv = _assistant_open_last_backtest_csv
Assistant.live_check_closed_and_log = live_check_closed_and_log


def reload_ia_models(self, mode_name: str):
    """Recharge les 2 modèles IA (BUY/SELL) selon le mode sélectionné."""
    try:
        buy_path, sell_path = get_ia_model_paths(mode_name)
        self.ia_model_buy, self.ia_cols_buy = load_ia_pack(buy_path)
        self.ia_model_sell, self.ia_cols_sell = load_ia_pack(sell_path)
        if self.ia_model_buy is None or self.ia_model_sell is None:
            self.add_log(f"IA mode={mode_name}: modèle(s) manquant(s). Attendu: {buy_path.name} / {sell_path.name}", "warning")
            try:
                self.lbl_ia.config(text=f"IA: modèle(s) manquant(s) ({mode_name})")
            except Exception:
                pass
        else:
            self.add_log(f"IA mode={mode_name}: modèles chargés ✅ ({buy_path.name} / {sell_path.name})", "info")
            try:
                self.lbl_ia.config(text=f"IA: {mode_name} (BUY/SELL)")
            except Exception:
                pass
    except Exception as e:
        self.add_log(f"Erreur reload IA: {e}", "error")



# =====================
# Auto IA mode (KMeans K=4) selon régime (data-driven mapping)
# =====================

def auto_k4_load(self):
    """Charge regime_kmeans_k4.joblib + mapping json. Lazy-load."""
    if getattr(self, "_auto_k4_loaded", False):
        return True
    try:
        if not REGIME_KMEANS_PATH.exists() or not REGIME_MAP_PATH.exists():
            self.add_log(f"[AUTO-K4] Fichiers régime manquants. Attendu: {REGIME_KMEANS_PATH.name} + {REGIME_MAP_PATH.name}", "warning")
            return False

        pack = joblib.load(REGIME_KMEANS_PATH)
        with open(REGIME_MAP_PATH, "r", encoding="utf-8") as f:
            mp = json.load(f)

        # expected: {"cluster_to_mode": {"0":"STRICT"...}}
        cluster_to_mode = mp.get("cluster_to_mode", mp)
        if not isinstance(cluster_to_mode, dict):
            self.add_log("[AUTO-K4] Mapping JSON invalide (cluster_to_mode).", "error")
            return False

        self._auto_k4_pack = pack
        self._auto_k4_map = {str(k): str(v).upper() for k, v in cluster_to_mode.items()}
        self._auto_k4_loaded = True
        self.add_log("[AUTO-K4] Régime K=4 chargé ✅", "info")
        # Auto-seuil IA selon le mode courant
        if getattr(self, "ia_auto_cluster_k4", None) is not None and self.ia_auto_cluster_k4.get():
            try:
                cur_mode = self.ia_mode.get()
                thr = IA_THRESHOLDS_BY_MODE.get(cur_mode, None)
                if thr is not None:
                    self.ia_threshold_var.set(f"{thr:.2f}")
                    self.add_log(f"[AUTO-K4] Seuil IA auto: mode={cur_mode} → {thr:.2f}", "info")
            except Exception:
                pass
        return True
    except Exception as e:
        try:
            self.add_log(f"[AUTO-K4] Erreur chargement: {e}", "error")
        except Exception:
            pass
        return False


def auto_k4_compute_regime_row(self, align_value: float):
    """Construit une ligne de features régime selon les colonnes attendues par le pack KMeans."""
    if self._auto_k4_pack is None:
        return None
    cols = self._auto_k4_pack.get("regime_feature_cols", [])
    if not cols:
        return None

    # Build dict from current context/signal features (already computed by the bot)
    d = {}

    # ctx_* from self.ctx_feats
    try:
        cf = getattr(self, "ctx_feats", {}) or {}
        for k in ("atr", "atr_mean80", "trend_up", "dist_ema21_atr", "range", "ret1", "ret3", "ret10"):
            if k in cf:
                if k == "atr": d["ctx_atr"] = float(cf[k])
                elif k == "atr_mean80": d["ctx_atr_mean80"] = float(cf[k])
                elif k == "trend_up": d["ctx_trend_up"] = int(cf[k])
                elif k == "dist_ema21_atr": d["ctx_dist_ema21_atr"] = float(cf[k])
                elif k == "range": d["ctx_range"] = float(cf[k])
                elif k == "ret1": d["ctx_ret1"] = float(cf[k])
                elif k == "ret3": d["ctx_ret3"] = float(cf[k])
                elif k == "ret10": d["ctx_ret10"] = float(cf[k])
    except Exception:
        pass

    # sig_* from self.sig_feats
    try:
        sf = getattr(self, "sig_feats", {}) or {}
        for k in ("atr", "atr_mean80", "trend_up", "dist_ema21_atr", "range", "ret1", "ret3", "ret10"):
            if k in sf:
                if k == "atr": d["sig_atr"] = float(sf[k])
                elif k == "atr_mean80": d["sig_atr_mean80"] = float(sf[k])
                elif k == "trend_up": d["sig_trend_up"] = int(sf[k])
                elif k == "dist_ema21_atr": d["sig_dist_ema21_atr"] = float(sf[k])
                elif k == "range": d["sig_range"] = float(sf[k])
                elif k == "ret1": d["sig_ret1"] = float(sf[k])
                elif k == "ret3": d["sig_ret3"] = float(sf[k])
                elif k == "ret10": d["sig_ret10"] = float(sf[k])
    except Exception:
        pass

    d["align"] = float(align_value) if align_value is not None else 0.0

    # Derived like in training script (must match column names)
    eps = 1e-12
    # vol ratios
    if "ctx_atr" in d and "ctx_atr_mean80" in d:
        d["vol_ctx_ratio"] = float(d["ctx_atr"] / (d["ctx_atr_mean80"] + eps))
    if "sig_atr" in d and "sig_atr_mean80" in d:
        d["vol_sig_ratio"] = float(d["sig_atr"] / (d["sig_atr_mean80"] + eps))
    # dist abs
    if "ctx_dist_ema21_atr" in d:
        d["ctx_dist_abs"] = float(abs(d["ctx_dist_ema21_atr"]))
    if "sig_dist_ema21_atr" in d:
        d["sig_dist_abs"] = float(abs(d["sig_dist_ema21_atr"]))
    # range/atr
    if "ctx_range" in d and "ctx_atr" in d:
        d["ctx_range_atr"] = float(d["ctx_range"] / (abs(d["ctx_atr"]) + eps))
    if "sig_range" in d and "sig_atr" in d:
        d["sig_range_atr"] = float(d["sig_range"] / (abs(d["sig_atr"]) + eps))
    # ret energy
    if any(k in d for k in ("ctx_ret1","ctx_ret3","ctx_ret10")):
        d["ctx_ret_energy"] = float(abs(d.get("ctx_ret1",0.0)) + abs(d.get("ctx_ret3",0.0)) + abs(d.get("ctx_ret10",0.0)))
    if any(k in d for k in ("sig_ret1","sig_ret3","sig_ret10")):
        d["sig_ret_energy"] = float(abs(d.get("sig_ret1",0.0)) + abs(d.get("sig_ret3",0.0)) + abs(d.get("sig_ret10",0.0)))

    # Build row in expected order, fill missing with 0
    row = [float(d.get(c, 0.0)) for c in cols]
    return np.array(row, dtype=float).reshape(1, -1)


def auto_k4_predict_cluster(self, align_value: float):
    """Retourne (cluster:int, mode_name:str) ou (None,None)."""
    if not self.auto_k4_load():
        return None, None
    row = self.auto_k4_compute_regime_row(align_value)
    if row is None:
        return None, None

    scaler = self._auto_k4_pack.get("scaler", None)
    kmeans = self._auto_k4_pack.get("kmeans", None)
    if scaler is None or kmeans is None:
        return None, None

    Xs = scaler.transform(row)
    cluster = int(kmeans.predict(Xs)[0])

    raw = self._auto_k4_map.get(str(cluster), "EQUILIBRE")
    mode_name = REGIME_MODE_TRANSLATE.get(raw.upper(), "Équilibré")
    return cluster, mode_name


def auto_k4_update_mode(self, align_value: float):
    """Met à jour le mode IA en fonction du cluster (stabilité + cooldown)."""
    now = time.time()
    cluster, mode_name = self.auto_k4_predict_cluster(align_value)
    if cluster is None or mode_name is None:
        return

    # UI vars
    try:
        self.regime_cluster_var.set(str(cluster))
        self.regime_mode_var.set(mode_name)
    except Exception:
        pass

    # Initialize current
    if not getattr(self, "_auto_k4_current_mode", None):
        self._auto_k4_current_mode = self.ia_mode.get()

    cur = self._auto_k4_current_mode
    if mode_name == cur:
        self._auto_k4_candidate_mode = None
        self._auto_k4_candidate_count = 0
        return

    # cooldown
    if now - float(getattr(self, "_auto_k4_last_switch_ts", 0.0)) < float(getattr(self, "_auto_k4_cooldown_sec", 600)):
        # still show but don't switch
        return

    # candidate persistence
    if self._auto_k4_candidate_mode != mode_name:
        self._auto_k4_candidate_mode = mode_name
        self._auto_k4_candidate_count = 1
    else:
        self._auto_k4_candidate_count += 1

    if self._auto_k4_candidate_count >= int(getattr(self, "_auto_k4_confirm_n", 5)):
        # apply switch
        self._auto_k4_current_mode = mode_name
        self._auto_k4_last_switch_ts = now
        self._auto_k4_candidate_mode = None
        self._auto_k4_candidate_count = 0

        try:
            self.ia_mode.set(mode_name)
        except Exception:
            pass
        # Auto-seuil IA selon le mode (Option 1)
        try:
            thr = IA_THRESHOLDS_BY_MODE.get(mode_name, None)
            if thr is not None:
                self.ia_threshold_var.set(f"{thr:.2f}")
                self.add_log(f"[AUTO-K4] Seuil IA auto: mode={mode_name} → {thr:.2f}", "info")
        except Exception:
            pass
        try:
            self.reload_ia_models(mode_name)
        except Exception as e:
            self.add_log(f"[AUTO-K4] reload IA failed: {e}", "error")
            return

        self.add_log(f"[AUTO-K4] Régime={cluster} → Mode IA={mode_name} (switch ✅)", "info")


# bind methods
Assistant.auto_k4_load = auto_k4_load
Assistant.auto_k4_compute_regime_row = auto_k4_compute_regime_row
Assistant.auto_k4_predict_cluster = auto_k4_predict_cluster
Assistant.auto_k4_update_mode = auto_k4_update_mode



# =========================
# Chat IA (API locale) - monkey patch sur la classe Assistant
# =========================
def _chat_append(self, role: str, content: str) -> None:
    try:
        self.chat_text.configure(state="normal")
        self.chat_text.insert("end", f"[{role}] {content}\n")
        self.chat_text.see("end")
        self.chat_text.configure(state="disabled")
    except Exception:
        pass

def _llm_poll_queue(self) -> None:
    try:
        while True:
            role, content = self._llm_queue.get_nowait()
            _chat_append(self, role, content)
    except Exception:
        pass
    self.after(200, lambda: _llm_poll_queue(self))


def _ollama_tags(host: str, timeout: float = 5.0):
    """Retourne la liste des modèles dispo via /api/tags (ou None si inaccessible)."""
    try:
        import urllib.request, json
        url = host.rstrip("/") + "/api/tags"
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="ignore")
        data = json.loads(raw) if raw else {}
        models = []
        for m in (data.get("models") or []):
            name = m.get("name") or m.get("model")
            if name:
                models.append(str(name))
        return models
    except Exception:
        return None

def _ollama_chat(self, messages, timeout_sec: int = 30) -> str:
    """Appelle Ollama en local.
    Compat multi-versions:
      - /api/chat (messages)
      - /api/generate (prompt)
      - /v1/chat/completions (OpenAI compat)
      - fallback CLI: `ollama run <model>`
    """
    host = (self.llm_host.get() or "http://localhost:11434").rstrip("/")
    model = (self.llm_model.get() or "llama3").strip()

    def _post_json(url: str, payload: dict) -> dict:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url, data=data,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8", errors="ignore")
        return json.loads(raw) if raw else {}

    def _messages_to_prompt(msgs):
        # Convertit un chat en prompt simple (pour /api/generate et CLI)
        parts = []
        for m in msgs:
            role = (m.get("role") or "user").upper()
            content = (m.get("content") or "").strip()
            if not content:
                continue
            if role == "SYSTEM":
                parts.append(f"[SYSTEM]\n{content}")
            elif role == "ASSISTANT":
                parts.append(f"[ASSISTANT]\n{content}")
            else:
                parts.append(f"[USER]\n{content}")
        parts.append("[ASSISTANT]\n")
        return "\n\n".join(parts).strip()

    def _try_cli(prompt: str) -> 'Optional[str]':
        # Fallback si l'API HTTP n'est pas dispo: utilise le binaire `ollama`
        try:
            # Windows: évite l'ouverture de fenêtre console
            creationflags = 0
            if os.name == "nt":
                creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            p = subprocess.run(
                [_find_ollama_exe(), "run", model],
                input=prompt.encode("utf-8"),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=max(10, timeout_sec + 10),
                creationflags=creationflags,
            )
            out = (p.stdout or b"").decode("utf-8", errors="ignore").strip()
            err = (p.stderr or b"").decode("utf-8", errors="ignore").strip()
            if out:
                return out
            if err:
                # Si le modèle n'existe pas / ollama pas installé, on remonte l'erreur courte
                return f"Erreur Ollama (CLI): {err}".strip()
            return None
        except FileNotFoundError:
            return None
        except Exception as e:
            return f"Erreur Ollama (CLI): {e}".strip()

    # 1) /api/chat
    try:
        obj = _post_json(host + "/api/chat", {"model": model, "messages": messages, "stream": False})
        if isinstance(obj, dict):
            msg = obj.get("message") or {}
            content = (msg.get("content") or "").strip()
            if content:
                return content
    except urllib.error.HTTPError as e:
        if e.code != 404:
            try:
                body = e.read().decode("utf-8", errors="ignore")
            except Exception:
                body = ""
            return f"Erreur Ollama HTTP {e.code}: {e.reason}. {body}".strip()
    except Exception:
        pass

    # 2) /api/generate
    try:
        prompt = _messages_to_prompt(messages)
        obj = _post_json(host + "/api/generate", {"model": model, "prompt": prompt, "stream": False})
        if isinstance(obj, dict):
            content = (obj.get("response") or "").strip()
            if content:
                return content
    except urllib.error.HTTPError as e:
        if e.code != 404:
            try:
                body = e.read().decode("utf-8", errors="ignore")
            except Exception:
                body = ""
            return f"Erreur Ollama HTTP {e.code}: {e.reason}. {body}".strip()
    except Exception:
        pass

    # 3) OpenAI compat /v1/chat/completions
    try:
        payload = {"model": model, "messages": messages, "temperature": 0.2}
        obj = _post_json(host + "/v1/chat/completions", payload)
        if isinstance(obj, dict):
            choices = obj.get("choices") or []
            if choices:
                msg = (choices[0].get("message") or {})
                content = (msg.get("content") or "").strip()
                if content:
                    return content
    except urllib.error.HTTPError as e:
        # Certaines versions n'ont pas /v1 : on ignore le 404 et on tentera le CLI.
        if e.code != 404:
            try:
                body = e.read().decode("utf-8", errors="ignore")
            except Exception:
                body = ""
            return f"Erreur Ollama HTTP {e.code}: {e.reason}. {body}".strip()
    except Exception:
        pass

    # 4) Fallback CLI
    cli_out = _try_cli(_messages_to_prompt(messages))
    if cli_out:
        return cli_out

        models = _ollama_tags(host)
    if models is not None:
        if len(models) == 0:
            exe = _resolve_ollama_exe() or "ollama"
            return ("Ollama répond (HTTP OK) mais aucun modèle n'est installé (curl /api/tags -> models=[]). "
                    "Installe/charge un modèle puis réessaie. Exemple:\n"
                    f"  {exe} pull {model}\n"
                    f"  {exe} run {model}\n"
                    "Ensuite, vérifie avec: curl http://localhost:11434/api/tags")
        else:
            models_str = ", ".join(models[:15])
            more = " ..." if len(models) > 15 else ""
            return ("Impossible d'utiliser le modèle demandé avec l'API Ollama. "
                    f"Modèles disponibles: {models_str}{more}. "
                    f"Sélectionne-en un dans l'interface (ex: {models[0]}).")
    return ("Impossible de joindre Ollama en HTTP (endpoints /api/* ou /v1/*). "
            "1) Vérifie que le serveur tourne: `ollama serve` (ou service Ollama actif). "
            "2) Test rapide: `curl http://localhost:11434/api/tags`. "
            "3) Si l'API HTTP n'est pas dispo mais que `ollama run` marche, active le fallback CLI (déjà intégré).")


def _llm_send_async(self, user_text: str, system_hint: str = "", is_auto: bool = False) -> None:
    if not getattr(self, "llm_enabled", None):
        return
    if not self.llm_enabled.get():
        return
    if getattr(self, "_llm_busy", False):
        # Déjà en train de générer → on met en file d'attente (dernier message gagne)
        self._llm_pending = (user_text, system_hint, is_auto)
        now = time.time()
        # Évite de spammer "occupé" dans le journal/Chat
        last = getattr(self, "_llm_last_busy_notice_ts", 0.0) or 0.0
        if (not is_auto) and (now - last) > 5.0:
            self._llm_last_busy_notice_ts = now
            try:
                self._llm_queue.put(("info", "LLM occupé… je mets ta demande en attente."))
            except Exception:
                pass
        return
    self._llm_busy = True
    def worker():
        try:
            msgs = []
            if system_hint:
                msgs.append({"role": "system", "content": system_hint})
            msgs.append({"role": "user", "content": user_text})
            ans = _ollama_chat(self, msgs)
            self._llm_queue.put(("assistant", ans))
        finally:
            self._llm_busy = False
            # Si une demande a été mise en attente pendant la génération, on l'envoie maintenant
            pending = getattr(self, "_llm_pending", None)
            self._llm_pending = None
            if pending:
                try:
                    txt, hint, auto = pending
                    # Relance async (va repasser ici si encore occupé)
                    self.after(0, lambda: _llm_send_async(self, txt, hint, is_auto=auto))
                except Exception:
                    pass
    threading.Thread(target=worker, daemon=True).start()

def _chat_send_user(self) -> None:
    text = (self.chat_entry.get() or "").strip()
    if not text:
        return
    self.chat_entry.delete(0, "end")
    _chat_append(self, "you", text)
    _llm_send_async(self, text, system_hint="Tu es l'assistant technique intégré à une application Python Tkinter de trading MT5 (MetaTrader5). Réponds en FR, très concret et actionnable. NE PAS inventer (pas de réglementations/AMF, pas de produit fictif comme 'Tradi'). Si une info manque, dis-le et propose comment la vérifier dans le code/logs. Priorité: diagnostiquer l'erreur affichée et proposer 1-3 étapes ou un patch minimal.", is_auto=False)

def _chat_send_last_error(self) -> None:
    ctx = (getattr(self, "_last_error_context", "") or "").strip()
    if not ctx:
        ctx = "Aucun log/erreur récent détecté. Si tu as une erreur console, colle le traceback ici."
    _chat_append(self, "app", ctx)
    _llm_send_async(
        self,
        "Analyse ce log et dis-moi pourquoi c'est bloqué + quoi changer.\n\nLOG:\n" + ctx,
        system_hint="Tu es l'assistant technique intégré à une application Python Tkinter de trading MT5 (MetaTrader5). Réponds en FR, très concret et actionnable. NE PAS inventer (pas de réglementations/AMF, pas de produit fictif comme 'Tradi'). Si une info manque, dis-le et propose comment la vérifier dans le code/logs. Priorité: diagnostiquer l'erreur affichée et proposer 1-3 étapes ou un patch minimal. Tu aides à diagnostiquer des logs: identifie la cause probable + quoi changer."
    )

def _chat_autopatch(self) -> None:
    ctx = (getattr(self, "_last_error_context", "") or "").strip()
    if not ctx:
        ctx = "Aucun log/erreur récent détecté."
    _chat_append(self, "app", "Auto-patch demandé (proposition uniquement).")
    _llm_send_async(
        self,
        "Propose un correctif minimal (patch/diff ou pseudo-code) pour corriger le problème décrit. "
        "Si tu n'es pas sûr, propose un garde-fou (try/except + valeurs par défaut).\n\nLOG:\n" + ctx,
        system_hint="Tu es un assistant de code. Donne un patch minimal et précis, sans blabla."
    )

# branchement sur la classe (sans modifier le reste)
try:
    Assistant._chat_append = _chat_append
    Assistant._llm_poll_queue = _llm_poll_queue
    Assistant._ollama_chat = _ollama_chat
    Assistant._llm_send_async = _llm_send_async
    Assistant._chat_send_user = _chat_send_user
    Assistant._chat_send_last_error = _chat_send_last_error
    Assistant._chat_autopatch = _chat_autopatch
except Exception:
    pass





# --- Compat: bouton Reset simulation ---

def _reset_robot_account_safe(self):
    """Compat: remet à zéro les variables PnL/robot (sans toucher au compte MT5)."""
    # essaie différentes implémentations selon versions
    for name in ('reset_robot_account','reset_simulation','reset_robot','reset_backtest'):
        if name != '_reset_robot_account_safe' and hasattr(Assistant, name):
            try:
                return getattr(self, name)()
            except Exception:
                pass
    # fallback: efface panneaux UI MT5
    try:
        if hasattr(self, 'refresh_mt5_balance_var'):
            self.refresh_mt5_balance_var(force_clear=True)
    except Exception:
        pass

try:
    if not hasattr(Assistant, 'reset_robot_account'):
        Assistant.reset_robot_account = _reset_robot_account_safe
except Exception:
    pass
# --- Auto refresh MT5 panel (compte & trades) ---

def _auto_refresh_mt5_panel(self):
    """Rafraîchit automatiquement le panneau MT5 (compte + trades) toutes les 3s."""
    try:
        # Ces méthodes existent dans les versions MT5_COMPTE_TRADES_UI_*
        if hasattr(self, 'refresh_mt5_balance_var'):
            self.refresh_mt5_balance_var()
        if hasattr(self, 'refresh_mt5_trades_ui'):
            self.refresh_mt5_trades_ui(days=60, max_rows=400)
    except Exception as e:
        try:
            # log non bloquant
            if hasattr(self, 'log'):
                self.log(f"[warn] auto refresh MT5: {e}")
        except Exception:
            pass
    finally:
        try:
            self.after(3000, self._auto_refresh_mt5_panel)
        except Exception:
            pass

try:
    Assistant._auto_refresh_mt5_panel = _auto_refresh_mt5_panel
except Exception:
    pass

if __name__ == "__main__":

    migrate_v10_csv_to_v11_if_needed()
    ensure_robot_csv()
    app = Assistant()
    # Démarre l'auto-refresh MT5 si la section est active
    try:
        app.after(1000, app._auto_refresh_mt5_panel)
    except Exception:
        pass
    app.mainloop()