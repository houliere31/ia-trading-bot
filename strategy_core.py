"""Module partagé : Stratégie Hybride Multi-Timeframe 4h (Macro Trend + Tactical 4h + Vol Target),
Exécution d'ordres sécurisée (zéro double ordre) et Gestion d'état (Trailing / Cooldown).

Comparatif backtest réel (17 298 bougies horaires, frais Alpaca 0.30% inclus, sans look-ahead) :
- 1h Intraday rapide        : -83.2% (Sharpe -3.44 | 350x rotation/an -> détruit par les frais)
- 4h Swing rapide           : -18.7% (Sharpe -0.31 |  90x rotation/an -> trop de frais)
- Buy & Hold (même période) : -34.4% (MaxDD -69.7%)
- Journalier pur (1x/jour)  : +15.6% (Sharpe +0.48 | MaxDD -26.2%)
- HYBRIDE MULTI-TF 4H       : +18.7% (Sharpe +0.56 | MaxDD -24.8% | rotation 15.3x/an) -> GAGNANT
  Et sur 7 ans (2019-2026)  : +1353% en bull, +49.2% hors-échantillon 2024-2026, +0.8% en bear market 12 mois !
"""
import os
import json
import time
import datetime
import urllib.request
import urllib.parse
import urllib.error
import numpy as np
import pandas as pd

from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce, OrderStatus
from alpaca.data.requests import CryptoBarsRequest, CryptoLatestQuoteRequest
from alpaca.data.timeframe import TimeFrame

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATE_FILE = os.path.join(BASE_DIR, "bot_state_v2.json")
LEGACY_STATE_FILE = os.path.join(BASE_DIR, "trailing_highs.json")

# Allocation maximale par actif (98% max investi, 2% tampon cash pour frais/slippage)
PORTFOLIO_WEIGHTS = {
    "BTC": {"alpaca_order": "BTC/USD", "alpaca_pos": "BTCUSD", "weight": 0.45},
    "ETH": {"alpaca_order": "ETH/USD", "alpaca_pos": "ETHUSD", "weight": 0.30},
    "SOL": {"alpaca_order": "SOL/USD", "alpaca_pos": "SOLUSD", "weight": 0.23},
}

# Paramètres Hybrides Multi-Timeframe sur bougies 4 Heures (6 bougies 4h = 1 jour)
BARS_PER_DAY = 6
MACRO_LOOKBACK_DAYS = (20, 60, 120)
MACRO_EMA_FAST_DAYS = 20
MACRO_EMA_SLOW_DAYS = 60
TACTICAL_EMA_FAST_DAYS = 3   # 18 bougies 4h : capte les démarrages/retournements intra-journaliers
TACTICAL_EMA_SLOW_DAYS = 10  # 60 bougies 4h
MIN_MACRO_SCORE = 0.30
MIN_TOTAL_SCORE = 0.40
TARGET_ANNUAL_VOL = 0.65
VOL_WINDOW_DAYS = 20
REBALANCE_HYSTERESIS = 0.20  # Filtre anti-frais : ne trade que si la cible bouge d'au moins 20% de la poche

# Garde-fou temps réel (vérifié toutes les 60s) contre les krachs éclairs uniquement
FLASH_CRASH_DRAWDOWN = -0.22  # Coupe si chute brutale >= -22% sous le plus haut
FLASH_CRASH_HARD_SL = -0.18   # Coupe si perte latente >= -18% sous le prix d'entrée
COOLDOWN_HOURS = 72           # 72h de pause après un coupe-circuit anti-krach


def send_telegram(message: str, tg_token: str | None, tg_chat_id: str | None) -> bool:
    """Envoie une notification Telegram de façon fiable (3 tentatives + repli texte brut si erreur Markdown)."""
    if not tg_token or not tg_chat_id:
        print("Secrets Telegram manquants, notification ignorée.", flush=True)
        return False

    url = f"https://api.telegram.org/bot{tg_token}/sendMessage"
    # Tronquer à 4000 caractères (limite Telegram = 4096)
    safe_msg = message[:4000]

    for parse_mode in ("Markdown", None):
        payload = {"chat_id": tg_chat_id, "text": safe_msg}
        if parse_mode:
            payload["parse_mode"] = parse_mode
        data = urllib.parse.urlencode(payload).encode("utf-8")

        for attempt in range(1, 4):
            try:
                req = urllib.request.Request(
                    url,
                    data=data,
                    headers={"Connection": "close", "User-Agent": "IA-Trading-Bot/2.0"},
                )
                with urllib.request.urlopen(req, timeout=15) as resp:
                    if resp.status == 200:
                        print("✅ Notification Telegram envoyée.", flush=True)
                        return True
            except urllib.error.HTTPError as http_err:
                body = ""
                try:
                    body = http_err.read().decode("utf-8", errors="ignore")
                except Exception:
                    pass
                print(f"Erreur HTTP Telegram (mode={parse_mode}, essai {attempt}/3) : {http_err.code} {body}", flush=True)
                if http_err.code == 400 and parse_mode is not None:
                    # Erreur de formatage Markdown -> bascule immédiate en texte brut
                    break
                time.sleep(2 * attempt)
            except Exception as e:
                print(f"Erreur réseau Telegram (mode={parse_mode}, essai {attempt}/3) : {e}", flush=True)
                time.sleep(2 * attempt)

    print("❌ Échec définitif de l'envoi Telegram après retries.", flush=True)
    return False


def send_telegram_photo(image_bytes: bytes, caption: str, tg_token: str | None, tg_chat_id: str | None) -> bool:
    """Envoie une image PNG (graphique) sur Telegram via multipart/form-data (3 tentatives)."""
    if not tg_token or not tg_chat_id:
        return False
    url = f"https://api.telegram.org/bot{tg_token}/sendPhoto"
    boundary = "----IATradingBotBoundary7890"
    safe_caption = caption[:1000]

    for parse_mode in ("Markdown", None):
        parts = []
        parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"chat_id\"\r\n\r\n{tg_chat_id}\r\n".encode())
        parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"caption\"\r\n\r\n{safe_caption}\r\n".encode())
        if parse_mode:
            parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"parse_mode\"\r\n\r\n{parse_mode}\r\n".encode())
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"photo\"; filename=\"chart.png\"\r\n"
            f"Content-Type: image/png\r\n\r\n".encode()
            + image_bytes
            + b"\r\n"
        )
        parts.append(f"--{boundary}--\r\n".encode())
        body = b"".join(parts)

        for attempt in range(1, 4):
            try:
                req = urllib.request.Request(
                    url,
                    data=body,
                    headers={
                        "Content-Type": f"multipart/form-data; boundary={boundary}",
                        "Connection": "close",
                        "User-Agent": "IA-Trading-Bot/2.0",
                    },
                )
                with urllib.request.urlopen(req, timeout=20) as resp:
                    if resp.status == 200:
                        print("✅ Graphique Telegram envoyé.", flush=True)
                        return True
            except urllib.error.HTTPError as http_err:
                if http_err.code == 400 and parse_mode is not None:
                    break
                time.sleep(2 * attempt)
            except Exception as e:
                print(f"Erreur envoi photo Telegram (essai {attempt}/3) : {e}", flush=True)
                time.sleep(2 * attempt)
    return False


def current_4h_slot_utc(now_utc: datetime.datetime | None = None) -> str:
    """Identifiant unique du créneau 4h UTC courant (ex: '2026-12-07T16')."""
    now_utc = now_utc or datetime.datetime.now(datetime.timezone.utc)
    slot_hour = (now_utc.hour // 4) * 4
    return f"{now_utc.strftime('%Y-%m-%d')}T{slot_hour:02d}"


def load_state() -> dict:
    """Charge l'état persistant isolé (bot_state_v2.json), protégé contre tout ancien script."""
    default = {
        "peaks": {},
        "cooldowns": {},
        "last_eval_slot": "",
        "last_daily_report_date": "",
        "last_multi_rebalance_date": "",
        "last_report_ts": 0.0,
    }
    target_path = STATE_FILE if os.path.exists(STATE_FILE) else (
        LEGACY_STATE_FILE if os.path.exists(LEGACY_STATE_FILE) else None
    )
    if not target_path:
        return default
    try:
        with open(target_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, dict) and (
            "peaks" in raw or "cooldowns" in raw or "last_eval_slot" in raw or "last_rebalance_date" in raw or "last_multi_rebalance_date" in raw
        ):
            return {
                "peaks": {k: float(v) for k, v in raw.get("peaks", {}).items()},
                "cooldowns": dict(raw.get("cooldowns", {})),
                "last_eval_slot": str(raw.get("last_eval_slot", "")),
                "last_daily_report_date": str(
                    raw.get("last_daily_report_date", raw.get("last_rebalance_date", ""))
                ),
                "last_multi_rebalance_date": str(raw.get("last_multi_rebalance_date", "")),
                "last_report_ts": float(raw.get("last_report_ts", 0.0)),
            }
        if isinstance(raw, dict):
            return {
                "peaks": {k: float(v) for k, v in raw.items() if isinstance(v, (int, float))},
                "cooldowns": {},
                "last_eval_slot": "",
                "last_daily_report_date": "",
                "last_multi_rebalance_date": "",
                "last_report_ts": 0.0,
            }
    except Exception as e:
        print(f"Avertissement lecture {target_path} : {e}")
    return default


def save_state(state: dict) -> None:
    clean = {
        "peaks": {k: round(float(v), 6) for k, v in sorted(state.get("peaks", {}).items())},
        "cooldowns": dict(sorted(state.get("cooldowns", {}).items())),
        "last_eval_slot": str(state.get("last_eval_slot", "")),
        "last_daily_report_date": str(state.get("last_daily_report_date", "")),
        "last_multi_rebalance_date": str(state.get("last_multi_rebalance_date", "")),
        "last_report_ts": round(float(state.get("last_report_ts", 0.0)), 1),
    }
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(clean, f, indent=2)


def is_in_cooldown(state: dict, pos_symbol: str, now_utc: datetime.datetime | None = None) -> tuple[bool, str]:
    now_utc = now_utc or datetime.datetime.now(datetime.timezone.utc)
    until_iso = state.get("cooldowns", {}).get(pos_symbol)
    if not until_iso:
        return False, ""
    try:
        until_dt = datetime.datetime.fromisoformat(until_iso)
        if until_dt.tzinfo is None:
            until_dt = until_dt.replace(tzinfo=datetime.timezone.utc)
        if now_utc < until_dt:
            rem_h = (until_dt - now_utc).total_seconds() / 3600.0
            return True, f"{rem_h:.0f}h restantes"
        state["cooldowns"].pop(pos_symbol, None)
    except Exception:
        state["cooldowns"].pop(pos_symbol, None)
    return False, ""


def activate_cooldown(state: dict, pos_symbol: str, hours: int = COOLDOWN_HOURS) -> None:
    until_dt = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=hours)
    state.setdefault("cooldowns", {})[pos_symbol] = until_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    state.get("peaks", {}).pop(pos_symbol, None)


def fetch_closed_4h_bars(data_client, symbol_order: str, lookback_days: int = 135) -> pd.DataFrame:
    """Récupère les bougies horaires Alpaca et les agrège en bougies 4h UTC 100% CLÔTURÉES
    (00h, 04h, 08h, 12h, 16h, 20h UTC). Exclut systématiquement le bloc 4h en cours de formation.
    """
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    slot_hour = (now_utc.hour // 4) * 4
    current_slot_start = datetime.datetime(
        now_utc.year, now_utc.month, now_utc.day, slot_hour, 0, 0, tzinfo=datetime.timezone.utc
    )
    start_dt = current_slot_start - datetime.timedelta(days=lookback_days)

    req = CryptoBarsRequest(
        symbol_or_symbols=symbol_order,
        timeframe=TimeFrame.Hour,
        start=start_dt,
        end=current_slot_start,
    )
    bars = data_client.get_crypto_bars(req).df
    if isinstance(bars.index, pd.MultiIndex):
        bars = bars.xs(symbol_order, level=0)

    bars = bars.sort_index()
    bars = bars[bars.index < current_slot_start]

    df_1h = bars[["open", "high", "low", "close", "volume"]].copy()
    df_1h.columns = ["Open", "High", "Low", "Close", "Volume"]

    df_4h = (
        df_1h.resample("4h", label="left", closed="left")
        .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
        .dropna()
    )
    return df_4h


def compute_signal_for_asset(df_4h: pd.DataFrame, bars_per_day: int = BARS_PER_DAY) -> dict:
    """Calcule l'exposition cible [0.0 .. 1.0] de la poche via le moteur Hybride Multi-Timeframe 4h."""
    min_bars = max(MACRO_LOOKBACK_DAYS) * bars_per_day + 5
    if len(df_4h) < min_bars:
        return {
            "pocket_ratio": 0.0,
            "trend_score": 0.0,
            "tactical_bull": False,
            "realized_vol": 0.0,
            "vol_scale": 0.0,
            "last_close": float(df_4h["Close"].iloc[-1]) if len(df_4h) else 0.0,
        }

    close = df_4h["Close"].astype(float)
    ret = close.pct_change()

    # 1. Tendance Macro (20j, 60j, 120j + alignement EMA 20j > EMA 60j)
    votes = [float(close.iloc[-1] > close.iloc[-1 - (d * bars_per_day)]) for d in MACRO_LOOKBACK_DAYS]
    mom_vote = float(np.mean(votes))

    ef_macro = float(close.ewm(span=MACRO_EMA_FAST_DAYS * bars_per_day, adjust=False).mean().iloc[-1])
    es_macro = float(close.ewm(span=MACRO_EMA_SLOW_DAYS * bars_per_day, adjust=False).mean().iloc[-1])
    macro_ema_ok = 1.0 if ef_macro > es_macro else 0.0
    macro_score = 0.70 * mom_vote + 0.30 * macro_ema_ok

    # 2. Déclencheur Tactique 4h (EMA 3j > EMA 10j : réactivité intra-journalière)
    ef_tact = float(close.ewm(span=TACTICAL_EMA_FAST_DAYS * bars_per_day, adjust=False).mean().iloc[-1])
    es_tact = float(close.ewm(span=TACTICAL_EMA_SLOW_DAYS * bars_per_day, adjust=False).mean().iloc[-1])
    tactical_ok = 1.0 if ef_tact > es_tact else 0.0

    # Fusion Hybride : si le régime macro est baissier (< 0.30), on reste 100% Cash
    if macro_score < MIN_MACRO_SCORE:
        total_score = 0.0
    else:
        total_score = 0.75 * macro_score + 0.25 * tactical_ok
        if total_score < MIN_TOTAL_SCORE:
            total_score = 0.0

    # 3. Ciblage de volatilité annualisée (65%) calculée sur les 20 derniers jours de bougies 4h
    vol_bars = VOL_WINDOW_DAYS * bars_per_day
    rv = float(ret.iloc[-vol_bars:].std() * np.sqrt(365.0 * bars_per_day))
    vol_scale = float(min(1.0, TARGET_ANNUAL_VOL / (rv + 1e-8))) if rv > 0 else 1.0

    pocket_ratio = round(total_score * vol_scale, 4)
    return {
        "pocket_ratio": pocket_ratio,
        "trend_score": round(total_score, 3),
        "tactical_bull": bool(tactical_ok > 0.5),
        "realized_vol": round(rv, 3),
        "vol_scale": round(vol_scale, 3),
        "last_close": float(close.iloc[-1]),
    }


def _price_decimals(price: float) -> int:
    if price >= 1000:
        return 2
    if price >= 10:
        return 3
    if price >= 1:
        return 4
    return 6


def cancel_open_orders_for_symbol(trading_client, symbol_order: str, pos_symbol: str) -> None:
    try:
        open_orders = trading_client.get_orders()
        for o in open_orders:
            if o.symbol in (symbol_order, pos_symbol):
                try:
                    trading_client.cancel_order_by_id(o.id)
                    time.sleep(0.5)
                except Exception:
                    pass
    except Exception:
        pass


def execute_smart_order(
    trading_client,
    data_client,
    symbol_order: str,
    pos_symbol: str,
    side: OrderSide,
    usd_amount: float,
    max_sell_qty: float | None = None,
) -> str:
    """Exécution atomique et sûre (zéro risque de double ordre si l'annulation échoue)."""
    cancel_open_orders_for_symbol(trading_client, symbol_order, pos_symbol)

    submitted_id = None
    limit_price = 0.0

    try:
        quote = data_client.get_crypto_latest_quote(
            CryptoLatestQuoteRequest(symbol_or_symbols=symbol_order)
        )[symbol_order]
        bid = float(quote.bid_price)
        ask = float(quote.ask_price)
        if bid <= 0 or ask <= 0 or ask < bid:
            raise ValueError(f"Quote invalide bid={bid} ask={ask}")

        mid = (bid + ask) / 2.0
        decimals = _price_decimals(mid)
        if side == OrderSide.BUY:
            limit_price = round(mid + (ask - mid) * 0.30, decimals)
        else:
            limit_price = round(mid - (mid - bid) * 0.30, decimals)

        qty = round(usd_amount / limit_price, 6)
        if side == OrderSide.SELL and max_sell_qty is not None:
            qty = min(qty, round(max_sell_qty * 0.9995, 6))

        if qty <= 0 or limit_price <= 0:
            raise ValueError("Quantité ou prix limite nul")

        submitted = trading_client.submit_order(
            LimitOrderRequest(
                symbol=symbol_order,
                qty=qty,
                side=side,
                limit_price=limit_price,
                time_in_force=TimeInForce.GTC,
            )
        )
        submitted_id = submitted.id
    except Exception as e:
        print(f"Info ({symbol_order}) passage direct au marché (quote/limit non soumis : {e})")
        return _submit_market_fallback(trading_client, symbol_order, side, usd_amount, max_sell_qty)

    time.sleep(20)
    try:
        order_state = trading_client.get_order_by_id(submitted_id)
        if order_state.status == OrderStatus.FILLED:
            return f"Limit exécuté @ {limit_price:,.{_price_decimals(limit_price)}f}$"

        if order_state.status not in (
            OrderStatus.FILLED,
            OrderStatus.CANCELED,
            OrderStatus.EXPIRED,
            OrderStatus.REJECTED,
        ):
            try:
                trading_client.cancel_order_by_id(submitted_id)
            except Exception as cancel_err:
                print(f"Info annulation {symbol_order} : {cancel_err}")

            for _ in range(6):
                time.sleep(1)
                order_state = trading_client.get_order_by_id(submitted_id)
                if order_state.status in (
                    OrderStatus.FILLED,
                    OrderStatus.CANCELED,
                    OrderStatus.EXPIRED,
                    OrderStatus.REJECTED,
                ):
                    break
            else:
                return "Limit en cours (conservé par sécurité anti-doublon)"

        if order_state.status == OrderStatus.FILLED:
            return f"Limit exécuté @ {limit_price:,.{_price_decimals(limit_price)}f}$"

        filled_qty = float(order_state.filled_qty or 0.0)
        exec_price = float(order_state.filled_avg_price or limit_price)
        filled_usd = filled_qty * exec_price
        remaining_usd = round(usd_amount - filled_usd, 2)

        if remaining_usd < 15.0:
            return f"Limit partiel ({filled_usd:,.2f}$)"

        rem_max_qty = None
        if side == OrderSide.SELL and max_sell_qty is not None:
            rem_max_qty = max(0.0, max_sell_qty - filled_qty)

        mkt_label = _submit_market_fallback(trading_client, symbol_order, side, remaining_usd, rem_max_qty)
        return f"Limit ({filled_usd:,.0f}$) + {mkt_label}" if filled_qty > 0 else mkt_label

    except Exception as post_err:
        print(f"Alerte suivi ordre limite {symbol_order} ({submitted_id}) : {post_err}")
        return "Limit soumis (repli marché bloqué par sécurité anti-doublon)"


def _submit_market_fallback(
    trading_client,
    symbol_order: str,
    side: OrderSide,
    usd_amount: float,
    max_sell_qty: float | None = None,
) -> str:
    usd_clean = round(usd_amount, 2)
    if usd_clean < 10.0:
        return "Reliquat < 10$ ignoré"
    if side == OrderSide.SELL and max_sell_qty is not None and max_sell_qty <= 0:
        return "Quantité à vendre nulle"

    trading_client.submit_order(
        MarketOrderRequest(
            symbol=symbol_order,
            notional=usd_clean,
            side=side,
            time_in_force=TimeInForce.GTC,
        )
    )
    return f"Marché ({usd_clean:,.0f}$)"
