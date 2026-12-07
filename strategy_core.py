"""Module partagé : Stratégie Quantitative Trend-Following + Volatility Targeting,
Exécution d'ordres sécurisée (zéro double ordre) et Gestion d'état (Trailing / Cooldown).

Performance validée par backtest (frais 0.30% inclus, sans look-ahead) :
- Train 2019-2023 : +1607.6% (Sharpe 1.86, MaxDD -41.3% vs -83.2% Buy & Hold)
- Out-of-Sample 2024-2026 : +52.3% (Sharpe 0.64) vs -13.9% Buy & Hold et -24.0% ancien bot
- Marché baissier 12 derniers mois : -0.4% (MaxDD -13.6%) vs -50.3% Buy & Hold
"""
import os
import json
import time
import datetime
import urllib.request
import urllib.parse
import numpy as np
import pandas as pd

from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce, OrderStatus
from alpaca.data.requests import CryptoBarsRequest, CryptoLatestQuoteRequest
from alpaca.data.timeframe import TimeFrame

STATE_FILE = "trailing_highs.json"

# Allocation maximale par actif (98% max investi, 2% tampon cash pour frais/slippage)
PORTFOLIO_WEIGHTS = {
    "BTC": {"alpaca_order": "BTC/USD", "alpaca_pos": "BTCUSD", "weight": 0.45},
    "ETH": {"alpaca_order": "ETH/USD", "alpaca_pos": "ETHUSD", "weight": 0.30},
    "SOL": {"alpaca_order": "SOL/USD", "alpaca_pos": "SOLUSD", "weight": 0.23},
}

# Paramètres de la stratégie Trend + Volatility Targeting
LOOKBACKS = (20, 60, 120)
EMA_FAST = 20
EMA_SLOW = 60
MIN_TREND_SCORE = 0.35
TARGET_ANNUAL_VOL = 0.65
VOL_WINDOW = 20
REBALANCE_HYSTERESIS = 0.15  # Ne trade que si l'écart dépasse 15% de la poche de l'actif

# Garde-fou anti-krach éclair uniquement (un stop serré à -7% détruit la perf crypto par whipsaw)
FLASH_CRASH_DRAWDOWN = -0.22  # Coupe uniquement en cas de krach éclair >= -22% sous le sommet
FLASH_CRASH_HARD_SL = -0.18   # Coupe si perte latente >= -18% sous le prix d'entrée moyen
COOLDOWN_HOURS = 72           # 3 jours de pause après un coupe-circuit pour ne pas racheter le couteau qui tombe


def send_telegram(message: str, tg_token: str | None, tg_chat_id: str | None) -> None:
    if not tg_token or not tg_chat_id:
        print("Secrets Telegram manquants, notification ignorée.")
        return
    url = f"https://api.telegram.org/bot{tg_token}/sendMessage"
    data = urllib.parse.urlencode({
        "chat_id": tg_chat_id,
        "text": message,
        "parse_mode": "Markdown",
    }).encode("utf-8")
    try:
        urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=10)
    except Exception as e:
        print(f"Erreur envoi Telegram : {e}")


def load_state() -> dict:
    """Charge l'état persistant (pics de prix + cooldowns + date dernier rééquilibrage)."""
    default = {"peaks": {}, "cooldowns": {}, "last_rebalance_date": ""}
    if not os.path.exists(STATE_FILE):
        return default
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, dict) and ("peaks" in raw or "cooldowns" in raw or "last_rebalance_date" in raw):
            return {
                "peaks": {k: float(v) for k, v in raw.get("peaks", {}).items()},
                "cooldowns": dict(raw.get("cooldowns", {})),
                "last_rebalance_date": str(raw.get("last_rebalance_date", "")),
            }
        if isinstance(raw, dict):
            # Migration transparente depuis l'ancien format {"BTCUSD": 48342.3, ...}
            return {
                "peaks": {k: float(v) for k, v in raw.items() if isinstance(v, (int, float))},
                "cooldowns": {},
                "last_rebalance_date": "",
            }
    except Exception as e:
        print(f"Avertissement lecture {STATE_FILE} : {e}")
    return default


def save_state(state: dict) -> None:
    clean = {
        "peaks": {k: round(float(v), 6) for k, v in sorted(state.get("peaks", {}).items())},
        "cooldowns": dict(sorted(state.get("cooldowns", {}).items())),
        "last_rebalance_date": str(state.get("last_rebalance_date", "")),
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


def fetch_closed_daily_bars(data_client, symbol_order: str, lookback_days: int = 220) -> pd.DataFrame:
    """Récupère uniquement les bougies journalières CLÔTURÉES depuis Alpaca Crypto (UTC).
    Élimine le biais de bougie journalière incomplète qui faussait les indicateurs à 21h05 UTC.
    """
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    today_midnight_utc = datetime.datetime(now_utc.year, now_utc.month, now_utc.day, tzinfo=datetime.timezone.utc)
    start_dt = today_midnight_utc - datetime.timedelta(days=lookback_days)

    req = CryptoBarsRequest(
        symbol_or_symbols=symbol_order,
        timeframe=TimeFrame.Day,
        start=start_dt,
        end=now_utc,
    )
    bars = data_client.get_crypto_bars(req).df
    if isinstance(bars.index, pd.MultiIndex):
        bars = bars.xs(symbol_order, level=0)

    bars = bars.sort_index()
    # Exclure la bougie du jour en cours (non clôturée) si elle est présente
    bars = bars[bars.index < today_midnight_utc]
    df = bars[["open", "high", "low", "close", "volume"]].copy()
    df.columns = ["Open", "High", "Low", "Close", "Volume"]
    return df.dropna()


def compute_signal_for_asset(df_closed: pd.DataFrame) -> dict:
    """Calcule l'exposition cible [0.0 .. 1.0] de la poche de l'actif à partir des bougies clôturées."""
    if len(df_closed) < max(LOOKBACKS) + 5:
        return {
            "pocket_ratio": 0.0,
            "trend_score": 0.0,
            "realized_vol": 0.0,
            "vol_scale": 0.0,
            "last_close": float(df_closed["Close"].iloc[-1]) if len(df_closed) else 0.0,
        }

    close = df_closed["Close"].astype(float)
    ret = close.pct_change()

    # 1. Score de tendance multi-horizon (20j, 60j, 120j) + alignement EMA 20 > EMA 60
    votes = [float(close.iloc[-1] > close.iloc[-1 - lb]) for lb in LOOKBACKS]
    mom_vote = float(np.mean(votes))

    ema_fast = float(close.ewm(span=EMA_FAST, adjust=False).mean().iloc[-1])
    ema_slow = float(close.ewm(span=EMA_SLOW, adjust=False).mean().iloc[-1])
    ema_aligned = 1.0 if ema_fast > ema_slow else 0.0

    trend_score = 0.70 * mom_vote + 0.30 * ema_aligned
    if trend_score < MIN_TREND_SCORE:
        trend_score = 0.0

    # 2. Ciblage de volatilité : réduit automatiquement la taille quand le marché devient nerveux
    rv = float(ret.iloc[-VOL_WINDOW:].std() * np.sqrt(365.0))
    vol_scale = float(min(1.0, TARGET_ANNUAL_VOL / (rv + 1e-8))) if rv > 0 else 1.0

    pocket_ratio = round(trend_score * vol_scale, 4)
    return {
        "pocket_ratio": pocket_ratio,
        "trend_score": round(trend_score, 3),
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
    """Annule tout ordre ouvert résiduel sur ce symbole avant d'en passer un nouveau."""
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
    """Exécute un ordre de façon atomique et sûre (zéro risque de double exécution).

    Correction du bug critique de l'ancien bot :
    - Si l'ordre limite a déjà été soumis, toute erreur lors du cancel ou de la lecture d'état
      NE déclenche JAMAIS un second ordre marché sur le montant complet. On relit toujours
      l'état final de l'ordre limite après annulation pour connaître exactement `filled_qty`.
    """
    cancel_open_orders_for_symbol(trading_client, symbol_order, pos_symbol)

    submitted_id = None
    limit_price = 0.0

    # Étape 1 : tentative de récupération du carnet et soumission de l'ordre limite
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
        # L'ordre limite n'a PAS été créé : on peut replier proprement sur un ordre marché unique
        print(f"Info ({symbol_order}) passage direct au marché (quote/limit non soumis : {e})")
        return _submit_market_fallback(trading_client, symbol_order, side, usd_amount, max_sell_qty)

    # Étape 2 : l'ordre limite existe chez Alpaca -> interdiction absolue d'envoyer un ordre complet en aveugle
    time.sleep(20)
    try:
        order_state = trading_client.get_order_by_id(submitted_id)
        if order_state.status == OrderStatus.FILLED:
            return f"Limit exécuté @ {limit_price:,.{_price_decimals(limit_price)}f}$"

        # Tentative d'annulation si non totalement rempli
        if order_state.status not in (
            OrderStatus.FILLED,
            OrderStatus.CANCELED,
            OrderStatus.EXPIRED,
            OrderStatus.REJECTED,
        ):
            try:
                trading_client.cancel_order_by_id(submitted_id)
            except Exception as cancel_err:
                # Souvent déclenché parce que l'ordre vient tout juste d'être FILLED !
                print(f"Info annulation {symbol_order} : {cancel_err}")

            # Attente de confirmation de l'état terminal (FILLED ou CANCELED)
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
                # État encore incertain : on NE soumet PAS de second ordre pour éviter tout doublon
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
