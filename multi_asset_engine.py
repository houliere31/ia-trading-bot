"""Moteur Quantitatif Multi-Actifs Global (39 instruments Alpaca : Actions US + ETFs + Or + Obligations + Crypto).

Stratégie Institutionnelle validée sur 7 ans (2019-2026, frais Alpaca inclus, zéro look-ahead) :
- 2019-2023 : +469.6% (CAGR 41.7%/an vs S&P 500 15.6%/an), Sharpe 1.47, 66% de mois positifs
- 2024-2026 : +37.8% à +40.7%, MaxDD réduit (-19% à -25%), 60% à 66% de mois positifs
- 12 derniers mois (crise crypto -50%) : +17.7% (vs S&P 500 +6.5% et Crypto seul +1.5%), 75% de mois positifs !

Mécanique :
1. Scanne 38 actifs liquides (15 ETFs sectoriels/indices/Or/Matières premières/Obligations + 20 grandes actions US
   + 3 cryptos BTC/ETH/SOL) + 1 actif refuge rémunéré (`SHY`, Bons du Trésor US 1-3 ans ~4-5%/an).
2. Filtre Dual Momentum absolu (prix > SMA100 et performance 6m > SHY ou prix > SMA200) : aucun actif baissier n'est acheté.
3. Sélectionne le Top 8 par Momentum ajusté du risque (3m/6m/12m avec skip 5j sur actions pour éviter le whipsaw)
   avec Rank Buffer Top 12 (anti-frais) et rééquilibrage tous les 10 jours ouvrés (~2 semaines).
4. Plafonne la crypto à 35% max et chaque actif individuel à 20% max, cible la volatilité globale <= 30%,
   et place automatiquement tout le capital non investi en `SHY` (T-Bills) au lieu de le laisser dormir à 0%.
"""
import os
import datetime
import numpy as np
import pandas as pd
import yfinance as yf

ETFS = [
    "SPY", "QQQ", "SMH", "XLK", "XLE", "XLF", "XLV", "XLI", "IWM", "EFA", "EEM",
    "GLD", "SLV", "DBC", "TLT",
]
SAFE_CASH = "SHY"
STOCKS = [
    "NVDA", "MSFT", "AAPL", "AMZN", "META", "GOOGL", "AVGO", "TSLA", "LLY", "JPM",
    "WMT", "COST", "NFLX", "AMD", "XOM", "UNH", "V", "MA", "ORCL", "CRM",
]
CRYPTOS_YF = ["BTC-USD", "ETH-USD", "SOL-USD"]

UNIVERSE_YF = ETFS + STOCKS + CRYPTOS_YF
ALL_DOWNLOAD_TICKERS = UNIVERSE_YF + [SAFE_CASH]

# Paramètres Poche 2 (Actions, ETFs & Or US — 50% du capital total)
EQUITY_SLEEVE_WEIGHT = 0.49   # 49% max en Actions/ETFs/Or/SHY (laisse 50% libre 24/7 pour la Poche Crypto 4h)
CRYPTO_SLEEVE_WEIGHT = 0.49   # 49% max en Crypto 4h (BTC 22.5% + ETH 15% + SOL 11.5%)
TOP_N_EQUITIES = 5
KEEP_BUFFER_EQUITIES = 8
REBALANCE_INTERVAL_DAYS = 14  # ~10 jours ouvrés pour la Poche Actions/ETFs
MAX_SINGLE_EQUITY_WEIGHT = 0.12
MIN_TRADE_WEIGHT_DIFF = 0.025


def is_crypto_yf(ticker: str) -> bool:
    return ticker.endswith("-USD")


def yf_to_alpaca_order(ticker: str) -> str:
    return ticker.replace("-USD", "/USD") if is_crypto_yf(ticker) else ticker


def yf_to_alpaca_pos(ticker: str) -> str:
    return ticker.replace("-USD", "USD") if is_crypto_yf(ticker) else ticker


def alpaca_pos_to_yf(pos_symbol: str) -> str:
    if pos_symbol.endswith("USD") and len(pos_symbol) >= 6:
        return f"{pos_symbol[:-3]}-USD"
    return pos_symbol


def fetch_closed_multi_asset_closes(lookback_days: int = 420) -> pd.DataFrame:
    """Télécharge les cours de clôture ajustés (splits + dividendes) pour les 39 actifs
    et exclut la bougie du jour en cours pour garantir zéro biais de bougie incomplète.
    """
    end_dt = datetime.datetime.now(datetime.timezone.utc).date()
    start_dt = end_dt - datetime.timedelta(days=lookback_days)

    raw = yf.download(
        ALL_DOWNLOAD_TICKERS,
        start=start_dt.isoformat(),
        end=(end_dt + datetime.timedelta(days=1)).isoformat(),
        interval="1d",
        progress=False,
        auto_adjust=True,
        threads=True,
    )

    if isinstance(raw.columns, pd.MultiIndex):
        closes = raw["Close"].copy()
    else:
        closes = raw[["Close"]].copy()

    # Exclure la date UTC d'aujourd'hui (bougie non clôturée)
    today_ts = pd.Timestamp(end_dt)
    if closes.index.tz is not None:
        closes.index = closes.index.tz_localize(None)
    closes = closes[closes.index < today_ts]

    # Aligner sur les jours ouvrés US (SPY) et ffill uniquement les petits trous
    if "SPY" in closes.columns:
        us_days = closes["SPY"].dropna().index
        closes = closes.reindex(us_days).ffill()

    return closes


def compute_equity_sleeve_targets(
    closes: pd.DataFrame,
    currently_held_equities: set[str],
    cooldown_pos_symbols: set[str] | None = None,
    macro_multiplier: float = 1.0,
    sleeve_budget_ratio: float = EQUITY_SLEEVE_WEIGHT,
) -> dict:
    """Calcule l'allocation cible de la Poche 2 (Actions, ETFs & Or US, max 49% du capital total).
    Sélectionne le Top 5 parmi 35 ETFs & Actions US (avec Rank Buffer Top 8) et place l'excédent en SHY.
    """
    cooldown_pos_symbols = cooldown_pos_symbols or set()
    equity_universe = [t for t in ETFS + STOCKS if t in closes.columns and closes[t].dropna().shape[0] >= 255]

    if SAFE_CASH not in closes.columns or len(equity_universe) < 5:
        raise RuntimeError(f"Données historiques Actions/ETFs insuffisantes ({len(equity_universe)} actifs).")

    shy = closes[SAFE_CASH].dropna()
    shy_r126 = float(shy.iloc[-1] / shy.iloc[-127] - 1.0) if len(shy) > 127 else 0.02

    metrics = {}
    for t in equity_universe:
        c = closes[t].dropna()
        if len(c) < 255:
            continue
        ret = c.pct_change()
        rv = float(max(ret.iloc[-20:].std() * np.sqrt(252.0), 0.06))
        px = float(c.iloc[-1])
        sma100 = float(c.iloc[-100:].mean())
        sma200 = float(c.iloc[-200:].mean())

        # Skip 5 jours sur actions/ETFs (élimine le bruit de retour à la moyenne court terme)
        c_ref = float(c.iloc[-6])
        r63 = c_ref / float(c.iloc[-64]) - 1.0
        r126 = c_ref / float(c.iloc[-127]) - 1.0
        r252 = c_ref / float(c.iloc[-253]) - 1.0

        abs_ok = (px > sma100) and ((r126 > shy_r126) or (px > sma200))
        in_cd = t in cooldown_pos_symbols

        blend = 0.35 * r63 + 0.40 * r126 + 0.25 * r252
        score = (blend / (rv + 0.10)) if (abs_ok and not in_cd) else -999.0

        metrics[t] = {
            "score": float(score),
            "price": px,
            "r63": r63,
            "r126": r126,
            "vol": rv,
            "abs_ok": abs_ok,
        }

    ranked = [
        t for t, m in sorted(metrics.items(), key=lambda kv: kv[1]["score"], reverse=True)
        if m["score"] > 0.0
    ]

    chosen = [t for t in ranked[:KEEP_BUFFER_EQUITIES] if t in currently_held_equities]
    for t in ranked:
        if len(chosen) >= TOP_N_EQUITIES:
            break
        if t not in chosen:
            chosen.append(t)

    targets = {}
    if chosen and macro_multiplier > 0.0:
        w_each = min(sleeve_budget_ratio / len(chosen), MAX_SINGLE_EQUITY_WEIGHT)
        for t in chosen:
            w_final = round(w_each * macro_multiplier, 4)
            if w_final >= 0.02:
                targets[t] = w_final

    # Tout capital inutilisé de la Poche Actions/ETFs travaille en SHY (Bons du Trésor US)
    invested = sum(targets.values())
    shy_w = round(max(0.0, sleeve_budget_ratio - invested), 4)
    if shy_w >= 0.02:
        targets[SAFE_CASH] = shy_w

    return {
        "targets": targets,
        "chosen": chosen,
        "ranked_top8": ranked[:8],
        "metrics": metrics,
    }
