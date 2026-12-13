"""Centre de Commandes Interactif Telegram (13 commandes + graphiques PNG mode sombre).

Commandes disponibles (sécurisées uniquement sur TELEGRAM_CHAT_ID) :
- /bilan    : Bilan complet du portefeuille en direct (Capital, Cash, Crypto 4h, Actions US)
- /graph    : Graphique PNG (courbe d'évolution du capital + répartition des positions)
- /crypto   : Radar Crypto 4h (BTC/ETH/SOL) + graphique PNG 30 jours
- /top      : Top 10 en direct parmi les 35 ETFs & Actions US
- /analyse  : Fiche technique + graphique PNG 6 mois sur n'importe quel actif (ex: /analyse NVDA ou /analyse BTC)
- /secteurs : Graphique PNG comparatif des grands secteurs mondiaux (Tech, Santé, Énergie, Or, Crypto...)
- /risque   : Tableau de risque en direct (distance aux stops anti-krach par position + drawdown)
- /perf     : Statistiques avancées (meilleur/pire actif, PnL latent, comparatif SPY & BTC)
- /macro    : Météo Macro gratuite (VIX Wall Street + Crypto Fear & Greed + Horloge US)
- /ordres   : 10 derniers ordres exécutés sur Alpaca
- /statut   : État du robot 24/7, créneaux, cooldowns et filtre macro
- /logs     : 15 dernières lignes de bot.log en direct depuis Google Cloud
- /aide     : Liste de toutes les commandes
"""
import os
import io
import json
import time
import threading
import datetime
import urllib.request
import urllib.parse
import numpy as np
import pandas as pd
import yfinance as yf

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import GetOrdersRequest
from alpaca.trading.enums import QueryOrderStatus
from alpaca.data.historical import CryptoHistoricalDataClient

from strategy_core import (
    BASE_DIR,
    FLASH_CRASH_DRAWDOWN,
    FLASH_CRASH_HARD_SL,
    load_state,
    fetch_closed_4h_bars,
    compute_signal_for_asset,
    send_telegram,
    send_telegram_photo,
)
from bot_live_multi import CRYPTO_SLEEVE, INITIAL_CAPITAL, LOG_FILE, send_daily_portfolio_summary
from stop_loss_guard import EQUITY_HARD_SL, EQUITY_TRAILING_DD
from multi_asset_engine import (
    SAFE_CASH,
    is_crypto_yf,
    alpaca_pos_to_yf,
    fetch_closed_multi_asset_closes,
    compute_equity_sleeve_targets,
)
from gemini_news_guard import evaluate_macro_risk


def _tg_api(tg_token: str, method: str, params: dict | None = None, timeout: int = 30) -> dict:
    url = f"https://api.telegram.org/bot{tg_token}/{method}"
    data = urllib.parse.urlencode(params or {}).encode("utf-8") if params else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Connection": "close", "User-Agent": "IA-Trading-Bot/2.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _register_bot_commands(tg_token: str) -> None:
    try:
        commands = [
            {"command": "bilan", "description": "Bilan complet du portefeuille en direct"},
            {"command": "graph", "description": "Graphique PNG capital & repartition"},
            {"command": "crypto", "description": "Radar Crypto 4h (BTC/ETH/SOL) + graphique"},
            {"command": "top", "description": "Top 10 des meilleurs ETFs & Actions US"},
            {"command": "analyse", "description": "Analyse + graphique 6m (ex: /analyse NVDA)"},
            {"command": "secteurs", "description": "Graphique PNG des secteurs mondiaux (1m/3m)"},
            {"command": "risque", "description": "Distance aux stops anti-krach & drawdown"},
            {"command": "perf", "description": "Stats avancees & meilleur/pire actif"},
            {"command": "macro", "description": "Meteo Macro (VIX + Fear & Greed + Bourse US)"},
            {"command": "ordres", "description": "10 derniers ordres executes sur Alpaca"},
            {"command": "statut", "description": "Etat du robot 24/7 et cooldowns"},
            {"command": "logs", "description": "15 dernieres lignes de bot.log (Google Cloud)"},
            {"command": "aide", "description": "Afficher la liste des commandes"},
        ]
        _tg_api(tg_token, "setMyCommands", {"commands": json.dumps(commands)}, timeout=10)
    except Exception as e:
        print(f"Info setMyCommands Telegram : {e}", flush=True)


def _get_trading_client() -> TradingClient:
    return TradingClient(os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY"), paper=True)


def _send_help(tg_token: str, tg_chat_id: str) -> None:
    msg = (
        "🧭 *Centre de Commandes Telegram (13 commandes)*\n\n"
        "*Portefeuille & Suivi :*\n"
        "• `/bilan` — Positions détaillées, capital & PnL en direct\n"
        "• `/graph` — Graphique PNG (courbe du capital + répartition)\n"
        "• `/perf` — Stats avancées, meilleur/pire actif & PnL latent\n"
        "• `/risque` — Distance exacte aux stops anti-krach par position\n"
        "• `/ordres` — 10 derniers ordres exécutés sur Alpaca\n\n"
        "*Analyse & Marchés :*\n"
        "• `/crypto` — Radar Crypto 4h (BTC, ETH, SOL) + graphique 30j\n"
        "• `/top` — Top 10 des meilleurs ETFs & Actions US du moment\n"
        "• `/secteurs` — Graphique PNG des grands secteurs (Tech, Or, Santé, Crypto…)\n"
        "• `/analyse NVDA` — Analyse complète + graphique 6m (marche sur toute action/crypto : `BTC`, `AAPL`, `GLD`…)\n"
        "• `/macro` — Indice VIX, Crypto Fear & Greed et ouverture Wall Street\n\n"
        "*Système Google Cloud :*\n"
        "• `/statut` — Santé du bot 24/7, créneaux & cooldowns\n"
        "• `/logs` — 15 dernières lignes de `bot.log` en direct"
    )
    send_telegram(msg, tg_token, tg_chat_id)


def _send_status(tg_token: str, tg_chat_id: str) -> None:
    state = load_state()
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    cds = state.get("cooldowns", {})
    cd_str = ", ".join(cds.keys()) if cds else "Aucun"
    macro = evaluate_macro_risk(["BTC", "SPY"])
    msg = (
        "🤖 *Statut du Robot 24/7 (Google Cloud)*\n"
        f"🕒 Heure UTC : `{now_utc.strftime('%d/%m/%Y %H:%M UTC')}`\n"
        f"⚡ Dernier créneau Crypto 4h : `{state.get('last_eval_slot') or 'En attente'}`\n"
        f"🏛️ Dernier rééquilibrage Actions US : `{state.get('last_multi_rebalance_date') or 'Aucun'}`\n"
        f"⏸️ Cooldowns actifs : `{cd_str}`\n"
        f"🛡️ Filtre Macro (Gratuit) : `{macro['risk_level']}` (×{macro['exposure_multiplier']:.1f}) — _{macro['summary']}_\n"
        "💡 Tape `/aide` pour voir les 13 commandes."
    )
    send_telegram(msg, tg_token, tg_chat_id)


def _send_logs(tg_token: str, tg_chat_id: str) -> None:
    log_path = os.path.join(BASE_DIR, "bot.log")
    if not os.path.exists(log_path):
        send_telegram("📄 Fichier `bot.log` introuvable.", tg_token, tg_chat_id)
        return
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        tail = f.readlines()[-15:]
    content = "".join(tail).strip()[-3500:]
    send_telegram(f"🖥️ *Dernières lignes de bot.log (Google Cloud)*\n```\n{content}\n```", tg_token, tg_chat_id)


def _send_macro(tg_token: str, tg_chat_id: str) -> None:
    tc = _get_trading_client()
    clock = tc.get_clock()
    macro = evaluate_macro_risk(["BTC", "ETH", "SOL", "SPY"])
    ws_status = "🟢 OUVERT" if clock.is_open else "🔴 FERMÉ"
    msg = (
        "🌡️ *Météo Macro & Marchés (100% Gratuit)*\n\n"
        f"• *Wall Street (NYSE/NASDAQ)* : {ws_status}\n"
        f"• *Indice VIX (Peur Actions)* : `{macro.get('vix', 'N/A')}` (seuil alerte 28 / krach 35)\n"
        f"• *Crypto Fear & Greed* : `{macro.get('fng', 'N/A')}/100`\n"
        f"• *Régime de risque* : *{macro['risk_level']}* (multiplicateur `×{macro['exposure_multiplier']:.1f}`)\n"
        f"• *Résumé* : _{macro['summary']}_"
    )
    send_telegram(msg, tg_token, tg_chat_id)


def _send_orders(tg_token: str, tg_chat_id: str) -> None:
    tc = _get_trading_client()
    req = GetOrdersRequest(status=QueryOrderStatus.CLOSED, limit=10)
    orders = tc.get_orders(filter=req)
    if not orders:
        send_telegram("📜 Aucun ordre récent trouvé sur Alpaca.", tg_token, tg_chat_id)
        return

    lines = ["📜 *10 Derniers Ordres Exécutés (Alpaca)*\n"]
    for o in orders:
        side_icon = "🟢" if str(o.side).lower().endswith("buy") else "🔴"
        dt = o.filled_at or o.submitted_at
        dt_str = dt.strftime("%d/%m %H:%M") if dt else "?"
        notional = float(o.notional) if o.notional else (float(o.filled_qty or 0) * float(o.filled_avg_price or 0))
        px = float(o.filled_avg_price or 0)
        lines.append(f"{side_icon} `{dt_str}` *{o.symbol}* | `{notional:,.0f} $` @ `{px:,.2f}$` ({o.status.value})")
    send_telegram("\n".join(lines), tg_token, tg_chat_id)


def _send_risk(tg_token: str, tg_chat_id: str) -> None:
    tc = _get_trading_client()
    acct = tc.get_account()
    equity = float(acct.equity)
    positions = tc.get_all_positions()
    state = load_state()
    peaks = state.get("peaks", {})

    peak_eq = INITIAL_CAPITAL
    if os.path.exists(LOG_FILE):
        try:
            df = pd.read_csv(LOG_FILE)
            if "equity" in df.columns and len(df):
                peak_eq = max(peak_eq, float(df["equity"].max()), equity)
        except Exception:
            pass
    dd_eq = (equity / peak_eq - 1.0) * 100.0

    lines = [
        "🛡️ *Tableau de Risque en Direct*",
        f"• Drawdown portefeuille vs pic : `{dd_eq:+.2f}%` (pic `{peak_eq:,.0f} $`)",
        f"• Exposition investie : `{(equity - float(acct.cash))/equity*100:.1f}%` | Cash : `{float(acct.cash)/equity*100:.1f}%`",
        "",
    ]
    if not positions:
        lines.append("• Aucune position à risque ouverte (100% Cash).")
    else:
        lines.append("*Marge avant déclenchement Anti-Krach :*")
        for p in sorted(positions, key=lambda x: float(x.unrealized_plpc)):
            sym = p.symbol
            if sym == SAFE_CASH:
                lines.append(f"• *{sym}* (Refuge T-Bills) : exempté de stop")
                continue
            is_c = is_crypto_yf(alpaca_pos_to_yf(sym))
            hard_sl = FLASH_CRASH_HARD_SL if is_c else EQUITY_HARD_SL
            trail_dd = FLASH_CRASH_DRAWDOWN if is_c else EQUITY_TRAILING_DD
            curr = float(p.current_price)
            entry = float(p.avg_entry_price)
            plpc = float(p.unrealized_plpc)
            peak = max(peaks.get(sym, entry), curr, entry)
            dd_pk = (curr - peak) / peak
            marge_sl = (plpc - hard_sl) * 100.0
            marge_tr = (dd_pk - trail_dd) * 100.0
            lines.append(
                f"• *{sym}* (`{plpc*100:+.2f}%`) | Marge SL : `{marge_sl:+.1f}%` | Marge Trailing : `{marge_tr:+.1f}%`"
            )
    send_telegram("\n".join(lines), tg_token, tg_chat_id)


def _send_perf(tg_token: str, tg_chat_id: str) -> None:
    tc = _get_trading_client()
    acct = tc.get_account()
    equity = float(acct.equity)
    positions = tc.get_all_positions()
    tot_pnl = equity - INITIAL_CAPITAL
    tot_pct = (tot_pnl / INITIAL_CAPITAL) * 100.0

    latent_usd = sum(float(p.unrealized_pl) for p in positions)
    lines = [
        "🏆 *Statistiques de Performance Avancées*",
        f"• Capital actuel : `{equity:,.2f} $` (`{tot_pnl:+,.2f} $` | `{tot_pct:+.2f}%`)",
        f"• PnL latent positions ouvertes : `{latent_usd:+,.2f} $`",
    ]
    if positions:
        best = max(positions, key=lambda p: float(p.unrealized_plpc))
        worst = min(positions, key=lambda p: float(p.unrealized_plpc))
        winners = sum(1 for p in positions if float(p.unrealized_pl) > 0)
        lines.append(f"• Positions en gain : `{winners}/{len(positions)}`")
        lines.append(f"• 🥇 Meilleure : *{best.symbol}* (`{float(best.unrealized_plpc)*100:+.2f}%` | `{float(best.unrealized_pl):+,.1f}$`)")
        lines.append(f"• 🥉 Moins bonne : *{worst.symbol}* (`{float(worst.unrealized_plpc)*100:+.2f}%` | `{float(worst.unrealized_pl):+,.1f}$`)")

    # Comparatif rapide 7 jours vs SPY et BTC
    try:
        bench = yf.download(["SPY", "BTC-USD"], period="10d", interval="1d", progress=False, auto_adjust=True)["Close"]
        if len(bench) >= 6:
            spy_5d = (float(bench["SPY"].dropna().iloc[-1]) / float(bench["SPY"].dropna().iloc[-6]) - 1.0) * 100.0
            btc_5d = (float(bench["BTC-USD"].dropna().iloc[-1]) / float(bench["BTC-USD"].dropna().iloc[-6]) - 1.0) * 100.0
            lines.append(f"\n*Contexte marché (5 séances) :* S&P 500 `{spy_5d:+.2f}%` | BTC `{btc_5d:+.2f}%`")
    except Exception:
        pass
    send_telegram("\n".join(lines), tg_token, tg_chat_id)


def _send_top_equities(tg_token: str, tg_chat_id: str) -> None:
    send_telegram("⏳ Scan des 35 ETFs & Actions US en cours...", tg_token, tg_chat_id)
    closes = fetch_closed_multi_asset_closes(lookback_days=420)
    res = compute_equity_sleeve_targets(closes, currently_held_equities=set(), macro_multiplier=1.0)
    metrics = res["metrics"]
    ranked = sorted(
        [(t, m) for t, m in metrics.items() if m["score"] > 0],
        key=lambda kv: kv[1]["score"],
        reverse=True,
    )[:10]

    if not ranked:
        send_telegram("🏛️ *Top Actions/ETFs US* : Aucun actif en tendance haussière actuellement (mode refuge `SHY`).", tg_token, tg_chat_id)
        return

    lines = ["🏆 *Top 10 Leaders Momentum (35 ETFs & Actions US)*\n"]
    for i, (t, m) in enumerate(ranked, 1):
        lines.append(
            f"`{i:2d}.` *{t}* — Score `{m['score']:.2f}` | 3m `{m['r63']*100:+.1f}%` | 6m `{m['r126']*100:+.1f}%` | Vol `{m['vol']*100:.0f}%`"
        )
    send_telegram("\n".join(lines), tg_token, tg_chat_id)


def _send_sectors_chart(tg_token: str, tg_chat_id: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sectors = {
        "SPY": "S&P 500",
        "QQQ": "Nasdaq 100",
        "SMH": "Semi-cond.",
        "XLK": "Tech",
        "XLV": "Santé",
        "XLF": "Finance",
        "XLE": "Énergie",
        "XLI": "Industrie",
        "GLD": "Or",
        "SLV": "Argent",
        "TLT": "Oblig. 20a",
        "BTC-USD": "Bitcoin",
    }
    raw = yf.download(list(sectors.keys()), period="110d", interval="1d", progress=False, auto_adjust=True)["Close"]
    rows = []
    for t, name in sectors.items():
        if t not in raw.columns:
            continue
        s = raw[t].dropna()
        if len(s) < 64:
            continue
        r1m = (float(s.iloc[-1]) / float(s.iloc[-22]) - 1.0) * 100.0
        r3m = (float(s.iloc[-1]) / float(s.iloc[-64]) - 1.0) * 100.0
        rows.append((r3m, r1m, f"{name} ({t.replace('-USD','')})"))
    rows.sort(reverse=True)

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(10, 5.8), facecolor="#0F172A")
    ax.set_facecolor("#1E293B")

    y = np.arange(len(rows))
    h = 0.38
    r3_vals = [r[0] for r in rows]
    r1_vals = [r[1] for r in rows]
    lbls = [r[2] for r in rows]

    ax.barh(y - h / 2, r3_vals, height=h, color=["#22C55E" if v >= 0 else "#EF4444" for v in r3_vals], label="Perf. 3 mois (%)")
    ax.barh(y + h / 2, r1_vals, height=h, color=["#38BDF8" if v >= 0 else "#F59E0B" for v in r1_vals], alpha=0.85, label="Perf. 1 mois (%)")
    ax.axvline(0, color="#94A3B8", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(lbls, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Performance (%)", fontsize=9)
    ax.set_title("Rotation Mondiale des Secteurs & Classes d'Actifs (1m vs 3m)", color="#F8FAFC", fontsize=12, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.15)
    ax.legend(loc="lower right", fontsize=9)

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)

    best_s = rows[0][2] if rows else "?"
    worst_s = rows[-1][2] if rows else "?"
    cap = f"🌍 *Radar Secteurs & Classes d'Actifs*\n🥇 Leader 3m : *{best_s}* (`{rows[0][0]:+.1f}%`)\n🥉 Lanterne 3m : *{worst_s}* (`{rows[-1][0]:+.1f}%`)"
    send_telegram_photo(buf.getvalue(), cap, tg_token, tg_chat_id)


def _send_asset_analysis(symbol_raw: str, tg_token: str, tg_chat_id: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sym = symbol_raw.strip().upper().replace("/", "-")
    crypto_short = {"BTC", "ETH", "SOL", "AVAX", "LINK", "DOGE", "XRP", "AAVE", "LTC", "ADA"}
    if sym in crypto_short:
        sym = f"{sym}-USD"

    df = yf.download(sym, period="1y", interval="1d", progress=False, auto_adjust=True)
    if hasattr(df.columns, "levels"):
        df.columns = df.columns.get_level_values(0)
    if df is None or len(df) < 60 or "Close" not in df.columns:
        send_telegram(f"❌ Symbole `{symbol_raw}` introuvable. Essaie par ex. `/analyse NVDA`, `/analyse BTC` ou `/analyse GLD`.", tg_token, tg_chat_id)
        return

    c = df["Close"].dropna()
    px = float(c.iloc[-1])
    r1d = (px / float(c.iloc[-2]) - 1.0) * 100.0
    r1m = (px / float(c.iloc[-22]) - 1.0) * 100.0 if len(c) > 22 else 0.0
    r3m = (px / float(c.iloc[-64]) - 1.0) * 100.0 if len(c) > 64 else 0.0
    r6m = (px / float(c.iloc[-127]) - 1.0) * 100.0 if len(c) > 127 else 0.0
    hi52 = float(c.max())
    dd52 = (px / hi52 - 1.0) * 100.0

    sma50 = c.rolling(50).mean()
    sma200 = c.rolling(200).mean()
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rsi = 100.0 - (100.0 / (1.0 + gain / (loss + 1e-8)))
    rsi_now = float(rsi.iloc[-1])
    vol_ann = float(c.pct_change().iloc[-20:].std() * np.sqrt(252.0 if not sym.endswith("-USD") else 365.0) * 100.0)

    s50_val = float(sma50.iloc[-1])
    s200_val = float(sma200.iloc[-1]) if not np.isnan(sma200.iloc[-1]) else s50_val
    if px > s50_val and px > s200_val:
        verdict = "🟢 HAUSSIER"
    elif px < s50_val and px < s200_val:
        verdict = "🔴 BAISSIER"
    else:
        verdict = "🟡 NEUTRE / TRANSITION"

    # Graphique PNG 6 mois + panneau RSI
    sub_c = c.iloc[-130:]
    sub_50 = sma50.iloc[-130:]
    sub_200 = sma200.iloc[-130:]
    sub_rsi = rsi.iloc[-130:]

    plt.style.use("dark_background")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.2), gridspec_kw={"height_ratios": [3, 1]}, facecolor="#0F172A")
    fig.suptitle(f"Analyse Technique — {sym} ({px:,.2f} $) | {verdict.split(' ', 1)[1]}", color="#F8FAFC", fontsize=12, fontweight="bold")

    ax1.set_facecolor("#1E293B")
    ax1.plot(sub_c.index, sub_c, color="#38BDF8", linewidth=2.0, label="Prix")
    ax1.plot(sub_50.index, sub_50, color="#22C55E", linewidth=1.3, linestyle="--", label="SMA 50")
    ax1.plot(sub_200.index, sub_200, color="#EF4444", linewidth=1.3, linestyle="--", label="SMA 200")
    ax1.grid(True, alpha=0.15)
    ax1.legend(loc="upper left", fontsize=8)

    ax2.set_facecolor("#1E293B")
    ax2.plot(sub_rsi.index, sub_rsi, color="#A855F7", linewidth=1.5)
    ax2.axhline(70, color="#EF4444", linestyle="--", linewidth=0.9, alpha=0.7)
    ax2.axhline(30, color="#22C55E", linestyle="--", linewidth=0.9, alpha=0.7)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("RSI 14", fontsize=8)
    ax2.grid(True, alpha=0.15)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=135, facecolor=fig.get_facecolor())
    plt.close(fig)

    cap = (
        f"🔎 *Analyse {sym}* — {verdict}\n"
        f"• Prix : `{px:,.2f} $` (1j `{r1d:+.2f}%`)\n"
        f"• Perf : 1m `{r1m:+.1f}%` | 3m `{r3m:+.1f}%` | 6m `{r6m:+.1f}%`\n"
        f"• RSI 14 : `{rsi_now:.1f}` | Vol : `{vol_ann:.0f}%/an` | vs Pic 1an : `{dd52:+.1f}%`"
    )
    send_telegram_photo(buf.getvalue(), cap, tg_token, tg_chat_id)


def _send_portfolio_graph(tg_token: str, tg_chat_id: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tc = _get_trading_client()
    acct = tc.get_account()
    equity_now = float(acct.equity)
    cash_now = float(acct.cash)
    positions = tc.get_all_positions()

    dates, eqs = [], []
    if os.path.exists(LOG_FILE):
        try:
            df = pd.read_csv(LOG_FILE)
            if "date" in df.columns and "equity" in df.columns:
                dates = [str(d)[:10] for d in df["date"].tolist()]
                eqs = [float(v) for v in df["equity"].tolist()]
        except Exception:
            pass
    dates.append("Live")
    eqs.append(equity_now)

    labels, values, colors = [], [], []
    if cash_now > 100:
        labels.append("Cash (Crypto 4h)")
        values.append(cash_now)
        colors.append("#38BDF8")
    for p in sorted(positions, key=lambda x: float(x.market_value), reverse=True):
        mv = float(p.market_value)
        if mv > 50:
            labels.append(p.symbol)
            values.append(mv)
            is_c = is_crypto_yf(alpaca_pos_to_yf(p.symbol))
            colors.append("#F59E0B" if is_c else "#22C55E")

    plt.style.use("dark_background")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), facecolor="#0F172A")
    fig.suptitle(f"IA Trading Bot — Capital Live : {equity_now:,.2f} $ ({(equity_now/INITIAL_CAPITAL-1)*100:+.2f}%)", color="#F8FAFC", fontsize=13, fontweight="bold")

    ax1.set_facecolor("#1E293B")
    ax1.plot(range(len(eqs)), eqs, color="#38BDF8", linewidth=2.5, marker="o", markersize=5)
    ax1.axhline(INITIAL_CAPITAL, color="#94A3B8", linestyle="--", linewidth=1, alpha=0.6, label="Capital initial (100k$)")
    ax1.fill_between(range(len(eqs)), eqs, min(eqs) * 0.99, color="#38BDF8", alpha=0.12)
    ax1.set_title("Évolution du Capital ($)", color="#E2E8F0", fontsize=11)
    ax1.set_xticks(range(len(dates)))
    ax1.set_xticklabels(dates, rotation=30, ha="right", fontsize=8)
    ax1.grid(True, alpha=0.15)
    ax1.legend(loc="best", fontsize=8)

    ax2.set_facecolor("#1E293B")
    y_pos = range(len(labels))
    bars = ax2.barh(y_pos, [v / equity_now * 100.0 for v in values], color=colors)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlabel("% du portefeuille", fontsize=9)
    ax2.set_title("Répartition Actuelle (%)", color="#E2E8F0", fontsize=11)
    ax2.grid(True, axis="x", alpha=0.15)
    for bar, v in zip(bars, values):
        ax2.text(bar.get_width() + 0.8, bar.get_y() + bar.get_height() / 2, f"{v/equity_now*100:.1f}%", va="center", color="#F8FAFC", fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)

    caption = f"📈 *Graphique Portefeuille Live* — Capital : `{equity_now:,.2f} $` | Cash libre : `{cash_now:,.0f} $`"
    send_telegram_photo(buf.getvalue(), caption, tg_token, tg_chat_id)


def _send_crypto_radar(tg_token: str, tg_chat_id: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data_client = CryptoHistoricalDataClient(os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY"))
    lines = ["⚡ *Radar Crypto 4h en Direct (BTC / ETH / SOL)*\n"]

    plt.style.use("dark_background")
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), facecolor="#0F172A")
    fig.suptitle("Radar Crypto 4h (30 derniers jours + EMA 20j / EMA 60j)", color="#F8FAFC", fontsize=12, fontweight="bold")

    for ax, (code, cfg) in zip(axes, CRYPTO_SLEEVE.items()):
        df_4h = fetch_closed_4h_bars(data_client, cfg["alpaca_order"], lookback_days=135)
        sig = compute_signal_for_asset(df_4h)
        tact = "⚡4h+" if sig["tactical_bull"] else "💤4h-"
        lines.append(
            f"• *{code}* : `{sig['last_close']:,.2f} $` | Score `{sig['trend_score']:.2f}` ({tact}) | "
            f"Vol `{sig['realized_vol']*100:.0f}%` → Cible poche : *{sig['pocket_ratio']*100:.0f}%*"
        )

        sub = df_4h.iloc[-180:]
        ema20 = df_4h["Close"].ewm(span=20 * 6, adjust=False).mean().iloc[-180:]
        ema60 = df_4h["Close"].ewm(span=60 * 6, adjust=False).mean().iloc[-180:]

        ax.set_facecolor("#1E293B")
        ax.plot(sub.index, sub["Close"], color="#38BDF8", linewidth=1.8, label=f"{code} ({sig['last_close']:,.1f}$)")
        ax.plot(sub.index, ema20, color="#22C55E", linewidth=1.2, linestyle="--", label="EMA 20j")
        ax.plot(sub.index, ema60, color="#EF4444", linewidth=1.2, linestyle="--", label="EMA 60j")
        ax.set_title(f"{code}/USD — Cible: {sig['pocket_ratio']*100:.0f}% ({tact})", color="#E2E8F0", fontsize=10)
        ax.grid(True, alpha=0.15)
        ax.legend(loc="upper left", fontsize=8)
        ax.tick_params(axis="x", labelsize=7)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=135, facecolor=fig.get_facecolor())
    plt.close(fig)

    send_telegram_photo(buf.getvalue(), "\n".join(lines), tg_token, tg_chat_id)


def _poll_loop(tg_token: str, tg_chat_id: str) -> None:
    _register_bot_commands(tg_token)
    offset = None

    try:
        init = _tg_api(tg_token, "getUpdates", {"timeout": 0}, timeout=10)
        updates = init.get("result", [])
        if updates:
            offset = updates[-1]["update_id"] + 1
    except Exception as e:
        print(f"Info init getUpdates Telegram : {e}", flush=True)

    print("👂 Écouteur Telegram actif (13 commandes : /bilan /graph /crypto /top /analyse /secteurs /risque /perf /macro /ordres /statut /logs /aide)...", flush=True)

    backoff = 5
    while True:
        try:
            params = {"timeout": 15, "allowed_updates": json.dumps(["message"])}
            if offset is not None:
                params["offset"] = offset
            res = _tg_api(tg_token, "getUpdates", params, timeout=22)
            backoff = 5

            for upd in res.get("result", []):
                offset = upd["update_id"] + 1
                msg = upd.get("message") or {}
                chat = msg.get("chat") or {}
                chat_id = str(chat.get("id", ""))
                text = (msg.get("text") or "").strip()

                if chat_id != str(tg_chat_id) or not text.startswith("/"):
                    continue

                parts = text.split()
                cmd = parts[0].split("@")[0].lower()
                arg = parts[1] if len(parts) > 1 else ""
                print(f"📩 Commande Telegram reçue : {text}", flush=True)

                try:
                    if cmd == "/bilan":
                        send_daily_portfolio_summary(update_daily_marker=False)
                    elif cmd in ("/graph", "/chart", "/graphique"):
                        _send_portfolio_graph(tg_token, tg_chat_id)
                    elif cmd == "/crypto":
                        _send_crypto_radar(tg_token, tg_chat_id)
                    elif cmd == "/top":
                        _send_top_equities(tg_token, tg_chat_id)
                    elif cmd in ("/analyse", "/analyze"):
                        if not arg:
                            send_telegram("💡 Utilisation : `/analyse NVDA`, `/analyse BTC` ou `/analyse GLD`", tg_token, tg_chat_id)
                        else:
                            _send_asset_analysis(arg, tg_token, tg_chat_id)
                    elif cmd in ("/secteurs", "/sectors"):
                        _send_sectors_chart(tg_token, tg_chat_id)
                    elif cmd in ("/risque", "/risk"):
                        _send_risk(tg_token, tg_chat_id)
                    elif cmd == "/perf":
                        _send_perf(tg_token, tg_chat_id)
                    elif cmd == "/macro":
                        _send_macro(tg_token, tg_chat_id)
                    elif cmd in ("/ordres", "/orders"):
                        _send_orders(tg_token, tg_chat_id)
                    elif cmd in ("/statut", "/status"):
                        _send_status(tg_token, tg_chat_id)
                    elif cmd == "/logs":
                        _send_logs(tg_token, tg_chat_id)
                    elif cmd in ("/aide", "/help", "/start"):
                        _send_help(tg_token, tg_chat_id)
                except Exception as cmd_err:
                    print(f"Erreur commande {cmd} : {cmd_err}", flush=True)
                    send_telegram(f"⚠️ Erreur sur `{cmd}` : `{cmd_err}`", tg_token, tg_chat_id)

        except Exception as e:
            err_s = str(e)
            if "104" not in err_s and "timed out" not in err_s.lower():
                print(f"Avertissement écouteur Telegram : {err_s}", flush=True)
            time.sleep(backoff)
            backoff = min(backoff * 2, 30)


def start_telegram_listener(tg_token: str | None, tg_chat_id: str | None) -> threading.Thread | None:
    if not tg_token or not tg_chat_id:
        return None
    t = threading.Thread(target=_poll_loop, args=(tg_token, str(tg_chat_id)), daemon=True)
    t.start()
    return t
