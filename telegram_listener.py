"""Centre de Commandes Interactif Telegram (long-polling léger + génération de graphiques PNG).

Commandes disponibles (sécurisées uniquement sur TELEGRAM_CHAT_ID) :
- /bilan  : Bilan complet du portefeuille en direct (Capital, Cash, Crypto 4h, Actions US)
- /graph  : Graphique PNG (courbe d'évolution du capital + répartition des positions)
- /crypto : Radar Crypto 4h (scores BTC/ETH/SOL + graphique PNG 30 jours)
- /top    : Classement Top 10 en direct parmi les 35 ETFs & Actions US
- /macro  : Météo Macro gratuite (VIX Wall Street + Crypto Fear & Greed + Horloge US)
- /ordres : 10 derniers ordres exécutés sur Alpaca
- /statut : État du robot 24/7, créneaux, cooldowns et filtre macro
- /aide   : Liste de toutes les commandes
"""
import os
import io
import json
import time
import threading
import datetime
import urllib.request
import urllib.parse
import pandas as pd

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import GetOrdersRequest
from alpaca.trading.enums import QueryOrderStatus
from alpaca.data.historical import CryptoHistoricalDataClient

from strategy_core import (
    BASE_DIR,
    load_state,
    fetch_closed_4h_bars,
    compute_signal_for_asset,
    send_telegram,
    send_telegram_photo,
)
from bot_live_multi import CRYPTO_SLEEVE, INITIAL_CAPITAL, LOG_FILE, send_daily_portfolio_summary
from multi_asset_engine import (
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
            {"command": "macro", "description": "Meteo Macro (VIX + Fear & Greed + Bourse US)"},
            {"command": "ordres", "description": "10 derniers ordres executes sur Alpaca"},
            {"command": "statut", "description": "Etat du robot 24/7 et cooldowns"},
            {"command": "aide", "description": "Afficher la liste des commandes"},
        ]
        _tg_api(tg_token, "setMyCommands", {"commands": json.dumps(commands)}, timeout=10)
    except Exception as e:
        print(f"Info setMyCommands Telegram : {e}", flush=True)


def _get_trading_client() -> TradingClient:
    return TradingClient(os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY"), paper=True)


def _send_help(tg_token: str, tg_chat_id: str) -> None:
    msg = (
        "🧭 *Commandes Telegram Disponibles*\n\n"
        "• `/bilan` — Positions détaillées, capital & PnL en direct\n"
        "• `/graph` — Graphique PNG (courbe du capital + répartition)\n"
        "• `/crypto` — Radar Crypto 4h (BTC, ETH, SOL) + graphique 30j\n"
        "• `/top` — Top 10 des meilleurs ETFs & Actions US du moment\n"
        "• `/macro` — Indice VIX, Crypto Fear & Greed et ouverture Wall Street\n"
        "• `/ordres` — 10 derniers ordres exécutés sur Alpaca\n"
        "• `/statut` — Santé du robot 24/7, créneaux & cooldowns\n"
        "• `/aide` — Afficher ce menu"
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
        "💡 Tape `/aide` pour voir toutes les commandes."
    )
    send_telegram(msg, tg_token, tg_chat_id)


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


def _send_portfolio_graph(tg_token: str, tg_chat_id: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tc = _get_trading_client()
    acct = tc.get_account()
    equity_now = float(acct.equity)
    cash_now = float(acct.cash)
    positions = tc.get_all_positions()

    # 1. Charger l'historique du capital depuis trades_log.csv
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

    # 2. Répartition actuelle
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

    # 3. Génération du graphique PNG Dark Mode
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

        sub = df_4h.iloc[-180:]  # 30 derniers jours de bougies 4h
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

    print("👂 Écouteur Telegram actif (/bilan, /graph, /crypto, /top, /macro, /ordres, /statut, /aide)...", flush=True)

    while True:
        try:
            params = {"timeout": 25, "allowed_updates": json.dumps(["message"])}
            if offset is not None:
                params["offset"] = offset
            res = _tg_api(tg_token, "getUpdates", params, timeout=35)

            for upd in res.get("result", []):
                offset = upd["update_id"] + 1
                msg = upd.get("message") or {}
                chat = msg.get("chat") or {}
                chat_id = str(chat.get("id", ""))
                text = (msg.get("text") or "").strip()

                if chat_id != str(tg_chat_id) or not text.startswith("/"):
                    continue

                cmd = text.split()[0].split("@")[0].lower()
                print(f"📩 Commande Telegram reçue : {cmd}", flush=True)

                try:
                    if cmd == "/bilan":
                        send_daily_portfolio_summary(update_daily_marker=False)
                    elif cmd in ("/graph", "/chart", "/graphique"):
                        _send_portfolio_graph(tg_token, tg_chat_id)
                    elif cmd == "/crypto":
                        _send_crypto_radar(tg_token, tg_chat_id)
                    elif cmd == "/top":
                        _send_top_equities(tg_token, tg_chat_id)
                    elif cmd == "/macro":
                        _send_macro(tg_token, tg_chat_id)
                    elif cmd in ("/ordres", "/orders"):
                        _send_orders(tg_token, tg_chat_id)
                    elif cmd in ("/statut", "/status"):
                        _send_status(tg_token, tg_chat_id)
                    elif cmd in ("/aide", "/help", "/start"):
                        _send_help(tg_token, tg_chat_id)
                except Exception as cmd_err:
                    print(f"Erreur commande {cmd} : {cmd_err}", flush=True)
                    send_telegram(f"⚠️ Erreur sur `{cmd}` : `{cmd_err}`", tg_token, tg_chat_id)

        except Exception as e:
            print(f"Avertissement écouteur Telegram : {e}", flush=True)
            time.sleep(5)


def start_telegram_listener(tg_token: str | None, tg_chat_id: str | None) -> threading.Thread | None:
    if not tg_token or not tg_chat_id:
        return None
    t = threading.Thread(target=_poll_loop, args=(tg_token, str(tg_chat_id)), daemon=True)
    t.start()
    return t
