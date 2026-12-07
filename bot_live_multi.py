"""Moteur d'exécution Multi-Actifs Global (39 actifs Alpaca : Actions US + ETFs + Or + Obligations + Crypto).

Avantages majeurs par rapport au bot Crypto seul :
- 0 $ de commission sur toutes les Actions & ETFs US sur Alpaca (ordres fractionnés dès 10 $).
- Le capital ne dort jamais à 0 % quand la crypto baisse : il bascule automatiquement vers les
  meilleurs leaders Actions/ETFs/Or en tendance haussière, et place tout excédent en `SHY` (T-Bills ~4-5 %/an).
- Backtest 7 ans (2019-2026) : +469.6 % (2019-2023), +17.7 % sur les 12 derniers mois baissiers crypto
  (75 % de mois positifs vs 25 % en crypto seule !).
"""
import os
import csv
import time
import datetime
from dotenv import load_dotenv
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.data.historical import CryptoHistoricalDataClient

from strategy_core import (
    BASE_DIR,
    load_state,
    save_state,
    is_in_cooldown,
    cancel_open_orders_for_symbol,
    execute_smart_order,
    send_telegram,
)
from multi_asset_engine import (
    SAFE_CASH,
    MIN_TRADE_WEIGHT_DIFF,
    is_crypto_yf,
    yf_to_alpaca_order,
    yf_to_alpaca_pos,
    alpaca_pos_to_yf,
    fetch_closed_multi_asset_closes,
    compute_multi_asset_targets,
)
from gemini_news_guard import evaluate_macro_risk

load_dotenv()
api_key = os.getenv("ALPACA_API_KEY")
secret_key = os.getenv("ALPACA_SECRET_KEY")
tg_token = os.getenv("TELEGRAM_TOKEN")
tg_chat_id = os.getenv("TELEGRAM_CHAT_ID")

INITIAL_CAPITAL = 100000.0
LOG_FILE = os.path.join(BASE_DIR, "trades_log.csv")


def append_trade_log(row_dict: dict) -> None:
    file_exists = os.path.exists(LOG_FILE)
    fieldnames = [
        "date", "equity", "total_pnl", "total_pct",
        "BTC_signal", "BTC_pos", "BTC_action",
        "ETH_signal", "ETH_pos", "ETH_action",
        "SOL_signal", "SOL_pos", "SOL_action",
    ]
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row_dict)


def _submit_equity_order(trading_client, symbol: str, side: OrderSide, usd_amount: float) -> str:
    """Passe un ordre fractionné sans commission sur Actions/ETFs US (TimeInForce.DAY obligatoire sur Alpaca)."""
    usd_clean = round(usd_amount, 2)
    if usd_clean < 10.0:
        return "Montant < 10$ ignoré"
    trading_client.submit_order(
        MarketOrderRequest(
            symbol=symbol,
            notional=usd_clean,
            side=side,
            time_in_force=TimeInForce.DAY,
        )
    )
    return f"Marché 0$ comm ({usd_clean:,.0f}$)"


def send_daily_portfolio_summary() -> None:
    """Envoie un bilan journalier propre après la clôture de Wall Street (sans passer d'ordres)."""
    if not api_key or not secret_key:
        return
    trading_client = TradingClient(api_key, secret_key, paper=True)
    state = load_state()
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    today_str = now_utc.strftime("%Y-%m-%d")
    now_str = now_utc.strftime("%d/%m/%Y %H:%M UTC")

    account = trading_client.get_account()
    equity = float(account.equity)
    cash = float(account.cash)
    total_pnl = equity - INITIAL_CAPITAL
    total_pct = (total_pnl / INITIAL_CAPITAL) * 100.0

    positions = sorted(trading_client.get_all_positions(), key=lambda p: float(p.market_value), reverse=True)
    lines = [
        "📊 *Bilan Quotidien — Portefeuille Multi-Actifs (39 actifs)*",
        f"📅 {now_str}",
        f"💰 *Capital :* `{equity:,.2f} $`",
        f"📈 *Perf. totale :* `{total_pnl:+,.2f} $` ({total_pct:+.2f}%)",
        f"💵 *Cash libre :* `{cash:,.2f} $`",
        "",
    ]
    if positions:
        for p in positions:
            mv = float(p.market_value)
            w = (mv / equity * 100.0) if equity > 0 else 0.0
            plpc = float(p.unrealized_plpc) * 100.0
            lines.append(f"• *{p.symbol}* : `{mv:,.0f} $` ({w:.1f}%) | `{plpc:+.2f}%`")
    else:
        lines.append("• 100% Cash (en attente de l'ouverture US pour le prochain rééquilibrage)")

    state["last_daily_report_date"] = today_str
    state["last_report_ts"] = now_utc.timestamp()
    save_state(state)

    msg = "\n".join(lines)
    print(msg, flush=True)
    send_telegram(msg, tg_token, tg_chat_id)


def run_trading_bot(force_telegram: bool = False) -> bool:
    """Exécute le rééquilibrage complet Multi-Actifs (39 actifs) lorsque Wall Street est ouvert.
    Retourne True si le rééquilibrage a bien été exécuté, False si le marché US était fermé.
    """
    if not api_key or not secret_key:
        raise RuntimeError("Clés ALPACA_API_KEY / ALPACA_SECRET_KEY manquantes.")

    trading_client = TradingClient(api_key, secret_key, paper=True)
    data_client = CryptoHistoricalDataClient(api_key, secret_key)

    clock = trading_client.get_clock()
    if not clock.is_open:
        print("⏸️ Marché US fermé : rééquilibrage Multi-Actifs reporté à l'ouverture de Wall Street.", flush=True)
        return False

    state = load_state()
    peaks = state.setdefault("peaks", {})
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    now_str = now_utc.strftime("%d/%m/%Y %H:%M UTC")
    today_str = now_utc.strftime("%Y-%m-%d")

    # 1. Positions actuelles et détection des cooldowns actifs
    account = trading_client.get_account()
    equity = float(account.equity)
    positions_map = {p.symbol: p for p in trading_client.get_all_positions()}
    held_yf = {alpaca_pos_to_yf(sym) for sym in positions_map if sym != SAFE_CASH}

    active_cooldowns = set()
    for sym in list(state.get("cooldowns", {}).keys()):
        in_cd, _ = is_in_cooldown(state, sym, now_utc)
        if in_cd:
            active_cooldowns.add(sym)

    # 2. Téléchargement des clôtures ajustées sur les 39 actifs + Filtre IA Gemini
    closes = fetch_closed_multi_asset_closes(lookback_days=420)
    macro_guard = evaluate_macro_risk(["SPY", "QQQ", "GLD", "BTC", "ETH"])
    macro_mult = float(macro_guard["exposure_multiplier"])

    res = compute_multi_asset_targets(
        closes=closes,
        currently_held_yf=held_yf,
        cooldown_pos_symbols=active_cooldowns,
        macro_multiplier=macro_mult,
    )
    targets_yf = res["targets_yf"]
    metrics = res["metrics"]

    # Conversion en symboles Alpaca (position)
    target_by_pos = {yf_to_alpaca_pos(t): (t, w) for t, w in targets_yf.items()}

    # 3. PHASE A : Exécuter TOUTES LES VENTES d'abord (sorties + allègements) pour libérer le cash
    actions_log = []
    sold_any = False

    # 3a. Fermer les positions qui sortent du Top / de la cible
    for pos_sym, pos in list(positions_map.items()):
        if pos_sym not in target_by_pos:
            try:
                val = float(pos.market_value)
                yf_t = alpaca_pos_to_yf(pos_sym)
                cancel_open_orders_for_symbol(trading_client, yf_to_alpaca_order(yf_t), pos_sym)
                trading_client.close_position(pos_sym)
                peaks.pop(pos_sym, None)
                actions_log.append(f"🔴 VENTE TOTALE *{pos_sym}* (`-{val:,.0f} $`)")
                sold_any = True
            except Exception as e:
                actions_log.append(f"⚠️ Erreur vente *{pos_sym}* : `{e}`")

    # 3b. Alléger les positions surpondérées (> 3% d'écart)
    for pos_sym, (yf_t, tgt_w) in target_by_pos.items():
        pos = positions_map.get(pos_sym)
        if not pos:
            continue
        pos_val = float(pos.market_value)
        pos_qty = float(pos.qty)
        tgt_val = equity * tgt_w
        diff_usd = tgt_val - pos_val
        if diff_usd < -(equity * MIN_TRADE_WEIGHT_DIFF) and abs(diff_usd) >= 25.0:
            try:
                sell_usd = round(min(abs(diff_usd), pos_val * 0.99), 2)
                if is_crypto_yf(yf_t):
                    info = execute_smart_order(
                        trading_client, data_client, yf_to_alpaca_order(yf_t),
                        pos_sym, OrderSide.SELL, sell_usd, max_sell_qty=pos_qty,
                    )
                else:
                    cancel_open_orders_for_symbol(trading_client, pos_sym, pos_sym)
                    info = _submit_equity_order(trading_client, pos_sym, OrderSide.SELL, sell_usd)
                actions_log.append(f"🟠 ALLÈGEMENT *{pos_sym}* (`-{sell_usd:,.0f} $` | {info})")
                sold_any = True
            except Exception as e:
                actions_log.append(f"⚠️ Erreur allègement *{pos_sym}* : `{e}`")

    if sold_any:
        time.sleep(5)

    # 4. PHASE B : Exécuter LES ACHATS (Leaders d'abord, puis SHY avec le reliquat de cash)
    buy_order = sorted(
        target_by_pos.items(),
        key=lambda kv: (kv[0] == SAFE_CASH, -kv[1][1]),
    )
    for pos_sym, (yf_t, tgt_w) in buy_order:
        pos = positions_map.get(pos_sym)
        pos_val = float(pos.market_value) if pos else 0.0
        tgt_val = equity * tgt_w
        diff_usd = tgt_val - pos_val

        # Pour une nouvelle position, on achète dès >= 50 $ ; pour un renforcement, dès >= 3% d'écart
        need_buy = (pos is None and diff_usd >= 50.0) or (diff_usd >= equity * MIN_TRADE_WEIGHT_DIFF and diff_usd >= 50.0)
        if not need_buy:
            continue

        try:
            acct_now = trading_client.get_account()
            cash_avail = float(acct_now.buying_power if not is_crypto_yf(yf_t) else acct_now.cash)
            # Ne jamais utiliser de levier : plafonner strictement au cash réel
            real_cash = float(acct_now.cash)
            buy_usd = round(min(diff_usd, max(0.0, real_cash * 0.985)), 2)
            if buy_usd < 25.0:
                continue

            if is_crypto_yf(yf_t):
                info = execute_smart_order(
                    trading_client, data_client, yf_to_alpaca_order(yf_t),
                    pos_sym, OrderSide.BUY, buy_usd,
                )
            else:
                cancel_open_orders_for_symbol(trading_client, pos_sym, pos_sym)
                info = _submit_equity_order(trading_client, pos_sym, OrderSide.BUY, buy_usd)

            px_ref = metrics.get(yf_t, {}).get("price", 0.0)
            if px_ref > 0:
                peaks[pos_sym] = max(peaks.get(pos_sym, 0.0), px_ref)
            actions_log.append(f"🟢 ACHAT *{pos_sym}* (`+{buy_usd:,.0f} $` → cible {tgt_w*100:.1f}% | {info})")
            time.sleep(1)
        except Exception as e:
            actions_log.append(f"⚠️ Erreur achat *{pos_sym}* : `{e}`")

    # 5. Bilan final, sauvegarde d'état & journal CSV compatible Google Sheets
    time.sleep(3)
    account_after = trading_client.get_account()
    equity_after = float(account_after.equity)
    cash_after = float(account_after.cash)
    pos_after = {p.symbol: float(p.market_value) for p in trading_client.get_all_positions()}

    total_pnl = equity_after - INITIAL_CAPITAL
    total_pct = (total_pnl / INITIAL_CAPITAL) * 100.0

    rapport = [
        "🌍 *Rééquilibrage Multi-Actifs Global (39 actifs Alpaca)*",
        f"📅 {now_str}",
        f"💰 *Capital :* `{equity_after:,.2f} $`",
        f"📈 *Perf. totale :* `{total_pnl:+,.2f} $` ({total_pct:+.2f}%)",
        f"💵 *Cash libre :* `{cash_after:,.2f} $`",
    ]
    if macro_guard.get("enabled"):
        rapport.append(
            f"🧠 *Filtre Gemini :* `{macro_guard['risk_level']}` (×{macro_mult:.1f}) — _{macro_guard['summary']}_"
        )
    rapport.append("")
    rapport.append("🏆 *Allocation Cible Retenue :*")
    for yf_t, w in sorted(targets_yf.items(), key=lambda kv: kv[1], reverse=True):
        m = metrics.get(yf_t)
        pos_sym = yf_to_alpaca_pos(yf_t)
        if m:
            rapport.append(
                f"• *{pos_sym}* : *{w*100:.1f}%* (3m `{m['r63']*100:+.1f}%` | 6m `{m['r126']*100:+.1f}%` | Score `{m['score']:.2f}`)"
            )
        else:
            rapport.append(f"• *{pos_sym}* (Refuge T-Bills) : *{w*100:.1f}%*")

    if actions_log:
        rapport.append("")
        rapport.append("⚡ *Ordres Exécutés :*")
        rapport.extend(actions_log)
    else:
        rapport.append("\n✅ Portefeuille déjà aligné (aucun ordre nécessaire).")

    state["last_multi_rebalance_date"] = today_str
    state["last_daily_report_date"] = today_str
    state["last_report_ts"] = now_utc.timestamp()
    save_state(state)

    top_str = "+".join(yf_to_alpaca_pos(t) for t in list(targets_yf.keys())[:4])
    append_trade_log({
        "date": now_str,
        "equity": round(equity_after, 2),
        "total_pnl": round(total_pnl, 2),
        "total_pct": round(total_pct, 2),
        "BTC_signal": f"{targets_yf.get('BTC-USD', 0.0)*100:.0f}%",
        "BTC_pos": round(pos_after.get("BTCUSD", 0.0), 2),
        "BTC_action": f"Multi-Actifs ({top_str})",
        "ETH_signal": f"{targets_yf.get('ETH-USD', 0.0)*100:.0f}%",
        "ETH_pos": round(pos_after.get("ETHUSD", 0.0), 2),
        "ETH_action": f"{len(targets_yf)} positions actives",
        "SOL_signal": f"{targets_yf.get('SOL-USD', 0.0)*100:.0f}%",
        "SOL_pos": round(pos_after.get("SOLUSD", 0.0), 2),
        "SOL_action": f"{len(actions_log)} ordres",
    })

    message_final = "\n".join(rapport)
    print(message_final, flush=True)
    send_telegram(message_final, tg_token, tg_chat_id)
    return True


if __name__ == "__main__":
    try:
        run_trading_bot(force_telegram=True)
    except Exception as e:
        err_msg = f"🚨 *ALERTE ERREUR ROBOT MULTI-ACTIFS*\n`{str(e)}`"
        print(err_msg, flush=True)
        send_telegram(err_msg, tg_token, tg_chat_id)
        raise
