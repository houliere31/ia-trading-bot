"""Moteur d'exécution Multi-Timeframe 4h (évalué 6x/jour à chaque clôture de bougie 4h UTC).

Gagnant du backtest comparatif (frais Alpaca 0.30% inclus) :
- 1h Intraday rapide : -83.2% (détruit par les frais)
- Journalier pur     : +15.6% (Sharpe 0.48)
- Hybride Multi-TF 4h: +18.7% (Sharpe 0.56, MaxDD le plus bas -24.8%, Buy & Hold -34.4%)
"""
import os
import csv
import time
import datetime
from dotenv import load_dotenv
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide
from alpaca.data.historical import CryptoHistoricalDataClient

from strategy_core import (
    BASE_DIR,
    PORTFOLIO_WEIGHTS,
    REBALANCE_HYSTERESIS,
    current_4h_slot_utc,
    load_state,
    save_state,
    is_in_cooldown,
    fetch_closed_4h_bars,
    compute_signal_for_asset,
    cancel_open_orders_for_symbol,
    execute_smart_order,
    send_telegram,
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


def run_trading_bot(force_telegram: bool = False) -> None:
    if not api_key or not secret_key:
        raise RuntimeError("Clés ALPACA_API_KEY / ALPACA_SECRET_KEY manquantes.")

    trading_client = TradingClient(api_key, secret_key, paper=True)
    data_client = CryptoHistoricalDataClient(api_key, secret_key)
    state = load_state()
    peaks = state.setdefault("peaks", {})

    now_utc = datetime.datetime.now(datetime.timezone.utc)
    now_str = now_utc.strftime("%d/%m/%Y %H:%M UTC")
    today_str = now_utc.strftime("%Y-%m-%d")
    slot_str = current_4h_slot_utc(now_utc)

    # 1. Nettoyage automatique des positions orphelines hors-univers
    managed_pos_symbols = {cfg["alpaca_pos"] for cfg in PORTFOLIO_WEIGHTS.values()}
    all_positions = trading_client.get_all_positions()
    orphan_notes = []

    for pos in all_positions:
        if pos.symbol not in managed_pos_symbols:
            try:
                val = float(pos.market_value)
                cancel_open_orders_for_symbol(trading_client, pos.symbol, pos.symbol)
                trading_client.close_position(pos.symbol)
                peaks.pop(pos.symbol, None)
                orphan_notes.append(f"🧹 Liquidation position hors-univers *{pos.symbol}* (`{val:,.0f} $`)")
            except Exception as e:
                orphan_notes.append(f"⚠️ Échec fermeture position hors-univers *{pos.symbol}* : `{e}`")

    if orphan_notes:
        time.sleep(3)

    account = trading_client.get_account()
    equity = float(account.equity)
    positions_map = {p.symbol: p for p in trading_client.get_all_positions()}

    # 2. Analyse des bougies 4h UTC clôturées (Macro 20/60/120j + Tactique 4h EMA 3j/10j + Vol Target)
    raw_signals = {}
    for code, cfg in PORTFOLIO_WEIGHTS.items():
        df_4h = fetch_closed_4h_bars(data_client, cfg["alpaca_order"], lookback_days=135)
        raw_signals[code] = compute_signal_for_asset(df_4h)

    # 2b. Filtre IA Gemini (Actualités & Krachs Macro des dernières 24h)
    # Interroge Gemini uniquement s'il y a un signal haussier ou une position ouverte (ou lors du bilan quotidien)
    has_exposure_or_buy = any(s["pocket_ratio"] > 0 for s in raw_signals.values()) or bool(positions_map)
    if has_exposure_or_buy or force_telegram or (state.get("last_daily_report_date") != today_str):
        macro_guard = evaluate_macro_risk(list(PORTFOLIO_WEIGHTS.keys()))
    else:
        macro_guard = {"enabled": False, "risk_level": "VEILLE", "exposure_multiplier": 1.0, "summary": "100% Cash"}
    macro_mult = float(macro_guard["exposure_multiplier"])

    plans = {}
    for code, cfg in PORTFOLIO_WEIGHTS.items():
        pos_sym = cfg["alpaca_pos"]
        pos = positions_map.get(pos_sym)
        pos_qty = float(pos.qty) if pos else 0.0
        pos_val = float(pos.market_value) if pos else 0.0
        unrealized_plpc = float(pos.unrealized_plpc) * 100.0 if pos else 0.0

        sig = raw_signals[code]
        current_price = float(pos.current_price) if pos else sig["last_close"]

        if pos_qty > 0:
            prev_peak = peaks.get(pos_sym, float(pos.avg_entry_price))
            peaks[pos_sym] = max(prev_peak, current_price, float(pos.avg_entry_price))
        else:
            peaks.pop(pos_sym, None)

        in_cd, cd_txt = is_in_cooldown(state, pos_sym, now_utc)
        target_ratio = 0.0 if in_cd else round(sig["pocket_ratio"] * macro_mult, 4)

        pocket_budget = equity * cfg["weight"]
        target_val = pocket_budget * target_ratio
        diff_usd = target_val - pos_val

        need_rebalance = (
            abs(diff_usd) >= pocket_budget * REBALANCE_HYSTERESIS
            or (target_ratio == 0.0 and pos_val >= 10.0)
        )

        plans[code] = {
            "cfg": cfg,
            "sig": sig,
            "pos_qty": pos_qty,
            "pos_val": pos_val,
            "unrealized_plpc": unrealized_plpc,
            "current_price": current_price,
            "in_cd": in_cd,
            "target_ratio": target_ratio,
            "pocket_budget": pocket_budget,
            "target_val": target_val,
            "diff_usd": diff_usd,
            "need_rebalance": need_rebalance,
            "traded": False,
            "action_txt": f"⏸️ Cooldown actif ({cd_txt})" if (in_cd and pos_qty == 0) else "Aucun changement (maintien)",
        }

    # 3. PHASE A : Exécuter les VENTES d'abord pour libérer le cash disponible
    sold_any = False
    for code, p in plans.items():
        if not p["need_rebalance"] or p["diff_usd"] >= 0:
            continue
        cfg = p["cfg"]
        pos_sym = cfg["alpaca_pos"]
        if p["target_ratio"] == 0.0 and p["pos_qty"] > 0:
            cancel_open_orders_for_symbol(trading_client, cfg["alpaca_order"], pos_sym)
            trading_client.close_position(pos_sym)
            peaks.pop(pos_sym, None)
            p["action_txt"] = "🔴 VENTE TOTALE -> 100% Cash (Tendance baissière)"
            p["traded"] = True
            sold_any = True
        else:
            sell_usd = round(min(abs(p["diff_usd"]), p["pos_val"]), 2)
            if sell_usd >= 15.0:
                exec_info = execute_smart_order(
                    trading_client,
                    data_client,
                    cfg["alpaca_order"],
                    pos_sym,
                    OrderSide.SELL,
                    sell_usd,
                    max_sell_qty=p["pos_qty"],
                )
                p["action_txt"] = f"🟠 ALLÈGEMENT -{sell_usd:,.2f} $ ({exec_info})"
                p["traded"] = True
                sold_any = True

    if sold_any:
        time.sleep(3)

    # 4. PHASE B : Exécuter les ACHATS avec le cash réellement disponible
    for code, p in plans.items():
        if not p["need_rebalance"] or p["diff_usd"] <= 0:
            continue
        cfg = p["cfg"]
        pos_sym = cfg["alpaca_pos"]
        cash_avail = float(trading_client.get_account().cash)
        buy_usd = round(min(p["diff_usd"], max(0.0, cash_avail * 0.98)), 2)
        if buy_usd >= 15.0:
            exec_info = execute_smart_order(
                trading_client,
                data_client,
                cfg["alpaca_order"],
                pos_sym,
                OrderSide.BUY,
                buy_usd,
            )
            peaks[pos_sym] = max(peaks.get(pos_sym, 0.0), p["current_price"])
            p["action_txt"] = f"🟢 ACHAT +{buy_usd:,.2f} $ ({exec_info})"
            p["traded"] = True
        else:
            p["action_txt"] = "⚪ Achat reporté (cash insuffisant < 15$)"

    # 5. Bilan, journalisation et notification intelligente (trade effectué OU bilan quotidien)
    account_after = trading_client.get_account()
    equity_after = float(account_after.equity)
    cash_after = float(account_after.cash)
    positions_after = {pos.symbol: float(pos.market_value) for pos in trading_client.get_all_positions()}

    total_pnl = equity_after - INITIAL_CAPITAL
    total_pct = (total_pnl / INITIAL_CAPITAL) * 100.0
    any_traded = any(p["traded"] for p in plans.values()) or bool(orphan_notes)
    is_new_day_report = state.get("last_daily_report_date") != today_str

    rapport = [
        "🤖 *Rapport Multi-Timeframe 4h (Macro + Tactique)*",
        f"📅 {now_str} (Créneau `{slot_str}`)",
        f"💰 *Capital :* `{equity_after:,.2f} $`",
        f"📈 *Perf. totale :* `{total_pnl:+,.2f} $` ({total_pct:+.2f}%)",
        f"💵 *Cash dispo :* `{cash_after:,.2f} $`",
    ]
    if macro_guard.get("enabled"):
        rapport.append(
            f"🧠 *Filtre Gemini :* `{macro_guard['risk_level']}` (×{macro_mult:.1f}) — _{macro_guard['summary']}_"
        )
    rapport.append("")
    if orphan_notes:
        rapport.extend(orphan_notes)
        rapport.append("")

    log_entry = {
        "date": now_str,
        "equity": round(equity_after, 2),
        "total_pnl": round(total_pnl, 2),
        "total_pct": round(total_pct, 2),
    }

    for code, p in plans.items():
        cfg = p["cfg"]
        sig = p["sig"]
        pos_val_now = positions_after.get(cfg["alpaca_pos"], p["pos_val"])
        pnl_str = f" ({p['unrealized_plpc']:+.2f}%)" if p["pos_qty"] > 0 else ""
        tact_icon = "⚡4h+" if sig["tactical_bull"] else "💤4h-"
        meta_str = f"Score `{sig['trend_score']:.2f}` ({tact_icon}) | Vol `{sig['realized_vol']*100:.0f}%`"
        rapport.append(
            f"*{code}* (max {cfg['weight']*100:.0f}%) | Cible poche : *{p['target_ratio']*100:.0f}%* | "
            f"Pos : `{pos_val_now:,.0f} $`{pnl_str}\n"
            f"   ↳ {meta_str} → {p['action_txt']}"
        )

        log_entry[f"{code}_signal"] = f"{p['target_ratio']*100:.0f}%"
        log_entry[f"{code}_pos"] = round(pos_val_now, 2)
        log_entry[f"{code}_action"] = p["action_txt"]

    now_ts = now_utc.timestamp()
    recent_report = (now_ts - float(state.get("last_report_ts", 0.0))) < 300.0
    should_notify = any_traded or is_new_day_report or (force_telegram and not recent_report)

    state["last_eval_slot"] = slot_str
    if should_notify:
        state["last_daily_report_date"] = today_str
        state["last_report_ts"] = now_ts

    save_state(state)
    if should_notify:
        append_trade_log(log_entry)

    message_final = "\n".join(rapport)
    print(message_final, flush=True)

    if should_notify:
        send_telegram(message_final, tg_token, tg_chat_id)


if __name__ == "__main__":
    try:
        run_trading_bot(force_telegram=True)
    except Exception as e:
        err_msg = f"🚨 *ALERTE ERREUR ROBOT TRADING*\nL'exécution a échoué :\n`{str(e)}`"
        print(err_msg, flush=True)
        send_telegram(err_msg, tg_token, tg_chat_id)
        raise
