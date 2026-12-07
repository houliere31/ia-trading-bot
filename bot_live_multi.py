"""Architecture Hybride à 2 Poches Indépendantes (50% Crypto 4h 24/7 + 50% Actions & ETFs US).

- Poche 1 (50% du capital — `run_crypto_sleeve_4h`) :
  * Trade activement BTC (22.5%), ETH (15%) et SOL (11.5%) toutes les 4 heures (6x/jour, 24h/24, 7j/7).
  * Utilise le moteur Hybride Multi-TF 4h (+18.7% sur 2025-2026, +1353% en bull) + Filtre IA Gemini.
  * Ne touche jamais aux positions Actions/ETFs ; garde sa réserve en Cash libre pour entrer en 4h chrono
    dès que la crypto repasse haussière (même le week-end).

- Poche 2 (50% du capital — `run_equity_sleeve_rebalance`) :
  * Sélectionne le Top 5 parmi 35 ETFs & Actions US (indices, secteurs, Or, Obligations, leaders US) + SHY refuge.
  * Rééquilibrée tous les 10 jours ouvrés (~2 semaines) à l'ouverture de Wall Street (0$ de commission).
  * Ne touche jamais aux positions Crypto.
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
from multi_asset_engine import (
    SAFE_CASH,
    EQUITY_SLEEVE_WEIGHT,
    MIN_TRADE_WEIGHT_DIFF,
    is_crypto_yf,
    alpaca_pos_to_yf,
    fetch_closed_multi_asset_closes,
    compute_equity_sleeve_targets,
)
from gemini_news_guard import evaluate_macro_risk

load_dotenv()
api_key = os.getenv("ALPACA_API_KEY")
secret_key = os.getenv("ALPACA_SECRET_KEY")
tg_token = os.getenv("TELEGRAM_TOKEN")
tg_chat_id = os.getenv("TELEGRAM_CHAT_ID")

INITIAL_CAPITAL = 100000.0
LOG_FILE = os.path.join(BASE_DIR, "trades_log.csv")

# Poche 1 Crypto 4h (49% max du capital total : BTC 22.5% + ETH 15% + SOL 11.5%)
CRYPTO_SLEEVE = {
    "BTC": {"alpaca_order": "BTC/USD", "alpaca_pos": "BTCUSD", "weight": 0.225},
    "ETH": {"alpaca_order": "ETH/USD", "alpaca_pos": "ETHUSD", "weight": 0.150},
    "SOL": {"alpaca_order": "SOL/USD", "alpaca_pos": "SOLUSD", "weight": 0.115},
}
CRYPTO_POS_SET = {cfg["alpaca_pos"] for cfg in CRYPTO_SLEEVE.values()}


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


def run_crypto_sleeve_4h(force_telegram: bool = False) -> None:
    """Poche 1 (50% du capital) : Analyse bougies 4h clôturées sur BTC, ETH, SOL — 24h/24, 7j/7."""
    if not api_key or not secret_key:
        raise RuntimeError("Clés ALPACA_API_KEY / ALPACA_SECRET_KEY manquantes.")

    trading_client = TradingClient(api_key, secret_key, paper=True)
    data_client = CryptoHistoricalDataClient(api_key, secret_key)
    state = load_state()
    peaks = state.setdefault("peaks", {})

    now_utc = datetime.datetime.now(datetime.timezone.utc)
    now_str = now_utc.strftime("%d/%m/%Y %H:%M UTC")
    slot_str = current_4h_slot_utc(now_utc)

    account = trading_client.get_account()
    equity = float(account.equity)
    positions_map = {p.symbol: p for p in trading_client.get_all_positions()}

    # 1. Calcul des signaux 4h sur BTC, ETH, SOL
    raw_signals = {}
    for code, cfg in CRYPTO_SLEEVE.items():
        df_4h = fetch_closed_4h_bars(data_client, cfg["alpaca_order"], lookback_days=135)
        raw_signals[code] = compute_signal_for_asset(df_4h)

    has_crypto_activity = any(s["pocket_ratio"] > 0 for s in raw_signals.values()) or any(
        sym in positions_map for sym in CRYPTO_POS_SET
    )
    if has_crypto_activity:
        macro_guard = evaluate_macro_risk(["BTC", "ETH", "SOL"])
    else:
        macro_guard = {"enabled": False, "risk_level": "VEILLE", "exposure_multiplier": 1.0, "summary": "Crypto 0%"}
    macro_mult = float(macro_guard["exposure_multiplier"])

    plans = {}
    for code, cfg in CRYPTO_SLEEVE.items():
        pos_sym = cfg["alpaca_pos"]
        pos = positions_map.get(pos_sym)
        pos_qty = float(pos.qty) if pos else 0.0
        pos_val = float(pos.market_value) if pos else 0.0
        plpc = float(pos.unrealized_plpc) * 100.0 if pos else 0.0
        sig = raw_signals[code]
        curr_px = float(pos.current_price) if pos else sig["last_close"]

        if pos_qty > 0:
            peaks[pos_sym] = max(peaks.get(pos_sym, float(pos.avg_entry_price)), curr_px, float(pos.avg_entry_price))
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
            "plpc": plpc,
            "curr_px": curr_px,
            "target_ratio": target_ratio,
            "diff_usd": diff_usd,
            "need_rebalance": need_rebalance,
            "traded": False,
            "action_txt": f"⏸️ Cooldown ({cd_txt})" if (in_cd and pos_qty == 0) else "Maintien",
        }

    # 2. Ventes Crypto d'abord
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
            p["action_txt"] = "🔴 VENTE TOTALE -> Cash"
            p["traded"] = True
            sold_any = True
        else:
            sell_usd = round(min(abs(p["diff_usd"]), p["pos_val"]), 2)
            if sell_usd >= 15.0:
                info = execute_smart_order(
                    trading_client, data_client, cfg["alpaca_order"], pos_sym,
                    OrderSide.SELL, sell_usd, max_sell_qty=p["pos_qty"],
                )
                p["action_txt"] = f"🟠 ALLÈGEMENT -{sell_usd:,.0f} $ ({info})"
                p["traded"] = True
                sold_any = True

    if sold_any:
        time.sleep(3)

    # 3. Achats Crypto ensuite (avec le cash disponible, réservé à la Poche Crypto 24/7)
    for code, p in plans.items():
        if not p["need_rebalance"] or p["diff_usd"] <= 0:
            continue
        cfg = p["cfg"]
        pos_sym = cfg["alpaca_pos"]
        cash_avail = float(trading_client.get_account().cash)
        buy_usd = round(min(p["diff_usd"], max(0.0, cash_avail * 0.98)), 2)
        if buy_usd >= 15.0:
            info = execute_smart_order(
                trading_client, data_client, cfg["alpaca_order"], pos_sym, OrderSide.BUY, buy_usd
            )
            peaks[pos_sym] = max(peaks.get(pos_sym, 0.0), p["curr_px"])
            p["action_txt"] = f"🟢 ACHAT +{buy_usd:,.0f} $ ({info})"
            p["traded"] = True

    any_traded = any(p["traded"] for p in plans.values())
    state["last_eval_slot"] = slot_str
    save_state(state)

    if any_traded or force_telegram:
        acct_after = trading_client.get_account()
        eq_after = float(acct_after.equity)
        cash_after = float(acct_after.cash)
        pos_after = {pos.symbol: float(pos.market_value) for pos in trading_client.get_all_positions()}
        tot_pnl = eq_after - INITIAL_CAPITAL
        tot_pct = (tot_pnl / INITIAL_CAPITAL) * 100.0

        lines = [
            "⚡ *Poche 1 — Trading Crypto 4h (50% capital)*",
            f"📅 {now_str} (Créneau `{slot_str}`)",
            f"💰 *Capital total :* `{eq_after:,.2f} $` ({tot_pct:+.2f}%) | 💵 Cash : `{cash_after:,.0f} $`",
            "",
        ]
        log_row = {"date": now_str, "equity": round(eq_after, 2), "total_pnl": round(tot_pnl, 2), "total_pct": round(tot_pct, 2)}
        for code, p in plans.items():
            cfg = p["cfg"]
            sig = p["sig"]
            mv = pos_after.get(cfg["alpaca_pos"], 0.0)
            tact = "⚡4h+" if sig["tactical_bull"] else "💤4h-"
            lines.append(
                f"• *{code}* (max {cfg['weight']*100:.1f}%) | Cible : *{p['target_ratio']*100:.0f}%* | "
                f"Pos : `{mv:,.0f} $` | `{tact}` → {p['action_txt']}"
            )
            log_row[f"{code}_signal"] = f"{p['target_ratio']*100:.0f}%"
            log_row[f"{code}_pos"] = round(mv, 2)
            log_row[f"{code}_action"] = p["action_txt"]

        if any_traded:
            append_trade_log(log_row)

        msg = "\n".join(lines)
        print(msg, flush=True)
        send_telegram(msg, tg_token, tg_chat_id)
    else:
        print(f"[{now_str}] Poche Crypto 4h ({slot_str}) : aucun changement (0% tendance baissière).", flush=True)


def run_equity_sleeve_rebalance(force_telegram: bool = False) -> bool:
    """Poche 2 (50% du capital) : Top 5 Actions & ETFs US (+ SHY refuge) — ne touche jamais à la Crypto."""
    if not api_key or not secret_key:
        raise RuntimeError("Clés ALPACA_API_KEY / ALPACA_SECRET_KEY manquantes.")

    trading_client = TradingClient(api_key, secret_key, paper=True)
    if not trading_client.get_clock().is_open:
        print("⏸️ Wall Street fermé : rééquilibrage Poche Actions/ETFs reporté à l'ouverture.", flush=True)
        return False

    state = load_state()
    peaks = state.setdefault("peaks", {})
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    now_str = now_utc.strftime("%d/%m/%Y %H:%M UTC")
    today_str = now_utc.strftime("%Y-%m-%d")

    account = trading_client.get_account()
    equity = float(account.equity)
    all_positions = trading_client.get_all_positions()
    # Filtrer uniquement les positions Actions/ETFs (ne JAMAIS toucher BTCUSD/ETHUSD/SOLUSD ici !)
    eq_positions = {p.symbol: p for p in all_positions if not is_crypto_yf(alpaca_pos_to_yf(p.symbol))}
    held_equities = {sym for sym in eq_positions if sym != SAFE_CASH}

    active_cooldowns = set()
    for sym in list(state.get("cooldowns", {}).keys()):
        in_cd, _ = is_in_cooldown(state, sym, now_utc)
        if in_cd:
            active_cooldowns.add(sym)

    closes = fetch_closed_multi_asset_closes(lookback_days=420)
    macro_guard = evaluate_macro_risk(["SPY", "QQQ", "GLD"])
    macro_mult = float(macro_guard["exposure_multiplier"])

    res = compute_equity_sleeve_targets(
        closes=closes,
        currently_held_equities=held_equities,
        cooldown_pos_symbols=active_cooldowns,
        macro_multiplier=macro_mult,
        sleeve_budget_ratio=EQUITY_SLEEVE_WEIGHT,
    )
    targets = res["targets"]
    metrics = res["metrics"]

    actions_log = []
    sold_any = False

    # Phase A : Vendre les Actions/ETFs sortantes + alléger les surpondérées
    for sym, pos in list(eq_positions.items()):
        if sym not in targets:
            try:
                val = float(pos.market_value)
                cancel_open_orders_for_symbol(trading_client, sym, sym)
                trading_client.close_position(sym)
                peaks.pop(sym, None)
                actions_log.append(f"🔴 VENTE TOTALE *{sym}* (`-{val:,.0f} $`)")
                sold_any = True
            except Exception as e:
                actions_log.append(f"⚠️ Erreur vente *{sym}* : `{e}`")

    for sym, tgt_w in targets.items():
        pos = eq_positions.get(sym)
        if not pos:
            continue
        pos_val = float(pos.market_value)
        tgt_val = equity * tgt_w
        diff_usd = tgt_val - pos_val
        if diff_usd < -(equity * MIN_TRADE_WEIGHT_DIFF) and abs(diff_usd) >= 25.0:
            try:
                sell_usd = round(min(abs(diff_usd), pos_val * 0.99), 2)
                cancel_open_orders_for_symbol(trading_client, sym, sym)
                info = _submit_equity_order(trading_client, sym, OrderSide.SELL, sell_usd)
                actions_log.append(f"🟠 ALLÈGEMENT *{sym}* (`-{sell_usd:,.0f} $` | {info})")
                sold_any = True
            except Exception as e:
                actions_log.append(f"⚠️ Erreur allègement *{sym}* : `{e}`")

    if sold_any:
        time.sleep(5)

    # Phase B : Acheter les Actions/ETFs cibles (en respectant le plafond 49% pour préserver la Poche Crypto !)
    buy_order = sorted(targets.items(), key=lambda kv: (kv[0] == SAFE_CASH, -kv[1]))
    for sym, tgt_w in buy_order:
        pos = eq_positions.get(sym)
        pos_val = float(pos.market_value) if pos else 0.0
        tgt_val = equity * tgt_w
        diff_usd = tgt_val - pos_val
        need_buy = (pos is None and diff_usd >= 50.0) or (diff_usd >= equity * MIN_TRADE_WEIGHT_DIFF and diff_usd >= 50.0)
        if not need_buy:
            continue
        try:
            real_cash = float(trading_client.get_account().cash)
            buy_usd = round(min(diff_usd, max(0.0, real_cash * 0.98)), 2)
            if buy_usd < 25.0:
                continue
            cancel_open_orders_for_symbol(trading_client, sym, sym)
            info = _submit_equity_order(trading_client, sym, OrderSide.BUY, buy_usd)
            px_ref = metrics.get(sym, {}).get("price", 0.0)
            if px_ref > 0:
                peaks[sym] = max(peaks.get(sym, 0.0), px_ref)
            actions_log.append(f"🟢 ACHAT *{sym}* (`+{buy_usd:,.0f} $` → cible {tgt_w*100:.1f}% | {info})")
            time.sleep(1)
        except Exception as e:
            actions_log.append(f"⚠️ Erreur achat *{sym}* : `{e}`")

    time.sleep(3)
    acct_after = trading_client.get_account()
    eq_after = float(acct_after.equity)
    cash_after = float(acct_after.cash)
    tot_pnl = eq_after - INITIAL_CAPITAL
    tot_pct = (tot_pnl / INITIAL_CAPITAL) * 100.0

    state["last_multi_rebalance_date"] = today_str
    state["last_daily_report_date"] = today_str
    state["last_report_ts"] = now_utc.timestamp()
    save_state(state)

    top_str = "+".join(list(targets.keys())[:5])
    append_trade_log({
        "date": now_str,
        "equity": round(eq_after, 2),
        "total_pnl": round(tot_pnl, 2),
        "total_pct": round(tot_pct, 2),
        "BTC_signal": "Poche 4h",
        "BTC_pos": 0.0,
        "BTC_action": f"Poche Actions 50% ({top_str})",
        "ETH_signal": "Poche 4h",
        "ETH_pos": 0.0,
        "ETH_action": f"{len(targets)} lignes US",
        "SOL_signal": "Poche 4h",
        "SOL_pos": 0.0,
        "SOL_action": f"{len(actions_log)} ordres",
    })

    lines = [
        "🏛️ *Poche 2 — Actions & ETFs US (50% capital | 0$ comm)*",
        f"📅 {now_str}",
        f"💰 *Capital total :* `{eq_after:,.2f} $` ({tot_pct:+.2f}%)",
        f"💵 *Cash libre (réserve Poche Crypto 4h) :* `{cash_after:,.2f} $`",
        "",
        "🏆 *Top 5 Actions / ETFs retenus :*",
    ]
    for sym, w in sorted(targets.items(), key=lambda kv: kv[1], reverse=True):
        m = metrics.get(sym)
        if m:
            lines.append(f"• *{sym}* : *{w*100:.1f}%* (3m `{m['r63']*100:+.1f}%` | 6m `{m['r126']*100:+.1f}%`)")
        else:
            lines.append(f"• *{sym}* (Refuge T-Bills) : *{w*100:.1f}%*")
    if actions_log:
        lines.append("\n⚡ *Ordres exécutés :*")
        lines.extend(actions_log)

    msg = "\n".join(lines)
    print(msg, flush=True)
    if actions_log or force_telegram:
        send_telegram(msg, tg_token, tg_chat_id)
    return True


def send_daily_portfolio_summary(update_daily_marker: bool = True) -> None:
    """Envoie le bilan complet du portefeuille montrant clairement les 2 poches."""
    if not api_key or not secret_key:
        return
    trading_client = TradingClient(api_key, secret_key, paper=True)
    state = load_state()
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    today_str = now_utc.strftime("%Y-%m-%d")
    now_str = now_utc.strftime("%d/%m/%Y %H:%M UTC")

    acct = trading_client.get_account()
    equity = float(acct.equity)
    cash = float(acct.cash)
    tot_pnl = equity - INITIAL_CAPITAL
    tot_pct = (tot_pnl / INITIAL_CAPITAL) * 100.0

    positions = sorted(trading_client.get_all_positions(), key=lambda p: float(p.market_value), reverse=True)
    crypto_pos = [p for p in positions if is_crypto_yf(alpaca_pos_to_yf(p.symbol))]
    equity_pos = [p for p in positions if not is_crypto_yf(alpaca_pos_to_yf(p.symbol))]

    lines = [
        "📊 *Bilan Portefeuille — 2 Poches (50% Crypto 4h / 50% Actions)*",
        f"📅 {now_str}",
        f"💰 *Capital :* `{equity:,.2f} $` (`{tot_pnl:+,.2f} $` | {tot_pct:+.2f}%)",
        f"💵 *Cash libre (prêt 24/7 Crypto) :* `{cash:,.2f} $`",
        "",
        "⚡ *Poche 1 — Crypto 4h (24/7) :*",
    ]
    if crypto_pos:
        for p in crypto_pos:
            mv = float(p.market_value)
            lines.append(f"• *{p.symbol}* : `{mv:,.0f} $` ({mv/equity*100:.1f}%) | `{float(p.unrealized_plpc)*100:+.2f}%`")
    else:
        lines.append("• 0% investi (tendance baissière — cash prêt pour le prochain signal 4h)")

    lines.append("\n🏛️ *Poche 2 — Actions & ETFs US :*")
    if equity_pos:
        for p in equity_pos:
            mv = float(p.market_value)
            lines.append(f"• *{p.symbol}* : `{mv:,.0f} $` ({mv/equity*100:.1f}%) | `{float(p.unrealized_plpc)*100:+.2f}%`")
    else:
        lines.append("• Aucune position ouverte")

    if update_daily_marker:
        state["last_daily_report_date"] = today_str
        state["last_report_ts"] = now_utc.timestamp()
        save_state(state)

    msg = "\n".join(lines)
    print(msg, flush=True)
    send_telegram(msg, tg_token, tg_chat_id)


def run_trading_bot(force_telegram: bool = False) -> None:
    """Point d'entrée unifié (exécution manuelle)."""
    run_crypto_sleeve_4h(force_telegram=force_telegram)
    run_equity_sleeve_rebalance(force_telegram=force_telegram)


if __name__ == "__main__":
    try:
        run_trading_bot(force_telegram=True)
    except Exception as e:
        err_msg = f"🚨 *ALERTE ERREUR ROBOT 2 POCHES*\n`{str(e)}`"
        print(err_msg, flush=True)
        send_telegram(err_msg, tg_token, tg_chat_id)
        raise
