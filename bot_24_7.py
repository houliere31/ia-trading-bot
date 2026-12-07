"""Daemon 24h/24 Google Cloud — Architecture 2 Poches Indépendantes (50% Crypto 4h + 50% Actions/ETFs).

Rythme automatique :
- Toutes les 60 secondes (24/7) : coupe-circuit anti-krach éclair sur toutes les positions (Crypto + Actions).
- Toutes les 4 heures (6x/jour : 00h02, 04h02, 08h02, 12h02, 16h02, 20h02 UTC, week-end inclus) :
  analyse la Poche 1 Crypto 4h (BTC/ETH/SOL, 50% du capital) et achète/vend dès retournement !
- Tous les 10 jours ouvrés (~2 semaines) à l'ouverture de Wall Street :
  rééquilibre la Poche 2 Actions & ETFs US (Top 5 parmi 35 actifs + SHY refuge, 50% du capital, 0$ comm).
- Chaque soir à 21h15 UTC (22h15 Paris) : envoie 1 bilan global propre sur Telegram.
"""
import os
import time
import datetime
from dotenv import load_dotenv

from bot_live_multi import (
    run_crypto_sleeve_4h,
    run_equity_sleeve_rebalance,
    send_daily_portfolio_summary,
)
from stop_loss_guard import check_trailing_and_stop_loss
from multi_asset_engine import REBALANCE_INTERVAL_DAYS
from strategy_core import current_4h_slot_utc, load_state, send_telegram
from telegram_listener import start_telegram_listener

load_dotenv()
tg_token = os.getenv("TELEGRAM_TOKEN")
tg_chat_id = os.getenv("TELEGRAM_CHAT_ID")


def _days_since(date_str: str, today_date: datetime.date) -> int:
    if not date_str:
        return 9999
    try:
        return (today_date - datetime.date.fromisoformat(date_str[:10])).days
    except Exception:
        return 9999


def run_bot_forever() -> None:
    print("🚀 Démarrage Daemon 24/7 — 2 Poches (50% Crypto 4h + 50% Actions/ETFs)...", flush=True)
    start_telegram_listener(tg_token, tg_chat_id)
    send_telegram(
        "🚀 *Robot 24/7 Google Cloud — Mode 2 Poches (50/50)* actif !\n"
        "• ⚡ *Poche 1 Crypto (50%)* : BTC/ETH/SOL analysés *toutes les 4 heures* (24/7)\n"
        "• 🏛️ *Poche 2 Actions/ETFs (50%)* : Top 5 US parmi 35 actifs (0$ comm, tous les 10j ouvrés)\n"
        "• 🛡️ *Surveillance anti-krach* : *toutes les 60 secondes*\n"
        "• 💬 *Commandes Telegram* : tape `/bilan` ou `/statut` à tout moment !",
        tg_token,
        tg_chat_id,
    )
    evaluated_slot_ram = ""
    equity_rebalanced_today = ""

    while True:
        try:
            now_utc = datetime.datetime.now(datetime.timezone.utc)
            today_date = now_utc.date()
            today_str = today_date.isoformat()
            slot_str = current_4h_slot_utc(now_utc)
            state = load_state()

            # 1. POCHE 1 CRYPTO 4H (24/7, 6x/jour dès 2 min après clôture 4h UTC)
            minutes_into_slot = (now_utc.hour % 4) * 60 + now_utc.minute
            crypto_done = (slot_str == evaluated_slot_ram) or (state.get("last_eval_slot") == slot_str)
            if not crypto_done and minutes_into_slot >= 2:
                evaluated_slot_ram = slot_str
                run_crypto_sleeve_4h(force_telegram=False)

            # 2. POCHE 2 ACTIONS/ETFs US (tous les 14 jours calendaires, pendant l'ouverture Wall Street)
            days_eq = _days_since(state.get("last_multi_rebalance_date", ""), today_date)
            if days_eq >= REBALANCE_INTERVAL_DAYS and equity_rebalanced_today != today_str:
                if now_utc.hour > 14 or (now_utc.hour == 14 and now_utc.minute >= 45):
                    if run_equity_sleeve_rebalance(force_telegram=True):
                        equity_rebalanced_today = today_str

            # 3. BILAN QUOTIDIEN UNIQUE (après clôture Wall Street à 21h15 UTC)
            state_now = load_state()
            if (
                state_now.get("last_daily_report_date") != today_str
                and (now_utc.hour > 21 or (now_utc.hour == 21 and now_utc.minute >= 15))
            ):
                send_daily_portfolio_summary()

            # 4. SURVEILLANCE ANTI-KRACH TEMPS RÉEL (toutes les 60 secondes sur les 2 poches)
            check_trailing_and_stop_loss()

        except Exception as e:
            err = f"⚠️ *Erreur boucle 24/7 (2 Poches) :* `{e}`"
            print(err, flush=True)
            send_telegram(err, tg_token, tg_chat_id)

        time.sleep(60)


if __name__ == "__main__":
    run_bot_forever()
