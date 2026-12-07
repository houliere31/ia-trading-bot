"""Daemon 24h/24 pour VM Google Cloud (Moteur Hybride Multi-Timeframe 4h + Garde-fou 60s).

Architecture la plus rentable validée par backtest (17 298 bougies horaires, frais Alpaca inclus) :
- Toutes les 60 secondes : vérifie le prix réel de chaque position (coupe-circuit anti-krach éclair
  -18% sous l'entrée / -22% sous le sommet + Cooldown 72h).
- Toutes les 4 heures (6x/jour à 00h02, 04h02, 08h02, 12h02, 16h02, 20h02 UTC) : analyse les bougies
  4h clôturées en combinant la Tendance Macro (20/60/120j), l'Accélération Tactique 4h (EMA 3j/10j)
  et le Ciblage de Volatilité (65%).
"""
import os
import time
import datetime
from dotenv import load_dotenv

from bot_live_multi import run_trading_bot
from stop_loss_guard import check_trailing_and_stop_loss
from strategy_core import current_4h_slot_utc, load_state, send_telegram

load_dotenv()
tg_token = os.getenv("TELEGRAM_TOKEN")
tg_chat_id = os.getenv("TELEGRAM_CHAT_ID")


def run_bot_forever() -> None:
    print("🚀 Démarrage du Daemon 24/7 Google Cloud (Hybride Multi-Timeframe 4h)...", flush=True)
    send_telegram(
        "🚀 *Robot 24/7 Google Cloud — Moteur Hybride Multi-TF 4h* actif !\n"
        "• Analyse bougies 4h clôturées : *6x/jour* (00h, 04h, 08h, 12h, 16h, 20h UTC)\n"
        "• Surveillance prix anti-krach : *toutes les 60 secondes*",
        tg_token,
        tg_chat_id,
    )
    first_cycle = True

    while True:
        try:
            now_utc = datetime.datetime.now(datetime.timezone.utc)
            slot_str = current_4h_slot_utc(now_utc)
            state = load_state()

            # Attendre 2 minutes après le changement de bloc 4h pour que la bougie Alpaca soit 100% consolidée
            minutes_into_slot = (now_utc.hour % 4) * 60 + now_utc.minute

            if state.get("last_eval_slot") != slot_str and (minutes_into_slot >= 2 or first_cycle):
                print(f"[{now_utc.isoformat()}] Analyse bougies 4h (créneau {slot_str})...", flush=True)
                run_trading_bot(force_telegram=first_cycle)
                first_cycle = False
            else:
                check_trailing_and_stop_loss()

        except Exception as e:
            err = f"⚠️ *Erreur boucle 24/7 Google Cloud :* `{e}`"
            print(err, flush=True)
            send_telegram(err, tg_token, tg_chat_id)

        time.sleep(60)


if __name__ == "__main__":
    run_bot_forever()
