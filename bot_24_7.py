"""Mode Daemon 24h/24 Optionnel (Unifié avec bot_live_multi.py & stop_loss_guard.py).

Corrections majeures par rapport à l'ancien bot_24_7.py :
1. L'ancien fichier était tronqué à la ligne 231 (SyntaxError) et tradait chaque minute sur 6 cryptos
   en entrant en conflit frontal avec le bot GitHub Actions (churning massif + frais).
2. Ce daemon exécute désormais EXACTEMENT la même stratégie unifiée (Trend + Volatility Targeting)
   que GitHub Actions :
   - Rééquilibrage une seule fois par jour après la clôture UTC (00h05 UTC).
   - Surveillance du coupe-circuit anti-krach toutes les 60 secondes.
   - ATTENTION : Ne lancez ce script sur un PC/VPS QUE si vous désactivez le workflow GitHub Actions
     (un seul exécuteur doit tourner sur le même compte Alpaca).
"""
import os
import time
import datetime
from dotenv import load_dotenv

from bot_live_multi import run_trading_bot
from stop_loss_guard import check_trailing_and_stop_loss
from strategy_core import send_telegram

load_dotenv()
tg_token = os.getenv("TELEGRAM_TOKEN")
tg_chat_id = os.getenv("TELEGRAM_CHAT_ID")


def run_bot_forever() -> None:
    send_telegram(
        "🚀 *Daemon 24/7 Unifié (Trend + Vol Target)* démarré.\n"
        "ℹ️ _Assurez-vous que le workflow GitHub Actions est désactivé pour éviter les exécutions redondantes._",
        tg_token,
        tg_chat_id,
    )
    last_rebalance_date = None

    while True:
        try:
            now_utc = datetime.datetime.now(datetime.timezone.utc)

            # 1. Surveillance coupe-circuit anti-krach toutes les 60 secondes
            check_trailing_and_stop_loss()

            # 2. Rééquilibrage quotidien après clôture de la bougie journalière UTC (dès 00h05 UTC)
            if now_utc.date() != last_rebalance_date and (now_utc.hour > 0 or now_utc.minute >= 5):
                print(f"[{now_utc.isoformat()}] Lancement du rééquilibrage quotidien...")
                run_trading_bot()
                last_rebalance_date = now_utc.date()

        except Exception as e:
            err = f"⚠️ *Erreur boucle 24/7 :* `{e}`"
            print(err)
            send_telegram(err, tg_token, tg_chat_id)

        time.sleep(60)


if __name__ == "__main__":
    run_bot_forever()
