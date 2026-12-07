"""Daemon 24h/24 pour VM Google Cloud (Stratégie Quant Trend-Following + Volatility Targeting).

Fonctionnement continu 24h/24 et 7j/7 :
- Toutes les 60 secondes : vérifie le coupe-circuit anti-krach éclair (-18% entrée / -22% pic + Cooldown 72h).
- Une fois par jour à 00h05 UTC (ou immédiatement au premier lancement si non fait aujourd'hui) :
  calcule les signaux sur bougies journalières UTC clôturées, nettoie d'éventuelles positions orphelines,
  rééquilibre le portefeuille (BTC / ETH / SOL / Cash) et envoie le rapport Telegram.
"""
import os
import time
import datetime
from dotenv import load_dotenv

from bot_live_multi import run_trading_bot
from stop_loss_guard import check_trailing_and_stop_loss
from strategy_core import load_state, send_telegram

load_dotenv()
tg_token = os.getenv("TELEGRAM_TOKEN")
tg_chat_id = os.getenv("TELEGRAM_CHAT_ID")


def run_bot_forever() -> None:
    print("🚀 Démarrage du Daemon 24/7 Google Cloud (Trend + Vol Target)...", flush=True)
    send_telegram(
        "🚀 *Robot 24/7 Google Cloud (Trend + Vol Target)* démarré et actif !\n"
        "• Surveillance anti-krach : *toutes les 60s*\n"
        "• Rééquilibrage clôture UTC : *00h05 UTC*",
        tg_token,
        tg_chat_id,
    )

    while True:
        try:
            now_utc = datetime.datetime.now(datetime.timezone.utc)
            today_str = now_utc.strftime("%Y-%m-%d")
            state = load_state()

            # 1. Rééquilibrage quotidien après clôture de la bougie journalière UTC (00h05 UTC)
            # Au tout premier lancement, s'exécute immédiatement si aucun rééquilibrage n'a eu lieu aujourd'hui.
            if state.get("last_rebalance_date") != today_str and (now_utc.hour > 0 or now_utc.minute >= 5):
                print(f"[{now_utc.isoformat()}] Lancement du rééquilibrage quotidien...", flush=True)
                run_trading_bot()
            else:
                # 2. Surveillance coupe-circuit anti-krach toutes les 60 secondes
                check_trailing_and_stop_loss()

        except Exception as e:
            err = f"⚠️ *Erreur boucle 24/7 Google Cloud :* `{e}`"
            print(err, flush=True)
            send_telegram(err, tg_token, tg_chat_id)

        time.sleep(60)


if __name__ == "__main__":
    run_bot_forever()
