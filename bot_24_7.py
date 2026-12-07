"""Daemon 24h/24 pour VM Google Cloud — Moteur Multi-Actifs Global (39 actifs Alpaca).

Fonctionnement continu 24h/24 et 7j/7 :
- Toutes les 60 secondes : surveille toutes les positions ouvertes (Actions US, ETFs & Crypto)
  pour le coupe-circuit anti-krach éclair (-15%/-18% Actions/ETFs, -18%/-22% Crypto + Cooldown 72h).
- Tous les 14 jours (~10 jours ouvrés) dès l'ouverture de Wall Street (ou immédiatement au premier lancement) :
  scanne les 38 actifs (15 ETFs + 20 Actions US + 3 Cryptos) + SHY (T-Bills refuge),
  sélectionne le Top 8 en tendance haussière et rééquilibre le portefeuille avec 0$ de commission sur Actions/ETFs.
- Une fois par jour après la clôture de Wall Street (21h15 UTC) : envoie un bilan propre sur Telegram.
"""
import os
import time
import datetime
from dotenv import load_dotenv

from bot_live_multi import run_trading_bot, send_daily_portfolio_summary
from stop_loss_guard import check_trailing_and_stop_loss
from multi_asset_engine import REBALANCE_INTERVAL_DAYS
from strategy_core import load_state, send_telegram

load_dotenv()
tg_token = os.getenv("TELEGRAM_TOKEN")
tg_chat_id = os.getenv("TELEGRAM_CHAT_ID")


def _days_since(date_str: str, today_date: datetime.date) -> int:
    if not date_str:
        return 9999
    try:
        d = datetime.date.fromisoformat(date_str[:10])
        return (today_date - d).days
    except Exception:
        return 9999


def run_bot_forever() -> None:
    print("🚀 Démarrage du Daemon 24/7 Multi-Actifs Global (39 actifs Alpaca)...", flush=True)
    send_telegram(
        "🚀 *Robot 24/7 Google Cloud — Moteur Multi-Actifs Global (39 actifs)* actif !\n"
        "• Univers : *15 ETFs + 20 Actions US + 3 Cryptos + SHY (T-Bills refuge)*\n"
        "• Sélection : *Top 8 Momentum ajusté du risque* (rééquilibrage tous les 10j ouvrés)\n"
        "• Surveillance prix anti-krach : *toutes les 60 secondes*",
        tg_token,
        tg_chat_id,
    )
    rebalance_attempted_today = ""

    while True:
        try:
            now_utc = datetime.datetime.now(datetime.timezone.utc)
            today_date = now_utc.date()
            today_str = today_date.isoformat()
            state = load_state()

            days_elapsed = _days_since(state.get("last_multi_rebalance_date", ""), today_date)

            # 1. Rééquilibrage Multi-Actifs tous les 14 jours (~10j ouvrés) pendant l'ouverture de Wall Street
            # (et immédiatement aujourd'hui dès le 1er lancement si Wall Street est ouvert !)
            if days_elapsed >= REBALANCE_INTERVAL_DAYS and rebalance_attempted_today != today_str:
                # Évite les 15 premières minutes de volatilité d'ouverture US (14h30-14h45 UTC)
                if now_utc.hour > 14 or (now_utc.hour == 14 and now_utc.minute >= 45):
                    ran = run_trading_bot(force_telegram=True)
                    if ran:
                        rebalance_attempted_today = today_str
            # 2. Bilan quotidien unique après clôture de Wall Street (21h15 UTC)
            elif (
                state.get("last_daily_report_date") != today_str
                and (now_utc.hour > 21 or (now_utc.hour == 21 and now_utc.minute >= 15))
            ):
                send_daily_portfolio_summary()
            else:
                # 3. Surveillance coupe-circuit anti-krach toutes les 60 secondes
                check_trailing_and_stop_loss()

        except Exception as e:
            err = f"⚠️ *Erreur boucle 24/7 Multi-Actifs :* `{e}`"
            print(err, flush=True)
            send_telegram(err, tg_token, tg_chat_id)

        time.sleep(60)


if __name__ == "__main__":
    run_bot_forever()
