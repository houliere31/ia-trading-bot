"""Écouteur de commandes Telegram interactives (long-polling léger en arrière-plan).

Commandes supportées (sécurisées uniquement sur TELEGRAM_CHAT_ID) :
- /bilan  : Envoie instantanément le bilan complet en direct (Capital, Cash, Poche Crypto 4h, Poche Actions US)
- /statut : Affiche l'état du robot, la date du dernier rééquilibrage et les cooldowns actifs
"""
import os
import json
import time
import threading
import datetime
import urllib.request
import urllib.parse

from strategy_core import load_state, send_telegram
from bot_live_multi import send_daily_portfolio_summary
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
    """Enregistre le menu /bilan et /statut dans l'interface Telegram."""
    try:
        commands = [
            {"command": "bilan", "description": "Bilan complet du portefeuille en direct"},
            {"command": "statut", "description": "Etat du robot 24/7 et prochains creneaux"},
        ]
        _tg_api(tg_token, "setMyCommands", {"commands": json.dumps(commands)}, timeout=10)
    except Exception as e:
        print(f"Info setMyCommands Telegram : {e}", flush=True)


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
        "💡 Tape `/bilan` à tout moment pour voir tes positions."
    )
    send_telegram(msg, tg_token, tg_chat_id)


def _poll_loop(tg_token: str, tg_chat_id: str) -> None:
    _register_bot_commands(tg_token)
    offset = None

    # Purger les anciens messages reçus avant le démarrage du service
    try:
        init = _tg_api(tg_token, "getUpdates", {"timeout": 0}, timeout=10)
        updates = init.get("result", [])
        if updates:
            offset = updates[-1]["update_id"] + 1
    except Exception as e:
        print(f"Info init getUpdates Telegram : {e}", flush=True)

    print("👂 Écouteur Telegram actif (/bilan, /statut)...", flush=True)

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

                # Sécurité : ignorer tout message qui ne vient pas de ton propre chat_id
                if chat_id != str(tg_chat_id) or not text.startswith("/"):
                    continue

                cmd = text.split()[0].split("@")[0].lower()
                print(f"📩 Commande Telegram reçue : {cmd}", flush=True)

                if cmd == "/bilan":
                    send_daily_portfolio_summary(update_daily_marker=False)
                elif cmd in ("/statut", "/status"):
                    _send_status(tg_token, tg_chat_id)

        except Exception as e:
            print(f"Avertissement écouteur Telegram : {e}", flush=True)
            time.sleep(5)


def start_telegram_listener(tg_token: str | None, tg_chat_id: str | None) -> threading.Thread | None:
    """Lance l'écouteur de commandes Telegram dans un thread daemon non-bloquant."""
    if not tg_token or not tg_chat_id:
        return None
    t = threading.Thread(target=_poll_loop, args=(tg_token, str(tg_chat_id)), daemon=True)
    t.start()
    return t
