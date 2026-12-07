"""Surveillance Coupe-Circuit Anti-Krach Éclair (Exécution toutes les 2h via GitHub Actions).

Corrections majeures :
1. Fin du whipsaw destructeur à -7% : en crypto, une respiration intraday de 7-10% est normale.
   La sortie normale est gérée proprement chaque jour par le signal de tendance + volatilité.
   Ce garde-fou n'intervient qu'en cas de vrai krach éclair (-18% sous l'entrée ou -22% sous le sommet).
2. Les deux seuils sont désormais cohérents et utiles :
   - Stop-Loss initial à -18% protège dès l'entrée en position.
   - Trailing Crash Stop à -22% protège les gains acquis après une forte hausse.
3. Activation automatique d'un Cooldown de 72h après déclenchement pour interdire au robot
   quotidien de racheter immédiatement dans la chute.
4. Annulation préalable des ordres ouverts avant `close_position` (évite l'erreur Alpaca de titres bloqués).
"""
import os
from dotenv import load_dotenv
from alpaca.trading.client import TradingClient

from strategy_core import (
    FLASH_CRASH_DRAWDOWN,
    FLASH_CRASH_HARD_SL,
    COOLDOWN_HOURS,
    load_state,
    save_state,
    activate_cooldown,
    cancel_open_orders_for_symbol,
    send_telegram,
)

load_dotenv()
api_key = os.getenv("ALPACA_API_KEY")
secret_key = os.getenv("ALPACA_SECRET_KEY")
tg_token = os.getenv("TELEGRAM_TOKEN")
tg_chat_id = os.getenv("TELEGRAM_CHAT_ID")


def check_trailing_and_stop_loss() -> None:
    if not api_key or not secret_key:
        raise RuntimeError("Clés ALPACA_API_KEY / ALPACA_SECRET_KEY manquantes.")

    trading_client = TradingClient(api_key, secret_key, paper=True)
    positions = trading_client.get_all_positions()
    state = load_state()
    peaks = state.setdefault("peaks", {})

    if not positions:
        if peaks:
            state["peaks"] = {}
            save_state(state)
        print("Aucune position ouverte à surveiller.")
        return

    open_symbols = set()
    alertes = []

    for pos in positions:
        symbol = pos.symbol
        open_symbols.add(symbol)
        current_price = float(pos.current_price)
        entry_price = float(pos.avg_entry_price)
        plpc = float(pos.unrealized_plpc)
        pl_usd = float(pos.unrealized_pl)

        peak_price = max(peaks.get(symbol, entry_price), current_price, entry_price)
        peaks[symbol] = peak_price

        drawdown_from_peak = (current_price - peak_price) / peak_price
        print(
            f"{symbol} | Prix: {current_price:.4f}$ | Entrée: {entry_price:.4f}$ | "
            f"Pic: {peak_price:.4f}$ | Recul pic: {drawdown_from_peak*100:+.2f}% | PnL: {plpc*100:+.2f}%"
        )

        if plpc <= FLASH_CRASH_HARD_SL:
            cancel_open_orders_for_symbol(trading_client, symbol, symbol)
            trading_client.close_position(symbol)
            activate_cooldown(state, symbol, hours=COOLDOWN_HOURS)
            alertes.append(
                f"🛑 *{symbol}* fermé par *Stop-Loss Krach* (`{plpc*100:.2f}%` | PnL: `{pl_usd:+,.2f}$`)\n"
                f"   ↳ Cooldown activé pour `{COOLDOWN_HOURS}h`."
            )
        elif drawdown_from_peak <= FLASH_CRASH_DRAWDOWN:
            cancel_open_orders_for_symbol(trading_client, symbol, symbol)
            trading_client.close_position(symbol)
            activate_cooldown(state, symbol, hours=COOLDOWN_HOURS)
            alertes.append(
                f"📉 *{symbol}* fermé par *Trailing Anti-Krach* (`{drawdown_from_peak*100:.2f}%` sous pic `{peak_price:,.2f}$` | PnL: `{pl_usd:+,.2f}$`)\n"
                f"   ↳ Cooldown activé pour `{COOLDOWN_HOURS}h`."
            )

    # Nettoyer les pics des symboles qui ne sont plus en portefeuille (en conservant les cooldowns actifs !)
    for sym in list(peaks.keys()):
        if sym not in open_symbols:
            peaks.pop(sym, None)

    save_state(state)

    if alertes:
        msg = "⚠️ *COUPE-CIRCUIT ANTI-KRACH DÉCLENCHÉ*\n" + "\n".join(alertes)
        print(msg)
        send_telegram(msg, tg_token, tg_chat_id)


if __name__ == "__main__":
    try:
        check_trailing_and_stop_loss()
    except Exception as e:
        send_telegram(f"🚨 *Erreur surveillance Anti-Krach :*\n`{str(e)}`", tg_token, tg_chat_id)
        raise
