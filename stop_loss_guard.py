"""Surveillance Coupe-Circuit Anti-Krach Éclair 24h/24 (Actions US, ETFs ET Crypto).

- Actions & ETFs US : Stop-Loss Krach -15% sous entrée / Trailing Anti-Krach -18% sous sommet
  (exécuté uniquement pendant les horaires d'ouverture US ; l'ETF refuge SHY n'est jamais stoppé).
- Crypto (BTC/ETH/SOL) : Stop-Loss Krach -18% sous entrée / Trailing Anti-Krach -22% sous sommet (24h/24).
- Cooldown automatique de 72h après déclenchement.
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
from multi_asset_engine import SAFE_CASH, alpaca_pos_to_yf, is_crypto_yf, yf_to_alpaca_order

load_dotenv()
api_key = os.getenv("ALPACA_API_KEY")
secret_key = os.getenv("ALPACA_SECRET_KEY")
tg_token = os.getenv("TELEGRAM_TOKEN")
tg_chat_id = os.getenv("TELEGRAM_CHAT_ID")

EQUITY_HARD_SL = -0.15
EQUITY_TRAILING_DD = -0.18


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

    us_market_open = bool(trading_client.get_clock().is_open)
    open_symbols = set()
    alertes = []

    for pos in positions:
        symbol = pos.symbol
        open_symbols.add(symbol)
        if symbol == SAFE_CASH:
            continue

        yf_sym = alpaca_pos_to_yf(symbol)
        is_crypto = is_crypto_yf(yf_sym)

        # Les Actions/ETFs US ne peuvent être liquidés que pendant l'ouverture du marché US
        if not is_crypto and not us_market_open:
            continue

        current_price = float(pos.current_price)
        entry_price = float(pos.avg_entry_price)
        plpc = float(pos.unrealized_plpc)
        pl_usd = float(pos.unrealized_pl)

        peak_price = max(peaks.get(symbol, entry_price), current_price, entry_price)
        peaks[symbol] = peak_price
        drawdown_from_peak = (current_price - peak_price) / peak_price

        hard_sl = FLASH_CRASH_HARD_SL if is_crypto else EQUITY_HARD_SL
        trail_dd = FLASH_CRASH_DRAWDOWN if is_crypto else EQUITY_TRAILING_DD

        if plpc <= hard_sl:
            cancel_open_orders_for_symbol(trading_client, yf_to_alpaca_order(yf_sym), symbol)
            trading_client.close_position(symbol)
            activate_cooldown(state, symbol, hours=COOLDOWN_HOURS)
            alertes.append(
                f"🛑 *{symbol}* fermé par *Stop-Loss Krach* (`{plpc*100:.2f}%` | PnL: `{pl_usd:+,.2f}$`)\n"
                f"   ↳ Cooldown activé pour `{COOLDOWN_HOURS}h`."
            )
        elif drawdown_from_peak <= trail_dd:
            cancel_open_orders_for_symbol(trading_client, yf_to_alpaca_order(yf_sym), symbol)
            trading_client.close_position(symbol)
            activate_cooldown(state, symbol, hours=COOLDOWN_HOURS)
            alertes.append(
                f"📉 *{symbol}* fermé par *Trailing Anti-Krach* (`{drawdown_from_peak*100:.2f}%` sous pic `{peak_price:,.2f}$` | PnL: `{pl_usd:+,.2f}$`)\n"
                f"   ↳ Cooldown activé pour `{COOLDOWN_HOURS}h`."
            )

    for sym in list(peaks.keys()):
        if sym not in open_symbols:
            peaks.pop(sym, None)

    save_state(state)

    if alertes:
        msg = "⚠️ *COUPE-CIRCUIT ANTI-KRACH DÉCLENCHÉ*\n" + "\n".join(alertes)
        print(msg, flush=True)
        send_telegram(msg, tg_token, tg_chat_id)


if __name__ == "__main__":
    try:
        check_trailing_and_stop_loss()
    except Exception as e:
        send_telegram(f"🚨 *Erreur surveillance Anti-Krach :*\n`{str(e)}`", tg_token, tg_chat_id)
        raise
