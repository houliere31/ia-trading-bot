import os
import json
import urllib.request
import urllib.parse
from dotenv import load_dotenv
from alpaca.trading.client import TradingClient

load_dotenv()
api_key = os.getenv("ALPACA_API_KEY")
secret_key = os.getenv("ALPACA_SECRET_KEY")
tg_token = os.getenv("TELEGRAM_TOKEN")
tg_chat_id = os.getenv("TELEGRAM_CHAT_ID")

MAX_INITIAL_LOSS = -0.08   # Stop-Loss fixe à -8 % depuis l'entrée
TRAILING_DRAWDOWN = -0.07  # Trailing Stop à -7 % depuis le sommet atteint
HIGHS_FILE = "trailing_highs.json"

def send_telegram(message):
    if not tg_token or not tg_chat_id:
        return
    url = f"https://api.telegram.org/bot{tg_token}/sendMessage"
    data = urllib.parse.urlencode({
        "chat_id": tg_chat_id,
        "text": message,
        "parse_mode": "Markdown"
    }).encode("utf-8")
    try:
        urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=10)
    except Exception as e:
        print(f"Erreur Telegram : {e}")

def load_highs():
    if os.path.exists(HIGHS_FILE):
        try:
            with open(HIGHS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}

def save_highs(highs):
    with open(HIGHS_FILE, "w", encoding="utf-8") as f:
        json.dump(highs, f, indent=2)

def check_trailing_and_stop_loss():
    trading_client = TradingClient(api_key, secret_key, paper=True)
    positions = trading_client.get_all_positions()
    highs = load_highs()

    if not positions:
        if highs:
            save_highs({})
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

        # Mise à jour du sommet historique de la position
        peak_price = max(highs.get(symbol, entry_price), current_price, entry_price)
        highs[symbol] = peak_price

        drawdown_from_peak = (current_price - peak_price) / peak_price
        print(f"{symbol} | Prix: {current_price:.2f}$ | Pic: {peak_price:.2f}$ | Recul pic: {drawdown_from_peak*100:+.2f}% | PnL: {plpc*100:+.2f}%")

        if drawdown_from_peak <= TRAILING_DRAWDOWN:
            trading_client.close_position(symbol)
            highs.pop(symbol, None)
            alertes.append(f"📉 *{symbol}* fermé par *Trailing Stop* (`{drawdown_from_peak*100:.2f}%` sous son pic de `{peak_price:,.2f}$` | PnL: `{pl_usd:+,.2f}$`)")
        elif plpc <= MAX_INITIAL_LOSS:
            trading_client.close_position(symbol)
            highs.pop(symbol, None)
            alertes.append(f"🛑 *{symbol}* fermé par *Stop-Loss* (`{plpc*100:.2f}%` | PnL: `{pl_usd:+,.2f}$`)")

    # Nettoyer les symboles qui ne sont plus en portefeuille
    for sym in list(highs.keys()):
        if sym not in open_symbols:
            highs.pop(sym, None)

    save_highs(highs)

    if alertes:
        msg = "⚠️ *ALERTE PROTECTION TRAILING / STOP-LOSS*\n" + "\n".join(alertes)
        print(msg)
        send_telegram(msg)

if __name__ == "__main__":
    try:
        check_trailing_and_stop_loss()
    except Exception as e:
        send_telegram(f"🚨 *Erreur surveillance Trailing Stop :*\n`{str(e)}`")
        raise
