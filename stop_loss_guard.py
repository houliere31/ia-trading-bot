import os
import urllib.request
import urllib.parse
from dotenv import load_dotenv
from alpaca.trading.client import TradingClient

load_dotenv()
api_key = os.getenv("ALPACA_API_KEY")
secret_key = os.getenv("ALPACA_SECRET_KEY")
tg_token = os.getenv("TELEGRAM_TOKEN")
tg_chat_id = os.getenv("TELEGRAM_CHAT_ID")

MAX_LOSS_PCT = -0.08  # Coupe-circuit à -8 % de perte latente par actif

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

def check_stop_loss():
    trading_client = TradingClient(api_key, secret_key, paper=True)
    positions = trading_client.get_all_positions()

    if not positions:
        print("Aucune position ouverte à surveiller.")
        return

    alertes = []
    for pos in positions:
        symbol = pos.symbol
        plpc = float(pos.unrealized_plpc)
        pl_usd = float(pos.unrealized_pl)
        print(f"{symbol} : variation latente = {plpc*100:+.2f}% ({pl_usd:+,.2f} $)")

        if plpc <= MAX_LOSS_PCT:
            trading_client.close_position(symbol)
            alertes.append(f"🛑 *{symbol}* fermé en urgence à `{plpc*100:.2f}%` (`{pl_usd:+,.2f} $`)")

    if alertes:
        msg = "⚠️ *COUPE-CIRCUIT STOP-LOSS DÉCLENCHÉ*\n" + "\n".join(alertes)
        print(msg)
        send_telegram(msg)

if __name__ == "__main__":
    try:
        check_stop_loss()
    except Exception as e:
        send_telegram(f"🚨 *Erreur surveillance Stop-Loss :*\n`{str(e)}`")
        raise
