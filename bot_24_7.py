import os
import csv
import json
import time
import datetime
import urllib.request
import urllib.parse
import ta
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce, OrderStatus
from alpaca.data.historical import CryptoHistoricalDataClient
from alpaca.data.requests import CryptoBarsRequest, CryptoLatestQuoteRequest
from alpaca.data.timeframe import TimeFrame

from env_intraday import IntradayTradingEnv, FEATURE_COLS_INTRADAY
from train_intraday import IntradayTemporalCNN, prepare_intraday_features

load_dotenv()
api_key = os.getenv("ALPACA_API_KEY")
secret_key = os.getenv("ALPACA_SECRET_KEY")
tg_token = os.getenv("TELEGRAM_TOKEN")
tg_chat_id = os.getenv("TELEGRAM_CHAT_ID")

INITIAL_CAPITAL = 100000.0
MAX_INITIAL_LOSS = -0.08   # Stop-Loss fixe à -8%
TRAILING_DRAWDOWN = -0.07  # Trailing Stop à -7% depuis le sommet
HIGHS_FILE = "trailing_highs.json"
LOG_FILE = "trades_log_intraday.csv"

PORTFOLIO_WEIGHTS = {
    "BTC":  {"order": "BTC/USD",  "pos": "BTCUSD",  "weight": 0.32},
    "ETH":  {"order": "ETH/USD",  "pos": "ETHUSD",  "weight": 0.26},
    "SOL":  {"order": "SOL/USD",  "pos": "SOLUSD",  "weight": 0.14},
    "AVAX": {"order": "AVAX/USD", "pos": "AVAXUSD", "weight": 0.10},
    "LINK": {"order": "LINK/USD", "pos": "LINKUSD", "weight": 0.10},
    "DOGE": {"order": "DOGE/USD", "pos": "DOGEUSD", "weight": 0.06},
}

ACTION_MAP = {0: 0.0, 1: 0.25, 2: 0.50, 3: 0.75, 4: 1.0}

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

def append_trade_log(row_dict):
    file_exists = os.path.exists(LOG_FILE)
    fieldnames = ["date", "asset", "action", "amount_usd", "target_pct", "equity"]
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row_dict)

def execute_smart_order(trading_client, data_client, symbol_order, side, usd_amount):
    try:
        quote = data_client.get_crypto_latest_quote(
            CryptoLatestQuoteRequest(symbol_or_symbols=symbol_order)
        )[symbol_order]
        bid, ask = float(quote.bid_price), float(quote.ask_price)
        mid = (bid + ask) / 2.0
        limit_price = round(mid + (ask - mid) * 0.35, 4) if side == OrderSide.BUY else round(mid - (mid - bid) * 0.35, 4)

        qty = round(usd_amount / limit_price, 6)
        if qty <= 0 or limit_price <= 0:
            raise ValueError("Paramètres limite invalides")

        submitted = trading_client.submit_order(LimitOrderRequest(
            symbol=symbol_order, qty=qty, side=side, limit_price=limit_price, time_in_force=TimeInForce.GTC
        ))
        time.sleep(15)

        order_state = trading_client.get_order_by_id(submitted.id)
        if order_state.status == OrderStatus.FILLED:
            return f"Limit @ {limit_price}$"

        filled_qty = float(order_state.filled_qty or 0.0)
        trading_client.cancel_order_by_id(submitted.id)
        time.sleep(1)

        remaining_usd = round(usd_amount - (filled_qty * limit_price), 2)
        if remaining_usd >= 10.0:
            trading_client.submit_order(MarketOrderRequest(
                symbol=symbol_order, notional=remaining_usd, side=side, time_in_force=TimeInForce.GTC
            ))
            return "Limit + Marché"
        return "Limit partiel"
    except Exception:
        trading_client.submit_order(MarketOrderRequest(
            symbol=symbol_order, notional=round(usd_amount, 2), side=side, time_in_force=TimeInForce.GTC
        ))
        return "Marché"

def check_realtime_guards(trading_client, highs):
    """Vérification rapide toutes les 5 secondes (Trailing Stop & Stop-Loss)."""
    positions = trading_client.get_all_positions()
    open_symbols = set()
    alertes = []

    for pos in positions:
        sym = pos.symbol
        open_symbols.add(sym)
        curr = float(pos.current_price)
        entry = float(pos.avg_entry_price)
        plpc = float(pos.unrealized_plpc)
        pl_usd = float(pos.unrealized_pl)

        peak = max(highs.get(sym, entry), curr, entry)
        highs[sym] = peak
        dd_peak = (curr - peak) / peak

        if dd_peak <= TRAILING_DRAWDOWN:
            trading_client.close_position(sym)
            highs.pop(sym, None)
            alertes.append(f"📉 *{sym}* coupé par *Trailing Stop* (`{dd_peak*100:.2f}%` sous pic `{peak:,.2f}$` | `{pl_usd:+,.2f}$`)")
        elif plpc <= MAX_INITIAL_LOSS:
            trading_client.close_position(sym)
            highs.pop(sym, None)
            alertes.append(f"🛑 *{sym}* coupé par *Stop-Loss* (`{plpc*100:.2f}%` | `{pl_usd:+,.2f}$`)")

    for sym in list(highs.keys()):
        if sym not in open_symbols:
            highs.pop(sym, None)

    save_highs(highs)
    if alertes:
        send_telegram("⚠️ *GARDE-FOU TEMPS RÉEL DÉCLENCHÉ*\n" + "\n".join(alertes))

def run_bot_forever():
    trading_client = TradingClient(api_key, secret_key, paper=True)
    data_client = CryptoHistoricalDataClient(api_key, secret_key)

    print("⏳ Chargement des 6 modèles Intraday en mémoire...")
    models = {}
    vec_norms = {}
    dummy_df = pd.DataFrame(np.zeros((100, len(FEATURE_COLS_INTRADAY) + 1)), columns=FEATURE_COLS_INTRADAY + ['Close'])

    for code in PORTFOLIO_WEIGHTS:
        raw_env = DummyVecEnv([lambda: IntradayTradingEnv(dummy_df, window_size=60)])
        vn = VecNormalize.load(f"vec_norm_intraday_{code}.pkl", raw_env)
        vn.training = False
        vn.norm_reward = False
        vec_norms[code] = vn
        models[code] = PPO.load(f"./modele_intraday_{code}/best_model")

    send_telegram("🚀 *Robot Intraday 24h/24 (6 Cryptos)* démarré et opérationnel !")
    last_ai_minute = -1
    last_daily_report_day = -1

    while True:
        try:
            now = datetime.datetime.now()
            highs = load_highs()

            # 1. Garde-fou temps réel toutes les 5 secondes
            check_realtime_guards(trading_client, highs)

            # 2. Décision IA toutes les minutes (à chaque nouvelle minute)
            if now.minute != last_ai_minute:
                last_ai_minute = now.minute
                account = trading_client.get_account()
                equity = float(account.equity)
                positions_map = {p.symbol: p for p in trading_client.get_all_positions()}

                end_dt = datetime.datetime.now(datetime.timezone.utc)
                start_dt = end_dt - datetime.timedelta(minutes=180)
                symbols_list = [cfg["order"] for cfg in PORTFOLIO_WEIGHTS.values()]

                bars_all = data_client.get_crypto_bars(CryptoBarsRequest(
                    symbol_or_symbols=symbols_list, timeframe=TimeFrame.Minute, start=start_dt, end=end_dt
                )).df

                trade_alerts = []
                for code, cfg in PORTFOLIO_WEIGHTS.items():
                    df_sym = bars_all.xs(cfg["order"], level=0) if isinstance(bars_all.index, pd.MultiIndex) else bars_all
                    df_feat = prepare_intraday_features(df_sym)
                    if len(df_feat) < 60:
                        continue

                    pos = positions_map.get(cfg["pos"])
                    pos_val = float(pos.market_value) if pos else 0.0
                    pos_qty = float(pos.qty) if pos else 0.0
                    unrealized_pnl = float(pos.unrealized_plpc) if pos else 0.0
                    curr_price = float(df_feat['Close'].iloc[-1])

                    pocket_budget = equity * cfg["weight"]
                    exposure = min(pos_val / (pocket_budget + 1e-8), 1.0)

                    market_window = df_feat[FEATURE_COLS_INTRADAY].values[-60:].astype(np.float32)
                    port_state = np.full((60, 2), [exposure, unrealized_pnl], dtype=np.float32)
                    raw_obs = np.expand_dims(np.hstack([market_window, port_state]), axis=0)
                    norm_obs = vec_norms[code].normalize_obs(raw_obs)

                    action, _ = models[code].predict(norm_obs, deterministic=True)
                    target_ratio = ACTION_MAP[int(action[0])]
                    target_val = pocket_budget * target_ratio
                    diff_usd = target_val - pos_val

                    # Filtre anti-surtrading : seuil de 12% de la poche
                    if abs(diff_usd) >= pocket_budget * 0.12:
                        if diff_usd > 0:
                            cash_avail = float(trading_client.get_account().cash)
                            buy_usd = round(min(diff_usd, cash_avail * 0.98),
