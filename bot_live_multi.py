import os
import datetime
import yfinance as yf
import ta
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce

from env_trading import UltraTradingEnv, FEATURE_COLS
from train_multi import TemporalCNN

load_dotenv()
api_key = os.getenv("ALPACA_API_KEY")
secret_key = os.getenv("ALPACA_SECRET_KEY")
trading_client = TradingClient(api_key, secret_key, paper=True)

# Allocation maximale par actif (Total = 98% pour garder 2% de marge frais/spread)
PORTFOLIO_WEIGHTS = {
    "BTC": {"yf": "BTC-USD", "alpaca_order": "BTC/USD", "alpaca_pos": "BTCUSD", "weight": 0.40},
    "ETH": {"yf": "ETH-USD", "alpaca_order": "ETH/USD", "alpaca_pos": "ETHUSD", "weight": 0.35},
    "SOL": {"yf": "SOL-USD", "alpaca_order": "SOL/USD", "alpaca_pos": "SOLUSD", "weight": 0.23}
}

print("Téléchargement des données macroéconomiques en direct...")
end_date = datetime.date.today() + datetime.timedelta(days=1)
start_date = end_date - datetime.timedelta(days=320)

raw_macro = yf.download(["SPY", "DX-Y.NYB", "GC=F"], start=start_date, end=end_date, interval="1d", progress=False)['Close']
raw_macro = raw_macro.ffill()

account = trading_client.get_account()
equity = float(account.equity)

print("\n=======================================================")
print(f"GESTIONNAIRE MULTI-ACTIFS ALPACA | Capital total : {equity:,.2f} $")
print("=======================================================")

for code, cfg in PORTFOLIO_WEIGHTS.items():
    df_raw = yf.download(cfg["yf"], start=start_date, end=end_date, interval="1d", progress=False)
    if hasattr(df_raw.columns, "levels"):
        df_raw.columns = df_raw.columns.get_level_values(0)

    df = df_raw[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
    df['Log_Ret'] = np.log(df['Close'] / df['Close'].shift(1))
    df['High_Low_Pct'] = (df['High'] - df['Low']) / df['Close']
    df['Close_Open_Pct'] = (df['Close'] - df['Open']) / df['Open']
    df['RSI_7'] = ta.momentum.RSIIndicator(df['Close'], window=7).rsi() / 100.0
    df['RSI_14'] = ta.momentum.RSIIndicator(df['Close'], window=14).rsi() / 100.0
    df['Stoch_K'] = ta.momentum.StochasticOscillator(df['High'], df['Low'], df['Close']).stoch() / 100.0
    df['ROC_10'] = ta.momentum.ROCIndicator(df['Close'], window=10).roc() / 100.0

    for w in [9, 21, 50, 200]:
        ema = ta.trend.EMAIndicator(df['Close'], window=w).ema_indicator()
        df[f'EMA_{w}_dist'] = (df['Close'] - ema) / ema

    macd = ta.trend.MACD(df['Close'])
    df['MACD_norm'] = macd.macd_diff() / df['Close']
    bb = ta.volatility.BollingerBands(df['Close'], window=20, window_dev=2)
    df['BB_pos'] = (df['Close'] - bb.bollinger_lband()) / (bb.bollinger_hband() - bb.bollinger_lband() + 1e-8)
    df['ATR_pct'] = ta.volatility.AverageTrueRange(df['High'], df['Low'], df['Close'], window=14).average_true_range() / df['Close']
    df['Vol_z'] = (df['Volume'] - df['Volume'].rolling(20).mean()) / (df['Volume'].rolling(20).std() + 1e-8)

    df['SPY_ret'] = raw_macro['SPY'].reindex(df.index).ffill().pct_change()
    df['DXY_ret'] = raw_macro['DX-Y.NYB'].reindex(df.index).ffill().pct_change()
    df['GOLD_ret'] = raw_macro['GC=F'].reindex(df.index).ffill().pct_change()

    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    recent_df = df.iloc[-35:].reset_index()

    # Position actuelle sur Alpaca pour cet actif
    pos_qty = 0.0
    pos_val = 0.0
    try:
        pos = trading_client.get_open_position(cfg["alpaca_pos"])
        pos_qty = float(pos.qty)
        pos_val = float(pos.market_value)
    except Exception:
        pass

    pocket_budget = equity * cfg["weight"]
    local_exposure = min(pos_val / (pocket_budget + 1e-8), 1.0)

    # Prédiction du cerveau dédié
    raw_env = DummyVecEnv([lambda: UltraTradingEnv(recent_df, window_size=30)])
    env_live = VecNormalize.load(f"vec_normalize_{code}.pkl", raw_env)
    env_live.training = False
    env_live.norm_reward = False

    model = PPO.load(f"./modele_multi_{code}/best_model")

    market_window = recent_df[FEATURE_COLS].values[-30:].astype(np.float32)
    portfolio_state = np.full((30, 2), [local_exposure, 0.0], dtype=np.float32)
    raw_obs = np.expand_dims(np.hstack([market_window, portfolio_state]), axis=0)
    norm_obs = env_live.normalize_obs(raw_obs)

    action, _ = model.predict(norm_obs, deterministic=True)
    decision = int(action[0])
    target_ratio = {0: 0.0, 1: 0.50, 2: 1.0}[decision]
    target_val = pocket_budget * target_ratio
    diff_usd = target_val - pos_val

    print(f"\n[{code}] Budget max : {pocket_budget:,.2f} $ | Actuel : {pos_val:,.2f} $ | Signal : {target_ratio*100:.0f}%")

    if abs(diff_usd) < pocket_budget * 0.08:
        print(f" -> Aucun ordre (écart faible).")
    elif diff_usd > 0:
        cash_avail = float(trading_client.get_account().cash)
        buy_usd = round(min(diff_usd, cash_avail * 0.98), 2)
        if buy_usd >= 10.0:
            order = MarketOrderRequest(
                symbol=cfg["alpaca_order"],
                notional=buy_usd,
                side=OrderSide.BUY,
                time_in_force=TimeInForce.GTC
            )
            trading_client.submit_order(order)
            print(f" -> ORDRE ENVOYÉ : ACHAT de {buy_usd:,.2f} $ de {cfg['alpaca_order']} !")
    else:
        if target_ratio == 0.0 and pos_qty > 0:
            trading_client.close_position(cfg["alpaca_pos"])
            print(f" -> ORDRE ENVOYÉ : VENTE TOTALE de {cfg['alpaca_pos']} (passage Cash) !")
        else:
            sell_usd = round(abs(diff_usd), 2)
            if sell_usd >= 10.0:
                order = MarketOrderRequest(
                    symbol=cfg["alpaca_order"],
                    notional=sell_usd,
                    side=OrderSide.SELL,
                    time_in_force=TimeInForce.GTC
                )
                trading_client.submit_order(order)
                print(f" -> ORDRE ENVOYÉ : VENTE de {sell_usd:,.2f} $ de {cfg['alpaca_order']} !")

print("\n=======================================================\n")