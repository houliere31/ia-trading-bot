import os
import datetime
import numpy as np
import pandas as pd
import ta
import torch
import torch.nn as nn
from dotenv import load_dotenv
from alpaca.data.historical import CryptoHistoricalDataClient
from alpaca.data.requests import CryptoBarsRequest
from alpaca.data.timeframe import TimeFrame
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback

from env_intraday import IntradayTradingEnv, FEATURE_COLS_INTRADAY


class SaveVecNormalizeCallback(BaseCallback):
    """Synchronise vec_norm_intraday_*.pkl avec le checkpoint exact de best_model.zip."""
    def __init__(self, save_path: str, verbose: int = 0):
        super().__init__(verbose)
        self.save_path = save_path

    def _on_step(self) -> bool:
        vec_env = self.model.get_vec_normalize_env()
        if vec_env is not None:
            vec_env.save(self.save_path)
        return True

load_dotenv()
api_key = os.getenv("ALPACA_API_KEY")
secret_key = os.getenv("ALPACA_SECRET_KEY")

class IntradayTemporalCNN(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim: int = 128):
        super().__init__(observation_space, features_dim)
        n_input_channels = observation_space.shape[1]
        self.cnn = nn.Sequential(
            nn.Conv1d(n_input_channels, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten()
        )
        self.linear = nn.Sequential(
            nn.Linear(128, features_dim),
            nn.ReLU()
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        x = observations.permute(0, 2, 1)
        return self.linear(self.cnn(x))

def prepare_intraday_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw[['open', 'high', 'low', 'close', 'volume', 'trade_count']].copy()
    df.columns = ['Open', 'High', 'Low', 'Close', 'Volume', 'Trade_Count']

    df['Log_Ret_1m'] = np.log(df['Close'] / df['Close'].shift(1))
    df['Log_Ret_5m'] = np.log(df['Close'] / df['Close'].shift(5))
    df['Log_Ret_15m'] = np.log(df['Close'] / df['Close'].shift(15))
    df['High_Low_Pct'] = (df['High'] - df['Low']) / df['Close']
    df['Close_Open_Pct'] = (df['Close'] - df['Open']) / df['Open']

    df['RSI_7'] = ta.momentum.RSIIndicator(df['Close'], window=7).rsi() / 100.0
    df['RSI_14'] = ta.momentum.RSIIndicator(df['Close'], window=14).rsi() / 100.0
    df['Stoch_K'] = ta.momentum.StochasticOscillator(df['High'], df['Low'], df['Close'], window=14).stoch() / 100.0
    df['ROC_10'] = ta.momentum.ROCIndicator(df['Close'], window=10).roc() / 100.0

    for w in [9, 21, 50]:
        ema = ta.trend.EMAIndicator(df['Close'], window=w).ema_indicator()
        df[f'EMA_{w}_dist'] = (df['Close'] - ema) / ema

    macd = ta.trend.MACD(df['Close'])
    df['MACD_norm'] = macd.macd_diff() / df['Close']

    bb = ta.volatility.BollingerBands(df['Close'], window=20, window_dev=2)
    df['BB_pos'] = (df['Close'] - bb.bollinger_lband()) / (bb.bollinger_hband() - bb.bollinger_lband() + 1e-8)

    df['ATR_pct'] = ta.volatility.AverageTrueRange(df['High'], df['Low'], df['Close'], window=14).average_true_range() / df['Close']
    df['Vol_z'] = (df['Volume'] - df['Volume'].rolling(30).mean()) / (df['Volume'].rolling(30).std() + 1e-8)
    df['Volatility_15m'] = df['Log_Ret_1m'].rolling(15).std()
    df['Trade_Count_z'] = (df['Trade_Count'] - df['Trade_Count'].rolling(30).mean()) / (df['Trade_Count'].rolling(30).std() + 1e-8)

    df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    return df

def train_all_intraday():
    data_client = CryptoHistoricalDataClient(api_key, secret_key)
    assets = {
        "DOGE": "DOGE/USD"
    }

    end_dt = datetime.datetime.now(datetime.timezone.utc)
    start_dt = end_dt - datetime.timedelta(days=180)

    for code, symbol in assets.items():
        print(f"\n{'='*50}\n📥 Téléchargement des données 1m pour {symbol} (180 jours)...")
        req = CryptoBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=TimeFrame.Minute,
            start=start_dt,
            end=end_dt
        )
        bars = data_client.get_crypto_bars(req).df
        if isinstance(bars.index, pd.MultiIndex):
            bars = bars.xs(symbol, level=0)

        print(f"✅ {len(bars):,} bougies récupérées. Calcul des indicateurs...")
        df_feat = prepare_intraday_features(bars)

        split_idx = int(len(df_feat) * 0.85)
        train_df = df_feat.iloc[:split_idx].copy()
        eval_df = df_feat.iloc[split_idx:].copy()

        train_env = DummyVecEnv([lambda: IntradayTradingEnv(train_df, window_size=60)])
        train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

        eval_env = DummyVecEnv([lambda: IntradayTradingEnv(eval_df, window_size=60)])
        eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0, training=False)
        eval_env.obs_rms = train_env.obs_rms

        os.makedirs(f"./modele_intraday_{code}", exist_ok=True)
        save_vec_cb = SaveVecNormalizeCallback(f"vec_norm_intraday_{code}.pkl")
        eval_callback = EvalCallback(
            eval_env,
            best_model_save_path=f"./modele_intraday_{code}",
            log_path=f"./modele_intraday_{code}",
            eval_freq=25000,
            deterministic=True,
            render=False,
            callback_on_new_best=save_vec_cb,
        )

        policy_kwargs = dict(
            features_extractor_class=IntradayTemporalCNN,
            features_extractor_kwargs=dict(features_dim=128),
        )

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"🚀 Entraînement PPO Intraday {code} sur {device.upper()}...")

        model = PPO(
            "MlpPolicy",
            train_env,
            policy_kwargs=policy_kwargs,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=256,
            n_epochs=10,
            gamma=0.995,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            verbose=1,
            device=device
        )

        model.learn(total_timesteps=300000, callback=eval_callback)
        if not os.path.exists(f"vec_norm_intraday_{code}.pkl"):
            train_env.save(f"vec_norm_intraday_{code}.pkl")
        print(f"🎉 Modèle {code} terminé et sauvegardé dans ./modele_intraday_{code}/best_model.zip !")

if __name__ == "__main__":
    train_all_intraday()