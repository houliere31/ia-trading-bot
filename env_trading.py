import gymnasium as gym
from gymnasium import spaces
import numpy as np

FEATURE_COLS = [
    'Log_Ret', 'High_Low_Pct', 'Close_Open_Pct',
    'RSI_7', 'RSI_14', 'Stoch_K', 'ROC_10',
    'EMA_9_dist', 'EMA_21_dist', 'EMA_50_dist', 'EMA_200_dist',
    'MACD_norm', 'BB_pos', 'ATR_pct', 'Vol_z',
    'SPY_ret', 'DXY_ret', 'GOLD_ret'
]

class UltraTradingEnv(gym.Env):
    def __init__(self, df, window_size=30, fee=0.001, stop_loss_pct=0.05):
        super().__init__()
        self.df = df.reset_index(drop=True)
        self.features_matrix = self.df[FEATURE_COLS].values.astype(np.float32)
        self.closes = self.df['Close'].values.astype(np.float64)
        self.window_size = window_size
        self.fee = fee
        self.stop_loss_pct = stop_loss_pct

        # 3 actions directes : 0 = 100% Cash, 1 = 50% Investi, 2 = 100% Investi
        self.action_space = spaces.Discrete(3)
        self.num_features = len(FEATURE_COLS) + 2
        self.observation_space = spaces.Box(
            low=-10.0, high=10.0,
            shape=(self.window_size, self.num_features),
            dtype=np.float32
        )

    def reset(self, seed=None):
        super().reset(seed=seed)
        self.step_idx = self.window_size
        self.balance = 10000.0
        self.crypto_held = 0.0
        self.highest_price_since_buy = 0.0
        self.max_net_worth = 10000.0
        self.real_trades = 0
        return self._get_obs(), {}

    def _get_obs(self):
        price = self.closes[self.step_idx]
        net_worth = self.balance + self.crypto_held * price
        exposure = (self.crypto_held * price) / (net_worth + 1e-8)
        drawdown = (self.max_net_worth - net_worth) / (self.max_net_worth + 1e-8)

        market_window = self.features_matrix[self.step_idx - self.window_size + 1 : self.step_idx + 1]
        portfolio_state = np.full((self.window_size, 2), [exposure, drawdown], dtype=np.float32)
        return np.hstack([market_window, portfolio_state])

    def _rebalance(self, target_exposure, price):
        net_worth = self.balance + self.crypto_held * price
        target_crypto_val = net_worth * target_exposure
        current_crypto_val = self.crypto_held * price
        diff = target_crypto_val - current_crypto_val

        if abs(diff) < net_worth * 0.05:
            return False

        if diff > 0:
            cost = diff * (1.0 + self.fee)
            if cost > self.balance:
                diff = self.balance / (1.0 + self.fee)
                cost = self.balance
            self.balance -= cost
            self.crypto_held += diff / price
            if self.highest_price_since_buy == 0.0:
                self.highest_price_since_buy = price
        else:
            sell_val = abs(diff)
            self.crypto_held -= sell_val / price
            self.balance += sell_val * (1.0 - self.fee)
            if self.crypto_held * price < 1.0:
                self.crypto_held = 0.0
                self.highest_price_since_buy = 0.0

        self.real_trades += 1
        return True

    def step(self, action):
        price = self.closes[self.step_idx]
        prev_net_worth = self.balance + self.crypto_held * price

        # Trailing Stop-Loss automatique (protection krach)
        if self.crypto_held > 0:
            if price > self.highest_price_since_buy:
                self.highest_price_since_buy = price
            elif price < self.highest_price_since_buy * (1.0 - self.stop_loss_pct):
                self._rebalance(0.0, price)
                action = -1

        if action == 0:
            self._rebalance(0.0, price)
        elif action == 1:
            self._rebalance(0.5, price)
        elif action == 2:
            self._rebalance(1.0, price)

        self.step_idx += 1
        done = self.step_idx >= len(self.df) - 1

        next_price = self.closes[self.step_idx]
        net_worth = self.balance + self.crypto_held * next_price
        if net_worth > self.max_net_worth:
            self.max_net_worth = net_worth

        # Récompense corrigée : log-rendement net ajusté du drawdown (sans pénalité de cash !)
        # Permet à l'agent de rester 100% Cash en marché baissier sans être puni.
        step_ret = np.log((net_worth + 1e-8) / (prev_net_worth + 1e-8))
        drawdown = (self.max_net_worth - net_worth) / (self.max_net_worth + 1e-8)
        dd_penalty = 0.05 * max(0.0, drawdown - 0.10)
        reward = (step_ret * 100.0) - dd_penalty

        # On transmet les vrais chiffres dans 'info' AVANT le reset automatique de DummyVecEnv
        info = {
            "final_net_worth": net_worth,
            "real_trades": self.real_trades
        }
        return self._get_obs(), float(reward), done, False, info