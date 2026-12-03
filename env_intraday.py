import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd

FEATURE_COLS_INTRADAY = [
    'Log_Ret_1m', 'Log_Ret_5m', 'Log_Ret_15m',
    'High_Low_Pct', 'Close_Open_Pct',
    'RSI_7', 'RSI_14', 'Stoch_K', 'ROC_10',
    'EMA_9_dist', 'EMA_21_dist', 'EMA_50_dist',
    'MACD_norm', 'BB_pos', 'ATR_pct', 'Vol_z',
    'Volatility_15m', 'Trade_Count_z'
]

class IntradayTradingEnv(gym.Env):
    """
    Environnement haute fréquence (1m) intégrant :
    - Frais + Spread réels (0.15% par transaction)
    - Pénalité de rotation (Turnover Penalty) pour bloquer le sur-trading
    - 5 paliers d'exposition (0%, 25%, 50%, 75%, 100%)
    """
    metadata = {'render_modes': ['human']}

    def __init__(self, df: pd.DataFrame, window_size: int = 60, initial_balance: float = 10000.0,
                 fee_rate: float = 0.0015, turnover_penalty: float = 0.0004):
        super().__init__()
        self.df = df.reset_index(drop=True)
        self.window_size = window_size
        self.initial_balance = initial_balance
        self.fee_rate = fee_rate
        self.turnover_penalty = turnover_penalty

        self.features = self.df[FEATURE_COLS_INTRADAY].values.astype(np.float32)
        self.prices = self.df['Close'].values.astype(np.float32)

        self.action_space = spaces.Discrete(5)
        self.action_map = {0: 0.0, 1: 0.25, 2: 0.50, 3: 0.75, 4: 1.0}

        obs_dim = len(FEATURE_COLS_INTRADAY) + 2
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.window_size, obs_dim), dtype=np.float32
        )

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        max_start = max(self.window_size, len(self.df) - 10000)
        if options and options.get("eval_mode", False):
            self.current_step = self.window_size
            self.end_step = len(self.df) - 1
        else:
            self.current_step = np.random.randint(self.window_size, max_start)
            self.end_step = min(self.current_step + 10000, len(self.df) - 1)

        self.balance = self.initial_balance
        self.shares = 0.0
        self.entry_price = 0.0
        self.net_worth = self.initial_balance
        self.prev_net_worth = self.initial_balance

        return self._get_obs(), {}

    def _get_obs(self):
        market_window = self.features[self.current_step - self.window_size:self.current_step]
        price = self.prices[self.current_step]
        pos_val = self.shares * price
        exposure = pos_val / (self.net_worth + 1e-8)

        unrealized_pnl = 0.0
        if self.shares > 0 and self.entry_price > 0:
            unrealized_pnl = (price - self.entry_price) / self.entry_price

        portfolio_state = np.full((self.window_size, 2), [exposure, unrealized_pnl], dtype=np.float32)
        return np.hstack([market_window, portfolio_state]).astype(np.float32)

    def step(self, action):
        price = self.prices[self.current_step]
        target_ratio = self.action_map[int(action)]

        current_pos_val = self.shares * price
        current_ratio = current_pos_val / (self.net_worth + 1e-8)
        diff_ratio = abs(target_ratio - current_ratio)

        turnover_cost = 0.0
        if diff_ratio >= 0.10:
            target_val = self.net_worth * target_ratio
            diff_val = target_val - current_pos_val

            if diff_val > 0:
                buy_val = min(diff_val, self.balance)
                fee = buy_val * self.fee_rate
                net_buy = max(0.0, buy_val - fee)
                new_shares = net_buy / price
                if self.shares + new_shares > 0:
                    self.entry_price = ((self.shares * self.entry_price) + (new_shares * price)) / (self.shares + new_shares)
                self.shares += new_shares
                self.balance -= buy_val
                turnover_cost = (buy_val / (self.net_worth + 1e-8)) * self.turnover_penalty

            elif diff_val < 0:
                sell_val = min(abs(diff_val), current_pos_val)
                shares_to_sell = sell_val / price
                fee = sell_val * self.fee_rate
                self.shares = max(0.0, self.shares - shares_to_sell)
                self.balance += (sell_val - fee)
                if self.shares == 0:
                    self.entry_price = 0.0
                turnover_cost = (sell_val / (self.net_worth + 1e-8)) * self.turnover_penalty

        self.current_step += 1
        next_price = self.prices[self.current_step]
        self.net_worth = self.balance + (self.shares * next_price)

        step_return = np.log((self.net_worth + 1e-8) / (self.prev_net_worth + 1e-8))
        reward = (step_return * 100.0) - (turnover_cost * 100.0)
        self.prev_net_worth = self.net_worth

        terminated = self.current_step >= self.end_step or self.net_worth <= self.initial_balance * 0.50
        return self._get_obs(), float(reward), terminated, False, {"net_worth": self.net_worth}