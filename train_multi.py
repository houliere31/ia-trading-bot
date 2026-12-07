import os
import pandas as pd
import torch as th
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecNormalize
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from env_trading import UltraTradingEnv


class SaveVecNormalizeCallback(BaseCallback):
    """Sauvegarde les statistiques VecNormalize au moment exact où un nouveau best_model est trouvé."""
    def __init__(self, save_path: str, verbose: int = 0):
        super().__init__(verbose)
        self.save_path = save_path

    def _on_step(self) -> bool:
        vec_env = self.model.get_vec_normalize_env()
        if vec_env is not None:
            vec_env.save(self.save_path)
        return True

class TemporalCNN(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=128):
        super().__init__(observation_space, features_dim)
        n_steps, n_features = observation_space.shape
        self.cnn = nn.Sequential(
            nn.Conv1d(n_features, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(128, features_dim),
            nn.ReLU()
        )

    def forward(self, observations):
        x = observations.permute(0, 2, 1)
        return self.cnn(x)

if __name__ == "__main__":
    device = "cuda" if th.cuda.is_available() else "cpu"
    print(f"Démarrage de l'entraînement Multi-Actifs sur : {device.upper()}")

    for code in ["BTC", "ETH", "SOL"]:
        print(f"\n=======================================================")
        print(f"ENTRAÎNEMENT DU CERVEAU SPÉCIALISÉ : {code}")
        print(f"=======================================================")

        df = pd.read_csv(f"donnees_{code}.csv")
        train_end = int(len(df) * 0.75)
        val_end = int(len(df) * 0.85)

        df_train = df.iloc[:train_end].reset_index(drop=True)
        df_val = df.iloc[train_end:val_end].reset_index(drop=True)

        num_envs = 8
        train_env = SubprocVecEnv([lambda: UltraTradingEnv(df_train, window_size=30) for _ in range(num_envs)])
        train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

        val_env = DummyVecEnv([lambda: UltraTradingEnv(df_val, window_size=30)])
        val_env = VecNormalize(val_env, norm_obs=True, norm_reward=False, clip_obs=10.0)
        val_env.obs_rms = train_env.obs_rms

        save_dir = f"./modele_multi_{code}"
        os.makedirs(save_dir, exist_ok=True)

        save_vec_cb = SaveVecNormalizeCallback(f"vec_normalize_{code}.pkl")
        eval_callback = EvalCallback(
            val_env,
            best_model_save_path=save_dir,
            log_path=save_dir,
            eval_freq=max(5000 // num_envs, 1),
            deterministic=True,
            render=False,
            callback_on_new_best=save_vec_cb,
        )

        policy_kwargs = dict(
            features_extractor_class=TemporalCNN,
            features_extractor_kwargs=dict(features_dim=128),
            net_arch=dict(pi=[128, 64], vf=[128, 64])
        )

        model = PPO(
            "MlpPolicy",
            train_env,
            policy_kwargs=policy_kwargs,
            learning_rate=3e-4,
            n_steps=1024,
            batch_size=256,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            device=device,
            verbose=0
        )

        model.learn(total_timesteps=400_000, callback=eval_callback)
        if not os.path.exists(f"vec_normalize_{code}.pkl"):
            train_env.save(f"vec_normalize_{code}.pkl")
        train_env.close()
        val_env.close()
        print(f"-> Modèle {code} terminé et sauvegardé dans {save_dir}/best_model.zip !")

    print("\nTous les modèles Multi-Actifs sont entraînés et prêts !")