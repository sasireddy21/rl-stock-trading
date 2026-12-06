"""DQN, PPO-D and PPO-C agents (Stable-Baselines3) with validation checkpointing."""
import json
import os
import time

import numpy as np
import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from .config import CFG
from .env import TradingEnv, run_policy
from .metrics import sharpe, summarize


def make_model(agent, env, lr, seed):
    """Build an agent. All three use an MLP with two hidden layers of 64 units."""
    arch = list(CFG.hidden)
    if agent == "DQN":
        return DQN("MlpPolicy", env, learning_rate=lr, buffer_size=100_000, batch_size=64,
                   gamma=0.99, learning_starts=1_000, train_freq=4,
                   target_update_interval=1_000, exploration_fraction=0.2,
                   exploration_initial_eps=1.0, exploration_final_eps=0.05,
                   policy_kwargs={"net_arch": arch}, seed=seed, device="cpu", verbose=0)
    # PPO-D (discrete) and PPO-C (Gaussian policy, continuous position) share settings
    return PPO("MlpPolicy", env, learning_rate=lr, n_steps=2048, batch_size=64, n_epochs=10,
               gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01,
               policy_kwargs={"net_arch": {"pi": arch, "vf": arch}},
               seed=seed, device="cpu", verbose=0)


def greedy_policy(model):
    return lambda obs, t: model.predict(obs, deterministic=True)[0]


class ValidationCallback(BaseCallback):
    """Every eval_every steps, run the greedy policy on the validation period and keep
    the checkpoint with the best validation Sharpe ratio."""

    def __init__(self, val_split, continuous, save_path, eval_every=None):
        super().__init__()
        self.val, self.continuous = val_split, continuous
        self.save_path, self.eval_every = save_path, eval_every or CFG.eval_every
        self.best, self.history = -np.inf, []

    def _on_step(self):
        if self.num_timesteps % self.eval_every == 0:
            r, _ = run_policy(self.val, greedy_policy(self.model), self.continuous)
            s = sharpe(r)
            self.history.append((self.num_timesteps, s))
            if s > self.best:
                self.best = s
                self.model.save(self.save_path)
        return True


def steps_to_converge(history):
    """Timesteps needed to reach 90% of the best validation Sharpe ratio."""
    best = max(s for _, s in history)
    target = best - 0.1 * abs(best)
    return next(step for step, s in history if s >= target)


def train_one(splits, asset, agent, seed, lr, out_dir, risk_penalty=0.0, steps=CFG.total_steps):
    """Train one agent on one asset with one seed. Returns a result dict (also saved as JSON)."""
    tag = f"{asset}_{agent}_seed{seed}_lr{lr:g}" + (f"_risk{risk_penalty:g}" if risk_penalty else "")
    run_dir = os.path.join(out_dir, "runs", tag)
    res_path = os.path.join(run_dir, "result.json")
    if os.path.exists(res_path):                      # resume: skip finished runs
        with open(res_path) as f:
            return json.load(f)
    os.makedirs(run_dir, exist_ok=True)
    torch.manual_seed(seed); np.random.seed(seed)
    continuous = agent == "PPO-C"

    env = Monitor(TradingEnv(splits["train"], continuous=continuous, risk_penalty=risk_penalty),
                  os.path.join(run_dir, "train"))
    env.reset(seed=seed)
    model = make_model(agent, env, lr, seed)
    cb = ValidationCallback(splits["val"], continuous, os.path.join(run_dir, "best_model"))
    t0 = time.time()
    model.learn(total_timesteps=steps, callback=cb)
    minutes = (time.time() - t0) / 60

    best = (DQN if agent == "DQN" else PPO).load(os.path.join(run_dir, "best_model"), device="cpu")
    r_val, _ = run_policy(splits["val"], greedy_policy(best), continuous)
    r_test, p_test = run_policy(splits["test"], greedy_policy(best), continuous)
    result = {
        "asset": asset, "agent": agent, "seed": seed, "lr": lr, "risk_penalty": risk_penalty,
        "minutes": minutes, "best_val_sharpe": sharpe(r_val),
        "steps_to_converge": steps_to_converge(cb.history),
        "val_history": cb.history,
        "episode_rewards": [float(x) for x in env.get_episode_rewards()],
        "test": summarize(r_test, p_test),
        "test_returns": r_test.tolist(), "test_positions": p_test.tolist(),
    }
    with open(res_path, "w") as f:
        json.dump(result, f)
    return result
