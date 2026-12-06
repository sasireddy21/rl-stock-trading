"""Single asset daily trading environment (Gymnasium interface).

MDP design from the Part 1 plan:
  state  = 25 standardized market features for day t + current position (26 values)
  action = DQN / PPO-D: 0 = all cash, 1 = fully invested
           PPO-C: fraction invested a in [0, 1]
  reward = a_t * ln(P_{t+1} / P_t) - c * |a_t - a_{t-1}|,  c = 0.001
The decision on day t uses only data up to the close of day t, and the new
position is held from the close of day t to the close of day t+1.
No leverage and no short selling.
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import CFG


class TradingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, split, continuous=False, random_windows=True,
                 episode_len=CFG.episode_len, cost=CFG.cost, risk_penalty=0.0):
        super().__init__()
        self.s, self.continuous = split, continuous
        self.random_windows, self.episode_len = random_windows, episode_len
        self.cost, self.risk_penalty = cost, risk_penalty
        n_feat = split.X.shape[1] + 1
        self.observation_space = spaces.Box(-np.inf, np.inf, (n_feat,), np.float32)
        self.action_space = (spaces.Box(0.0, 1.0, (1,), np.float32) if continuous
                             else spaces.Discrete(2))

    def _obs(self):
        return np.append(self.s.X[self.t], np.float32(self.pos)).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        last = len(self.s) - 1                      # we need P[t+1], so stop one day early
        if self.random_windows:
            self.start = int(self.np_random.integers(0, last - self.episode_len))
            self.end = self.start + self.episode_len
        else:
            self.start, self.end = 0, last
        self.t, self.pos, self.value = self.start, 0.0, CFG.initial_cash
        return self._obs(), {}

    def _to_position(self, action):
        if self.continuous:
            return float(np.clip(np.asarray(action).reshape(-1)[0], 0.0, 1.0))
        return float(int(action))

    def step(self, action):
        new_pos = self._to_position(action)
        traded = abs(new_pos - self.pos)
        p0, p1 = self.s.P[self.t], self.s.P[self.t + 1]
        log_r = np.log(p1 / p0)
        reward = new_pos * log_r - self.cost * traded
        # simple return of the portfolio for this day, used for metrics
        day_ret = new_pos * (p1 / p0 - 1) - self.cost * traded
        if self.risk_penalty:
            reward -= self.risk_penalty * day_ret ** 2
        self.value *= 1 + day_ret
        self.pos = new_pos
        self.t += 1
        terminated = self.t >= self.end
        info = {"day_ret": day_ret, "pos": new_pos, "traded": traded, "value": self.value}
        return self._obs(), float(reward), terminated, False, info


def run_policy(split, policy_fn, continuous=False, cost=CFG.cost):
    """Run a policy over a whole period. policy_fn(obs, t) -> action.
    Returns daily portfolio returns and positions (one per day except the last)."""
    env = TradingEnv(split, continuous=continuous, random_windows=False, cost=cost)
    obs, _ = env.reset()
    rets, pos, done, t = [], [], False, 0
    while not done:
        obs, _, done, _, info = env.step(policy_fn(obs, t))
        rets.append(info["day_ret"]); pos.append(info["pos"]); t += 1
    return np.array(rets), np.array(pos)
