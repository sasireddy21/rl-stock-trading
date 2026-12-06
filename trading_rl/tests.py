"""Environment tests promised in the Part 1 plan."""
import numpy as np

from .config import CFG
from .data import build_features, FEATURE_NAMES
from .env import TradingEnv, run_policy


def run_env_tests(splits, feats):
    s = splits["val"]

    # 1. reward matches a hand calculation
    env = TradingEnv(s, random_windows=False)
    env.reset()
    _, r1, *_ = env.step(1)                      # buy: pay cost
    _, r2, *_ = env.step(1)                      # hold
    _, r3, *_ = env.step(0)                      # sell: pay cost
    P = s.P
    hand = [np.log(P[1] / P[0]) - CFG.cost, np.log(P[2] / P[1]), 0 - CFG.cost]
    assert np.allclose([r1, r2, r3], hand), "reward does not match hand calculation"

    # 2. no look ahead: features up to day t do not change if future prices change
    raw = feats[["close"]].rename(columns={"close": "Close"}).copy()
    raw["Volume"] = 1e6
    cut = 400
    f_full = build_features(raw)
    shocked = raw.copy()
    shocked.iloc[cut + 1:, 0] *= 3.0             # change every price after day `cut`
    f_shock = build_features(shocked)
    common = f_full.index[:cut - 200]
    assert np.allclose(f_full.loc[common, FEATURE_NAMES].values,
                       f_shock.loc[common, FEATURE_NAMES].values, equal_nan=True), "look ahead found"

    # 3. always invested reproduces buy and hold minus one entry cost
    r, _ = run_policy(s, lambda obs, t: 1)
    bh = P[-1] / P[0] - 1
    agent_total = np.prod(1 + r) - 1
    expected = (1 + bh) * (1 - CFG.cost) - 1     # one entry cost, then hold
    assert abs(agent_total - expected) < 1e-3, (agent_total, expected)

    print("Environment tests passed: reward check, no look ahead, buy and hold check.")
