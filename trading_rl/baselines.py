"""Baseline strategies. All pay the same 0.1% transaction cost as the agents."""
import numpy as np

from .config import CFG
from .env import run_policy
from .metrics import summarize


def buy_and_hold(split):
    return run_policy(split, lambda obs, t: 1)


def ma_crossover(split, ma50, ma200):
    """Invested when the 50 day MA is above the 200 day MA (both known at day t)."""
    signal = (ma50 > ma200).astype(int)
    return run_policy(split, lambda obs, t: signal[t])


def random_policy(split, runs=CFG.random_runs, seed=0):
    """Average over many random daily in/out policies."""
    rng = np.random.default_rng(seed)
    all_r, all_p = [], []
    for _ in range(runs):
        acts = rng.integers(0, 2, len(split))
        r, p = run_policy(split, lambda obs, t: acts[t])
        all_r.append(r); all_p.append(p)
    return all_r, all_p


def run_baselines(split, ma50, ma200):
    out = {}
    r, p = buy_and_hold(split)
    out["Buy & Hold"] = {"returns": r, "positions": p, "metrics": summarize(r, p)}
    r, p = ma_crossover(split, ma50, ma200)
    out["MA 50/200"] = {"returns": r, "positions": p, "metrics": summarize(r, p)}
    rs, ps = random_policy(split)
    mets = [summarize(r, p) for r, p in zip(rs, ps)]
    avg = {k: float(np.mean([m[k] for m in mets])) for k in mets[0]}
    out["Random"] = {"returns": np.mean(rs, axis=0), "positions": np.mean(ps, axis=0), "metrics": avg}
    return out
