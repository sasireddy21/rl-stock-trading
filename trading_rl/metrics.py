"""Trading metrics and statistical tests."""
import numpy as np
from scipy import stats


def sharpe(r):
    """Annualized Sharpe ratio from daily returns, zero risk free rate."""
    sd = np.std(r, ddof=1)
    return 0.0 if sd < 1e-12 else float(np.mean(r) / sd * np.sqrt(252))


def max_drawdown(r):
    eq = np.cumprod(1 + np.asarray(r))
    peak = np.maximum.accumulate(eq)
    return float(np.max(1 - eq / peak)) if len(eq) else 0.0


def summarize(r, pos):
    r, pos = np.asarray(r), np.asarray(pos)
    trades = np.abs(np.diff(np.concatenate([[0.0], pos])))
    return {
        "cum_return": float(np.prod(1 + r) - 1),
        "sharpe": sharpe(r),
        "max_drawdown": max_drawdown(r),
        "volatility": float(np.std(r, ddof=1) * np.sqrt(252)),
        "n_trades": int(np.sum(trades > 1e-3)),
        "turnover": float(np.sum(trades)),          # total fraction of the portfolio traded
        "avg_position": float(np.mean(pos)),
    }


def welch(a, b):
    """Welch's t test between two lists of per seed Sharpe ratios."""
    if len(a) < 2 or len(b) < 2:
        return {"t": None, "p": None}
    t, p = stats.ttest_ind(a, b, equal_var=False)
    return {"t": float(t), "p": float(p)}


def bootstrap_diff(r_agent, r_base, n=2000, seed=0):
    """95% bootstrap CI of the mean daily return difference (annualized)."""
    d = np.asarray(r_agent) - np.asarray(r_base)
    rng = np.random.default_rng(seed)
    means = [np.mean(rng.choice(d, len(d))) for _ in range(n)]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(np.mean(d) * 252), "lo": float(lo * 252), "hi": float(hi * 252)}
