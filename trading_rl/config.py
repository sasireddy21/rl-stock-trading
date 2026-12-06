"""All experiment settings in one place (taken from the Part 1 project plan)."""
from dataclasses import dataclass, field


@dataclass
class Config:
    tickers: tuple = ("SPY", "AAPL", "XOM")
    data_start: str = "2009-01-01"        # one extra year so the 200 day MA exists by 2010
    data_end: str = "2025-01-01"
    train: tuple = ("2010-01-01", "2019-12-31")
    val: tuple = ("2020-01-01", "2021-12-31")
    test: tuple = ("2022-01-01", "2024-12-31")

    cost: float = 0.001                   # 0.1% of the amount traded
    episode_len: int = 252                # one trading year per training episode
    initial_cash: float = 10_000.0

    agents: tuple = ("DQN", "PPO-D", "PPO-C")
    total_steps: int = 200_000
    seeds: tuple = (0, 1, 2, 3, 4)
    eval_every: int = 10_000              # validation check for best checkpoint
    hidden: tuple = (64, 64)

    # Learning rates tried during tuning on SPY (first value = Part 1 default)
    lr_grid: dict = field(default_factory=lambda: {
        "DQN": (1e-4, 5e-4), "PPO-D": (3e-4, 1e-4), "PPO-C": (3e-4, 1e-4)})

    risk_penalty: float = 10.0            # ablation: reward - penalty * (daily return)^2
    random_runs: int = 100

    data_dir: str = "data"
    out_dir: str = "results"


CFG = Config()
