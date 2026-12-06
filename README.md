# Value Based vs Policy Based Deep RL for Single Stock Trading

Sasidhar Reddy Chandrappagari, Student ID 005031690
PhDAI-830-B01 Applied Machine Intelligence and Reinforcement Learning, Project Part 2

This repository compares three deep reinforcement learning agents on daily trading of
**SPY, AAPL and XOM**:

| Agent | Type | Action |
|---|---|---|
| DQN | Value based (experience replay, target network) | 0 = cash, 1 = fully invested |
| PPO-D | Policy based, actor critic | 0 = cash, 1 = fully invested |
| PPO-C | Policy based, Gaussian policy | fraction invested in [0, 1] |

Data is split by time: train 2010 to 2019, validation 2020 to 2021, test 2022 to 2024.
Every agent is compared with buy and hold, a 50/200 day moving average crossover, and a
random policy, all paying a 0.1% transaction cost.

## MDP design

* **State (26 values):** 20 most recent daily log returns, RSI(14), MACD histogram / price,
  price vs 50 day moving average, 20 day volatility, 20 day volume z score, current position.
  Market features are standardized with training period statistics only.
* **Action:** see table above. No leverage, no short selling.
* **Reward:** `r_t = a_t * ln(P_{t+1} / P_t) - 0.001 * |a_t - a_{t-1}|`
  (log growth of the portfolio after costs).
* **Episodes:** random 252 day windows during training; full period for validation and test.

## How to run

### Google Colab (recommended)
Open `colab_run.ipynb` in Colab and run the cells from top to bottom. It installs the
packages, saves results to your Google Drive (so a disconnect loses nothing), and runs everything.

### On your own computer
```bash
pip install -r requirements.txt
python run_all.py --quick          # 2 to 3 minute check that everything works
python run_all.py --seeds 3        # main experiment, about 2 hours on a laptop CPU
python run_all.py                  # all 5 seeds, about 3 hours
```
Finished runs are saved and skipped, so you can stop and restart at any time.
`python run_all.py --synthetic` runs on simulated prices without internet.

## What the pipeline does
1. Downloads prices with `yfinance`, builds features, and runs three environment tests
   (reward vs hand calculation, no look ahead, always invested = buy and hold).
2. Tunes two learning rates per agent on SPY validation data.
3. Trains every agent on every asset for 200,000 timesteps per seed, evaluating on the
   validation period every 10,000 steps and keeping the best checkpoint.
4. Runs a reward ablation on SPY (log return minus 10 x squared daily return).
5. Tests each selected model once on 2022 to 2024 and writes tables, statistics and figures.

## Results (Google Colab run, 3 seeds, 156 minutes)

Test period 2022 to 2024, annualized Sharpe ratio (total return), after 0.1% costs.
Agents: mean over 3 seeds.

| Method | SPY | AAPL | XOM |
|---|---|---|---|
| Buy and hold | 0.56 (+28.1%) | 0.55 (+39.7%) | 0.91 (+88.0%) |
| MA 50/200 | 0.92 (+35.4%) | 0.02 (-4.6%) | 0.55 (+38.1%) |
| Random | -0.66 (-22.5%) | -0.31 (-18.2%) | -0.03 (-3.7%) |
| DQN | -0.93 (-31.6%) | 0.10 (+3.9%) | 0.28 (+18.1%) |
| PPO-D | 0.19 (+6.6%) | 0.52 (+39.9%) | 0.02 (-3.7%) |
| PPO-C | -0.11 (-6.4%) | -0.60 (-17.1%) | -0.47 (-8.5%) |

* PPO-D was the strongest agent and matched buy and hold on AAPL; no agent beat buy and hold.
* DQN learned the training years fastest but generalized worst (significantly worse than both PPO agents on SPY, p = 0.012 and 0.007).
* Agents reduced some 2022 drawdowns but missed the 2023 to 2024 rally; overtrading costs were the main drag.

Full numbers are in `results/` (training log, CSV tables, `stats.json`, figures and the demo).
Trained model files are not included because of their size; `python run_all.py --seeds 3` recreates them.

## Outputs (`results/`)
| File | Content |
|---|---|
| `test_results.csv` | Test return, Sharpe, max drawdown, volatility, trades for agents and baselines |
| `test_results_by_period.csv` | Same metrics for 2022 (bear) and 2023 to 2024 (bull) |
| `learning_summary.csv` | Steps to converge, training time, seed stability per agent |
| `ablation_SPY.csv` | Reward ablation results |
| `stats.json` | Welch t tests, bootstrap confidence intervals, hypothesis checks H1 to H5 |
| `figures/fig1` to `fig8` | Data split, training rewards, validation Sharpe, test equity, Sharpe bars, bear vs bull, ablation, positions |
| `figures/demo_SPY.gif`, `.mp4` | Animated demo of the agents trading SPY on the test period |
| `runs/` | Each run's best model, training log and result JSON |

## Code structure
```
run_all.py              main script (whole experiment)
trading_rl/config.py    all settings from the Part 1 plan
trading_rl/data.py      download, features, time split, standardization
trading_rl/env.py       Gymnasium trading environment
trading_rl/agents.py    DQN / PPO-D / PPO-C (Stable-Baselines3) and validation checkpointing
trading_rl/baselines.py buy and hold, MA crossover, random
trading_rl/metrics.py   Sharpe, drawdown, Welch t test, bootstrap
trading_rl/tests.py     environment tests
trading_rl/analysis.py  tables, hypothesis checks, figures, demo animation
```

## AI use
Claude (Anthropic) helped write and test this code. I reviewed the code, ran the experiments,
and checked the results.
