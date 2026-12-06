"""Run the whole experiment from the Part 1 plan.

Steps:
  1. Download data, build features, run environment tests.
  2. Run the baselines (buy and hold, MA 50/200 crossover, random).
  3. Tune: two learning rates per agent on SPY (seed 0), chosen by validation Sharpe.
  4. Main runs: 3 agents x 3 assets x N seeds with the chosen learning rates.
  5. Ablation: risk penalized reward on SPY.
  6. Analysis: tables, statistical tests, figures, demo animation.

Usage:
  python run_all.py                  # full run (5 seeds)
  python run_all.py --seeds 3        # faster (Part 1 fallback: 3 seeds)
  python run_all.py --quick          # 2 minute smoke test
  python run_all.py --synthetic      # offline test with simulated prices
Finished runs are skipped, so you can stop and restart at any time.
"""
import argparse
import json
import os
import time

from trading_rl.agents import train_one
from trading_rl.analysis import analyze
from trading_rl.config import CFG
from trading_rl.data import make_splits
from trading_rl.tests import run_env_tests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=len(CFG.seeds))
    ap.add_argument("--steps", type=int, default=CFG.total_steps)
    ap.add_argument("--quick", action="store_true", help="tiny run to check everything works")
    ap.add_argument("--synthetic", action="store_true", help="use simulated prices (offline test)")
    ap.add_argument("--out", default=CFG.out_dir)
    args = ap.parse_args()
    if args.quick:
        args.seeds, args.steps = 2, 20_000
        CFG.eval_every = 5_000
    seeds = list(range(args.seeds))
    os.makedirs(args.out, exist_ok=True)
    t_start = time.time()

    # 1. data and tests
    data = {}
    for i, a in enumerate(CFG.tickers):
        splits, feats = make_splits(a, synthetic=args.synthetic, seed=i)
        data[a] = (splits, feats)
        print(f"{a}: train {len(splits['train'])} days, val {len(splits['val'])}, "
              f"test {len(splits['test'])}")
    run_env_tests(data["SPY"][0], data["SPY"][1])

    # 3. learning rate tuning on SPY
    tuned = {}
    for agent in CFG.agents:
        scores = {}
        for lr in CFG.lr_grid[agent]:
            r = train_one(data["SPY"][0], "SPY", agent, 0, lr, args.out, steps=args.steps)
            scores[lr] = r["best_val_sharpe"]
            print(f"[tune] {agent:5s} lr={lr:g}: best val Sharpe {scores[lr]:+.3f}")
        tuned[agent] = max(scores, key=scores.get)
    print("Chosen learning rates:", tuned)
    with open(os.path.join(args.out, "tuned_lr.json"), "w") as f:
        json.dump(tuned, f, indent=2)

    # 4. main runs
    results = []
    for asset in CFG.tickers:
        for agent in CFG.agents:
            for s in seeds:
                r = train_one(data[asset][0], asset, agent, s, tuned[agent], args.out, steps=args.steps)
                results.append(r)
                print(f"[main] {asset:4s} {agent:5s} seed {s}: test Sharpe {r['test']['sharpe']:+.3f} "
                      f"| return {r['test']['cum_return']:+.1%} | maxDD {r['test']['max_drawdown']:.1%} "
                      f"| trades {r['test']['n_trades']:3d} | {r['minutes']:.1f} min")

    # 5. ablation: risk penalized reward on SPY
    ablation = []
    for agent in CFG.agents:
        for s in seeds[:3]:
            r = train_one(data["SPY"][0], "SPY", agent, s, tuned[agent], args.out,
                          risk_penalty=CFG.risk_penalty, steps=args.steps)
            ablation.append(r)
            print(f"[ablation] SPY {agent:5s} seed {s}: test Sharpe {r['test']['sharpe']:+.3f}")

    # 6. analysis
    analyze(data, results, ablation, args.out)
    print(f"\nAll done in {(time.time() - t_start) / 60:.1f} minutes. Outputs are in '{args.out}/'.")


if __name__ == "__main__":
    main()
