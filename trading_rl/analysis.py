"""Tables, statistical tests, hypothesis checks, figures and the demo animation."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .baselines import run_baselines
from .config import CFG
from .metrics import bootstrap_diff, summarize, welch

COLORS = {"DQN": "#1f77b4", "PPO-D": "#d62728", "PPO-C": "#2ca02c",
          "Buy & Hold": "#555555", "MA 50/200": "#ff7f0e", "Random": "#9467bd"}


def _by(results, asset, agent):
    return [r for r in results if r["asset"] == asset and r["agent"] == agent]


def _period_metrics(returns, positions, dates):
    """Split test returns into 2022 and 2023-2024."""
    d = pd.DatetimeIndex(dates[1:len(returns) + 1])
    out = {}
    for name, mask in (("2022", d.year == 2022), ("2023-2024", d.year >= 2023)):
        out[name] = summarize(np.asarray(returns)[mask], np.asarray(positions)[mask])
    return out


def analyze(data, results, ablation, out):
    fig_dir = os.path.join(out, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    rows, period_rows, stats, base_all = [], [], {}, {}

    for asset in CFG.tickers:
        splits, feats = data[asset]
        test = splits["test"]
        ma = feats.loc[test.dates]
        base = run_baselines(test, ma["ma50"].values, ma["ma200"].values)
        base_all[asset] = base
        for name, b in base.items():
            rows.append({"asset": asset, "method": name, **{f"{k}": v for k, v in b["metrics"].items()},
                         "sharpe_std": 0.0})
            if name != "Random":
                for per, m in _period_metrics(b["returns"], b["positions"], test.dates).items():
                    period_rows.append({"asset": asset, "method": name, "period": per,
                                        "return": m["cum_return"], "max_drawdown": m["max_drawdown"],
                                        "sharpe": m["sharpe"]})
        stats[asset] = {"welch": {}, "bootstrap": {}}
        for agent in CFG.agents:
            runs = _by(results, asset, agent)
            mets = pd.DataFrame([r["test"] for r in runs])
            row = {"asset": asset, "method": agent, **mets.mean().to_dict(),
                   "sharpe_std": float(mets["sharpe"].std(ddof=1)) if len(runs) > 1 else 0.0}
            rows.append(row)
            per = [_period_metrics(r["test_returns"], r["test_positions"], test.dates) for r in runs]
            for p in ("2022", "2023-2024"):
                period_rows.append({"asset": asset, "method": agent, "period": p,
                                    "return": np.mean([x[p]["cum_return"] for x in per]),
                                    "max_drawdown": np.mean([x[p]["max_drawdown"] for x in per]),
                                    "sharpe": np.mean([x[p]["sharpe"] for x in per])})
            mean_r = np.mean([r["test_returns"] for r in runs], axis=0)
            for bname, b in base.items():
                stats[asset]["bootstrap"][f"{agent} vs {bname}"] = bootstrap_diff(mean_r, b["returns"])
        for a, b in (("DQN", "PPO-D"), ("DQN", "PPO-C"), ("PPO-D", "PPO-C")):
            stats[asset]["welch"][f"{a} vs {b}"] = welch(
                [r["test"]["sharpe"] for r in _by(results, asset, a)],
                [r["test"]["sharpe"] for r in _by(results, asset, b)])

    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(out, "test_results.csv"), index=False)
    periods = pd.DataFrame(period_rows)
    periods.to_csv(os.path.join(out, "test_results_by_period.csv"), index=False)

    learn = pd.DataFrame([{"agent": r["agent"], "asset": r["asset"], "seed": r["seed"],
                           "steps_to_converge": r["steps_to_converge"], "minutes": r["minutes"],
                           "best_val_sharpe": r["best_val_sharpe"], "test_sharpe": r["test"]["sharpe"]}
                          for r in results])
    learn.to_csv(os.path.join(out, "learning_per_run.csv"), index=False)
    learn_sum = learn.groupby("agent").agg(
        steps_to_converge=("steps_to_converge", "mean"), minutes=("minutes", "mean"),
        val_sharpe=("best_val_sharpe", "mean")).reindex(list(CFG.agents))
    learn_sum["seed_std_test_sharpe"] = [
        learn[learn.agent == a].groupby("asset")["test_sharpe"].std().mean() for a in learn_sum.index]
    learn_sum.to_csv(os.path.join(out, "learning_summary.csv"))

    abl = pd.DataFrame([{"agent": r["agent"], "seed": r["seed"], "reward": "risk penalized",
                         **r["test"]} for r in ablation]
                       + [{"agent": r["agent"], "seed": r["seed"], "reward": "log return",
                           **r["test"]} for r in results
                          if r["asset"] == "SPY" and r["seed"] in {a["seed"] for a in ablation}])
    abl_sum = abl.groupby(["agent", "reward"])[["sharpe", "max_drawdown", "volatility", "n_trades"]].mean()
    abl_sum.to_csv(os.path.join(out, "ablation_SPY.csv"))

    hyp = check_hypotheses(table, periods, learn_sum)
    with open(os.path.join(out, "stats.json"), "w") as f:
        json.dump({"tests": stats, "hypotheses": hyp}, f, indent=2)

    plot_all(data, results, ablation, base_all, table, periods, abl_sum, fig_dir)
    make_demo(data, results, base_all, fig_dir)

    pd.set_option("display.width", 200)
    print("\n=== Test period 2022-2024 (agents: mean over seeds) ===")
    print(table[["asset", "method", "cum_return", "sharpe", "sharpe_std", "max_drawdown",
                 "volatility", "n_trades"]].round(3).to_string(index=False))
    print("\n=== By sub period ===")
    print(periods.round(3).to_string(index=False))
    print("\n=== Learning behavior ===")
    print(learn_sum.round(3).to_string())
    print("\n=== Ablation on SPY ===")
    print(abl_sum.round(3).to_string())
    print("\n=== Welch t tests on per seed test Sharpe ===")
    for a in CFG.tickers:
        for k, v in stats[a]["welch"].items():
            print(f"{a:4s} {k:15s} t={v['t'] if v['t'] is None else round(v['t'], 2)} "
                  f"p={v['p'] if v['p'] is None else round(v['p'], 3)}")
    print("\n=== Hypotheses ===")
    for k, v in hyp.items():
        print(f"{k}: {'SUPPORTED' if v['supported'] else 'NOT supported'} ({v['detail']})")


def check_hypotheses(table, periods, learn_sum):
    t = table.set_index(["asset", "method"])
    h = {}
    wins = []
    for a in CFG.tickers:
        best = max(CFG.agents, key=lambda ag: t.loc[(a, ag), "sharpe"])
        if (t.loc[(a, best), "sharpe"] > t.loc[(a, "MA 50/200"), "sharpe"]
                and t.loc[(a, best), "sharpe"] > t.loc[(a, "Random"), "sharpe"]):
            wins.append(a)
    h["H1"] = {"supported": bool(len(wins) >= 2), "detail": f"an agent beat MA and random on {wins}"}
    p = periods.set_index(["asset", "method", "period"])
    dd_ok, ret_ok = [], []
    for a in ("SPY", "AAPL"):
        bh_dd = p.loc[(a, "Buy & Hold", "2022"), "max_drawdown"]
        bh_ret = p.loc[(a, "Buy & Hold", "2023-2024"), "return"]
        dd_ok.append(bool(all(p.loc[(a, ag, "2022"), "max_drawdown"] < bh_dd for ag in CFG.agents)))
        ret_ok.append(bool(all(p.loc[(a, ag, "2023-2024"), "return"] <= bh_ret + 0.05 for ag in CFG.agents)))
    h["H2"] = {"supported": bool(all(dd_ok) and all(ret_ok)),
               "detail": f"smaller 2022 drawdown on SPY/AAPL: {dd_ok}; similar or lower 2023-24 return: {ret_ok}"}
    h["H3"] = {"supported": bool(learn_sum.loc["DQN", "steps_to_converge"] < learn_sum.loc["PPO-D", "steps_to_converge"]),
               "detail": f"steps to 90% of best val Sharpe: DQN {learn_sum.loc['DQN', 'steps_to_converge']:.0f}, "
                         f"PPO-D {learn_sum.loc['PPO-D', 'steps_to_converge']:.0f}"}
    h["H4"] = {"supported": bool(learn_sum.loc["PPO-D", "seed_std_test_sharpe"] < learn_sum.loc["DQN", "seed_std_test_sharpe"]),
               "detail": f"std of test Sharpe across seeds: PPO-D {learn_sum.loc['PPO-D', 'seed_std_test_sharpe']:.3f}, "
                         f"DQN {learn_sum.loc['DQN', 'seed_std_test_sharpe']:.3f}"}
    tr = {ag: table[table.method == ag]["n_trades"].mean() for ag in CFG.agents}
    vol = {ag: table[table.method == ag]["volatility"].mean() for ag in CFG.agents}
    h["H5"] = {"supported": bool(tr["PPO-C"] < min(tr["DQN"], tr["PPO-D"]) and vol["PPO-C"] < min(vol["DQN"], vol["PPO-D"])),
               "detail": f"trades {({k: round(float(v), 1) for k, v in tr.items()})}, volatility {({k: round(float(v), 3) for k, v in vol.items()})}"}
    return h


def plot_all(data, results, ablation, base_all, table, periods, abl_sum, fig_dir):
    plt.rcParams.update({"font.size": 11})

    # 1. data and splits
    fig, ax = plt.subplots(figsize=(11, 4))
    for a in CFG.tickers:
        f = data[a][1]
        ax.plot(f.index, f["close"] / f["close"].iloc[0], label=a)
    for (lo, hi), c, lab in ((CFG.train, "#e8f0fe", "Train"), (CFG.val, "#fff4e0", "Validation"),
                             (CFG.test, "#e9f7ec", "Test")):
        ax.axvspan(pd.Timestamp(lo), pd.Timestamp(hi), color=c, zorder=0)
        ax.text(pd.Timestamp(lo) + (pd.Timestamp(hi) - pd.Timestamp(lo)) / 2, ax.get_ylim()[1] * 0.95,
                lab, ha="center", va="top", fontsize=10)
    ax.set_yscale("log"); ax.set_ylabel("Price (start = 1, log scale)")
    ax.set_title("Assets and time based data split"); ax.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "fig1_data_splits.png"), dpi=150); plt.close(fig)

    # 2. training reward curves
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=False)
    for ax, a in zip(axes, CFG.tickers):
        for ag in CFG.agents:
            curves = [pd.Series(r["episode_rewards"]).rolling(50, min_periods=1).mean().values
                      for r in _by(results, a, ag)]
            n = min(len(c) for c in curves)
            m = np.mean([c[:n] for c in curves], axis=0)
            x = np.arange(1, n + 1) * CFG.episode_len
            ax.plot(x, m, color=COLORS[ag], label=ag)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(a); ax.set_xlabel("Training timesteps")
    axes[0].set_ylabel("Episode reward (log growth, 50 ep. avg)"); axes[0].legend()
    fig.suptitle("Training reward on random one year windows (mean over seeds)")
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "fig2_training_rewards.png"), dpi=150); plt.close(fig)

    # 3. validation Sharpe during training (convergence)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, a in zip(axes, CFG.tickers):
        for ag in CFG.agents:
            H = np.array([[s for _, s in r["val_history"]] for r in _by(results, a, ag)])
            x = [st for st, _ in _by(results, a, ag)[0]["val_history"]]
            ax.plot(x, H.mean(0), color=COLORS[ag], label=ag)
            ax.fill_between(x, H.min(0), H.max(0), color=COLORS[ag], alpha=0.12)
        ax.set_title(a); ax.set_xlabel("Training timesteps")
    axes[0].set_ylabel("Validation Sharpe (2020-21)"); axes[0].legend()
    fig.suptitle("Validation Sharpe during training (line = mean, band = range over seeds)")
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "fig3_validation_sharpe.png"), dpi=150); plt.close(fig)

    # 4. test equity curves
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for ax, a in zip(axes, CFG.tickers):
        dates = data[a][0]["test"].dates[1:]
        for name, b in base_all[a].items():
            ax.plot(dates, np.cumprod(1 + b["returns"]), color=COLORS[name], lw=1.2,
                    ls="--" if name != "Buy & Hold" else "-", label=name)
        for ag in CFG.agents:
            r = np.mean([x["test_returns"] for x in _by(results, a, ag)], axis=0)
            ax.plot(dates, np.cumprod(1 + r), color=COLORS[ag], lw=1.8, label=ag)
        ax.set_title(a); ax.axhline(1, color="k", lw=0.5)
        ax.tick_params(axis="x", rotation=30)
    axes[0].set_ylabel("Growth of $1 (test, after costs)"); axes[0].legend(fontsize=8)
    fig.suptitle("Out of sample test 2022-2024 (agents: average daily return over seeds)")
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "fig4_test_equity.png"), dpi=150); plt.close(fig)

    # 5. test Sharpe bars
    methods = list(CFG.agents) + ["Buy & Hold", "MA 50/200", "Random"]
    fig, ax = plt.subplots(figsize=(11, 4))
    w = 0.13
    for i, m in enumerate(methods):
        sub = table[table.method == m].set_index("asset").loc[list(CFG.tickers)]
        ax.bar(np.arange(3) + (i - 2.5) * w, sub["sharpe"], w, yerr=sub["sharpe_std"],
               color=COLORS[m], label=m, capsize=3)
    ax.set_xticks(range(3)); ax.set_xticklabels(CFG.tickers); ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("Test Sharpe ratio"); ax.set_title("Test Sharpe ratio 2022-2024 (error bars = std over seeds)")
    ax.legend(ncol=6, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "fig5_test_sharpe.png"), dpi=150); plt.close(fig)

    # 6. bear vs bull sub periods
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    show = list(CFG.agents) + ["Buy & Hold", "MA 50/200"]
    for ax, (col, per, title) in zip(axes, (("max_drawdown", "2022", "Max drawdown in 2022 (bear market)"),
                                            ("return", "2023-2024", "Return in 2023-2024 (bull market)"))):
        for i, m in enumerate(show):
            sub = periods[(periods.method == m) & (periods.period == per)].set_index("asset").loc[list(CFG.tickers)]
            ax.bar(np.arange(3) + (i - 2) * 0.16, sub[col] * 100, 0.16, color=COLORS[m], label=m)
        ax.set_xticks(range(3)); ax.set_xticklabels(CFG.tickers); ax.set_title(title); ax.set_ylabel("%")
        ax.axhline(0, color="k", lw=0.6)
    axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "fig6_bear_vs_bull.png"), dpi=150); plt.close(fig)

    # 7. ablation
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, col, lab in zip(axes, ("sharpe", "max_drawdown"), ("Test Sharpe", "Max drawdown")):
        for j, rw in enumerate(("log return", "risk penalized")):
            vals = [abl_sum.loc[(ag, rw), col] for ag in CFG.agents]
            ax.bar(np.arange(3) + (j - 0.5) * 0.35, vals, 0.35, label=rw, color=["#4c72b0", "#dd8452"][j])
        ax.set_xticks(range(3)); ax.set_xticklabels(CFG.agents); ax.set_title(f"SPY: {lab}")
        ax.axhline(0, color="k", lw=0.6)
    axes[0].legend(fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "fig7_reward_ablation.png"), dpi=150); plt.close(fig)

    # 8. positions over the test period on SPY (median seed of each agent)
    test = data["SPY"][0]["test"]
    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
    for ax, ag in zip(axes, CFG.agents):
        pos = np.array(_median_run(results, "SPY", ag)["test_positions"])
        ax.plot(test.dates, test.P, color="k", lw=1)
        lo, hi = test.P.min() * 0.97, test.P.max() * 1.03
        ax.fill_between(test.dates[:-1], lo, hi, where=pos > 0.01, step="post",
                        color=COLORS[ag], alpha=0.25, lw=0)
        ax.set_ylim(lo, hi)
        ax.set_title(f"{ag}: shaded = holding SPY (average position {pos.mean():.0%}, "
                     f"{int(np.sum(np.abs(np.diff(pos)) > 1e-3))} position changes)", fontsize=10)
        ax.set_ylabel("SPY")
    fig.suptitle("When each agent held SPY during the test period (median seed)")
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "fig8_positions_SPY.png"), dpi=150); plt.close(fig)


def _median_run(results, asset, agent):
    runs = sorted(_by(results, asset, agent), key=lambda r: r["test"]["sharpe"])
    return runs[len(runs) // 2]


def make_demo(data, results, base_all, fig_dir, asset="SPY", step=3):
    """Animated demo: the agents trading SPY through the 2022-2024 test period."""
    from matplotlib.animation import FuncAnimation, PillowWriter
    test = data[asset][0]["test"]
    dates, P = test.dates, test.P
    runs = {ag: _median_run(results, asset, ag) for ag in CFG.agents}
    eq = {ag: np.concatenate([[1], np.cumprod(1 + np.array(r["test_returns"]))]) for ag, r in runs.items()}
    eq["Buy & Hold"] = np.concatenate([[1], np.cumprod(1 + base_all[asset]["Buy & Hold"]["returns"])])
    n = len(dates) - 1
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.5), gridspec_kw={"height_ratios": [1.2, 1]})
    ax1.plot(dates, P, color="#bbbbbb", lw=1)
    price_line, = ax1.plot([], [], color="k", lw=1.4)
    bands = {ag: ax1.fill_between([], [], []) for ag in CFG.agents}
    lines = {k: ax2.plot([], [], color=COLORS[k], lw=2 if k != "Buy & Hold" else 1.5,
                         ls="-" if k != "Buy & Hold" else "--", label=k)[0] for k in eq}
    ymin = min(e.min() for e in eq.values()) * 0.95
    ymax = max(e.max() for e in eq.values()) * 1.05
    ax2.set_xlim(dates[0], dates[-1]); ax2.set_ylim(ymin, ymax); ax2.legend(loc="upper left", fontsize=9)
    ax2.set_ylabel("Growth of $1"); ax1.set_ylabel(f"{asset} price (bars = invested)")
    lo, hi = P.min() * 0.9, P.max() * 1.02
    ax1.set_ylim(lo, hi)
    title = ax1.set_title("")
    txt = ax2.text(0.99, 0.04, "", transform=ax2.transAxes, ha="right", fontsize=9, family="monospace")
    band_y = {ag: lo + (hi - lo) * (0.02 + 0.05 * i) for i, ag in enumerate(CFG.agents)}
    for ag in CFG.agents:
        ax1.text(1.005, (band_y[ag] - lo) / (hi - lo) + 0.01, ag, color=COLORS[ag], fontsize=8,
                 transform=ax1.transAxes)

    def frame(k):
        i = min(k * step, n)
        price_line.set_data(dates[:i + 1], P[:i + 1])
        for ag in CFG.agents:
            bands[ag].remove()
            pos = np.array(runs[ag]["test_positions"][:i])
            bands[ag] = ax1.fill_between(dates[:i], band_y[ag], band_y[ag] + (hi - lo) * 0.03 * pos,
                                         color=COLORS[ag], step="post", alpha=0.8, lw=0)
        for kk, e in eq.items():
            lines[kk].set_data(dates[:i + 1], e[:i + 1])
        title.set_text(f"Agents trading {asset} on unseen test data: {dates[i]:%b %d, %Y}")
        txt.set_text("  ".join(f"{kk}: {e[i]:.2f}" for kk, e in eq.items()))
        return []

    frames = n // step + 2
    anim = FuncAnimation(fig, frame, frames=frames, blit=False)
    fig.tight_layout()
    anim.save(os.path.join(fig_dir, f"demo_{asset}.gif"), writer=PillowWriter(fps=12), dpi=70)
    try:
        from matplotlib.animation import FFMpegWriter
        anim.save(os.path.join(fig_dir, f"demo_{asset}.mp4"), writer=FFMpegWriter(fps=12), dpi=120)
    except Exception:
        pass                                     # mp4 needs ffmpeg; the GIF is always saved
    plt.close(fig)
