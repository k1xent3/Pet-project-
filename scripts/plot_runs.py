import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def moving_avg(values: List[float], window: int) -> List[float]:
    if window <= 1 or len(values) < window:
        return values
    out = []
    for i in range(len(values)):
        start = max(0, i - window + 1)
        out.append(float(np.mean(values[start : i + 1])))
    return out


def plot_series(values: List[float], title: str, ylabel: str, out_path: Path, smooth: int) -> None:
    x = np.arange(1, len(values) + 1)
    plt.figure(figsize=(7, 4))
    plt.plot(x, values, color="#457b9d", linewidth=1.5, label="raw")
    if smooth > 1:
        plt.plot(x, moving_avg(values, smooth), color="#e63946", linewidth=2, label=f"MA({smooth})")
    plt.xlabel("Episode")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_bar(means: Dict[str, float], title: str, ylabel: str, out_path: Path) -> None:
    names = list(means.keys())
    vals = [means[n] for n in names]
    plt.figure(figsize=(6, 4))
    bars = plt.bar(names, vals, color="#457b9d")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks(rotation=20, ha="right")
    for bar, val in zip(bars, vals):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.2f}", ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_box(groups: Dict[str, List[float]], title: str, ylabel: str, out_path: Path) -> None:
    names = list(groups.keys())
    data = [groups[n] for n in names]
    plt.figure(figsize=(6, 4))
    plt.boxplot(data, labels=names, showmeans=True)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_hist(values: List[float], title: str, xlabel: str, out_path: Path) -> None:
    plt.figure(figsize=(6, 4))
    plt.hist(values, bins=30, color="#457b9d", alpha=0.8)
    plt.xlabel(xlabel)
    plt.ylabel("Count")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot runs/*.json diagnostics.")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/plots"))
    parser.add_argument("--smooth", type=int, default=10, help="Moving average window")
    args = parser.parse_args()

    runs_dir = args.runs_dir
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = runs_dir / "metrics.json"
    eval_path = runs_dir / "eval.json"
    diag_path = runs_dir / "diagnostics.json"

    if metrics_path.exists():
        metrics = load_json(metrics_path)
        costs = metrics.get("episode_costs", [])
        returns = metrics.get("episode_returns", [])
        if costs:
            plot_series(
                costs,
                "Training Episode Costs",
                "Cost (lower is better)",
                out_dir / "metrics_episode_costs.png",
                args.smooth,
            )
        if returns:
            plot_series(
                returns,
                "Training Episode Returns",
                "Return (higher is better)",
                out_dir / "metrics_episode_returns.png",
                args.smooth,
            )

    if eval_path.exists():
        eval_data = load_json(eval_path)
        policy_costs = eval_data.get("episode_costs", [])
        baseline_costs = eval_data.get("baseline_costs", [])
        if policy_costs and baseline_costs:
            plot_box(
                {"policy": policy_costs, "baseline": baseline_costs},
                "Eval Cost Distribution",
                "Cost (lower is better)",
                out_dir / "eval_costs_box.png",
            )
            means = {
                "policy": float(np.mean(policy_costs)),
                "baseline": float(np.mean(baseline_costs)),
            }
            plot_bar(
                means,
                "Eval Mean Cost",
                "Mean cost (lower is better)",
                out_dir / "eval_costs_bar.png",
            )

    if diag_path.exists():
        diag = load_json(diag_path)
        episodes = diag.get("episodes", [])
        total_costs = [ep.get("total_cost", 0.0) for ep in episodes]
        step_deltas = []
        comp_sums = {"base_reward": 0.0, "step_penalty": 0.0, "completion_bonus": 0.0, "unreachable_penalty": 0.0}
        comp_count = 0
        for ep in episodes:
            step_deltas.extend(ep.get("step_cost_deltas", []))
            for comp in ep.get("step_reward_components", []):
                for k in comp_sums:
                    comp_sums[k] += float(comp.get(k, 0.0))
                comp_count += 1
        if total_costs:
            plot_hist(
                total_costs,
                "Diagnostics Total Cost Distribution",
                "Total cost",
                out_dir / "diagnostics_total_cost_hist.png",
            )
        if step_deltas:
            plot_hist(
                step_deltas,
                "Diagnostics Step Cost Deltas",
                "Step cost delta",
                out_dir / "diagnostics_step_cost_hist.png",
            )
        if comp_count > 0:
            comp_means = {k: v / comp_count for k, v in comp_sums.items()}
            plot_bar(
                comp_means,
                "Mean Reward Components",
                "Mean value",
                out_dir / "diagnostics_reward_components.png",
            )

    print(f"Plots saved to: {out_dir}")


if __name__ == "__main__":
    main()
