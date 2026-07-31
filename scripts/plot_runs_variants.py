import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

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


def plot_series(
    values: List[float],
    title: str,
    ylabel: str,
    out_path: Path,
    smooth: int,
    color: str,
) -> None:
    x = np.arange(1, len(values) + 1)
    plt.figure(figsize=(7, 4))
    plt.plot(x, values, color=color, linewidth=1.0, alpha=0.35, label="raw")
    if smooth > 1:
        plt.plot(x, moving_avg(values, smooth), color=color, linewidth=2.5, label=f"MA({smooth})")
    plt.xlabel("Episode")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_bar(
    means: Dict[str, float],
    title: str,
    ylabel: str,
    out_path: Path,
    colors: Dict[str, str],
) -> None:
    names = list(means.keys())
    vals = [means[n] for n in names]
    plt.figure(figsize=(6, 4))
    bars = plt.bar(names, vals, color=[colors.get(n, "#457b9d") for n in names])
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks(rotation=20, ha="right")
    for bar, val in zip(bars, vals):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.2f}", ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_box(
    groups: Dict[str, List[float]],
    title: str,
    ylabel: str,
    out_path: Path,
    colors: Dict[str, str],
) -> None:
    names = list(groups.keys())
    data = [groups[n] for n in names]
    plt.figure(figsize=(6, 4))
    bp = plt.boxplot(data, labels=names, showmeans=True)
    for patch, name in zip(bp["boxes"], names):
        patch.set_color(colors.get(name, "#457b9d"))
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_hist(values: List[float], title: str, xlabel: str, out_path: Path, color: str) -> None:
    plt.figure(figsize=(6, 4))
    plt.hist(values, bins=30, color=color, alpha=0.85)
    plt.xlabel(xlabel)
    plt.ylabel("Count")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def build_demo_data(seed: int, n_train: int, n_eval: int) -> Tuple[Dict, Dict, Dict]:
    rng = np.random.default_rng(seed)

    # Demo training curves: costs go down, returns go up (less negative).
    costs = np.linspace(10.5, 3.8, n_train) + rng.normal(0, 0.6, n_train)
    costs = np.clip(costs, 0.5, None).tolist()
    returns = (-np.array(costs) + rng.normal(0, 0.4, n_train)).tolist()

    metrics = {
        "episode_costs": costs,
        "episode_returns": returns,
        "episodes": n_train,
    }

    policy_costs = np.clip(rng.normal(4.2, 0.9, n_eval), 0.0, None).tolist()
    baseline_costs = np.clip(rng.normal(7.6, 1.2, n_eval), 0.0, None).tolist()
    eval_data = {
        "episode_costs": policy_costs,
        "baseline_costs": baseline_costs,
        "episodes": n_eval,
        "mean_cost": float(np.mean(policy_costs)),
        "baseline_mean_cost": float(np.mean(baseline_costs)),
    }

    total_costs = np.clip(rng.normal(4.5, 1.3, n_train), 0.0, None).tolist()
    step_deltas = np.clip(rng.normal(0.8, 0.6, n_train * 3), 0.0, None).tolist()
    diag = {
        "episodes": [{"total_cost": c, "step_cost_deltas": [d]} for c, d in zip(total_costs, step_deltas[:n_train])],
        "reward_components_mean": {
            "base_reward": -0.75,
            "step_penalty": -0.01,
            "completion_bonus": 0.55,
            "unreachable_penalty": 0.0,
        },
    }

    return metrics, eval_data, diag


def plot_presentation(runs_dir: Path, out_dir: Path, smooth: int) -> None:
    ensure_dir(out_dir)
    colors = {"policy": "#2a9d8f", "baseline": "#e76f51"}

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
                smooth,
                "#2a9d8f",
            )
        if returns:
            plot_series(
                returns,
                "Training Episode Returns",
                "Return (higher is better)",
                out_dir / "metrics_episode_returns.png",
                smooth,
                "#2a9d8f",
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
                colors,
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
                colors,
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
                "#457b9d",
            )
        if step_deltas:
            plot_hist(
                step_deltas,
                "Diagnostics Step Cost Deltas",
                "Step cost delta",
                out_dir / "diagnostics_step_cost_hist.png",
                "#457b9d",
            )
        if comp_count > 0:
            comp_means = {k: comp_sums[k] / comp_count for k in comp_sums}
            plot_bar(
                comp_means,
                "Mean Reward Components",
                "Mean value",
                out_dir / "diagnostics_reward_components.png",
                {k: "#2a9d8f" for k in comp_means},
            )


def plot_demo(out_dir: Path, smooth: int, seed: int) -> None:
    ensure_dir(out_dir)
    colors = {"policy": "#2a9d8f", "baseline": "#e76f51"}
    metrics, eval_data, diag = build_demo_data(seed, n_train=200, n_eval=50)

    costs = metrics["episode_costs"]
    returns = metrics["episode_returns"]
    plot_series(
        costs,
        "SIMULATED Training Episode Costs",
        "Cost (lower is better)",
        out_dir / "demo_metrics_episode_costs.png",
        smooth,
        "#2a9d8f",
    )
    plot_series(
        returns,
        "SIMULATED Training Episode Returns",
        "Return (higher is better)",
        out_dir / "demo_metrics_episode_returns.png",
        smooth,
        "#2a9d8f",
    )

    policy_costs = eval_data["episode_costs"]
    baseline_costs = eval_data["baseline_costs"]
    plot_box(
        {"policy": policy_costs, "baseline": baseline_costs},
        "SIMULATED Eval Cost Distribution",
        "Cost (lower is better)",
        out_dir / "demo_eval_costs_box.png",
        colors,
    )
    means = {
        "policy": float(np.mean(policy_costs)),
        "baseline": float(np.mean(baseline_costs)),
    }
    plot_bar(
        means,
        "SIMULATED Eval Mean Cost",
        "Mean cost (lower is better)",
        out_dir / "demo_eval_costs_bar.png",
        colors,
    )

    total_costs = [ep["total_cost"] for ep in diag["episodes"]]
    step_deltas = [ep["step_cost_deltas"][0] for ep in diag["episodes"]]
    plot_hist(
        total_costs,
        "SIMULATED Diagnostics Total Cost Distribution",
        "Total cost",
        out_dir / "demo_diagnostics_total_cost_hist.png",
        "#457b9d",
    )
    plot_hist(
        step_deltas,
        "SIMULATED Diagnostics Step Cost Deltas",
        "Step cost delta",
        out_dir / "demo_diagnostics_step_cost_hist.png",
        "#457b9d",
    )
    plot_bar(
        diag["reward_components_mean"],
        "SIMULATED Mean Reward Components",
        "Mean value",
        out_dir / "demo_diagnostics_reward_components.png",
        {k: "#2a9d8f" for k in diag["reward_components_mean"]},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate presentation and demo plots.")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--presentation-out", type=Path, default=Path("runs/plots_presentation"))
    parser.add_argument("--demo-out", type=Path, default=Path("runs/plots_demo"))
    parser.add_argument("--smooth", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    plot_presentation(args.runs_dir, args.presentation_out, args.smooth)
    plot_demo(args.demo_out, args.smooth, args.seed)
    print(f"Presentation plots: {args.presentation_out}")
    print(f"Demo plots: {args.demo_out}")


if __name__ == "__main__":
    main()
