"""Create figures for the reinforcement-learning results.

Expected project layout:

    results/rl/combined_summary.csv
    results/rl/final/combined_summary.csv
    results/rl/final/rl_seed123/summary.csv
    results/rl/final/rl_seed123/training_episodes.csv
    results/rl/final/rl_seed123/evaluation_episodes.csv

The script reads existing CSV files and does not retrain the agent.
"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_ROOT = PROJECT_ROOT / "results" / "rl"
FINAL_ROOT = RESULTS_ROOT / "final"
FIGURES_ROOT = RESULTS_ROOT / "figures"


COLORS = {
    "linear_lines": "#4C78A8",
    "nes_scaled": "#F58518",
    "linear_plus_survival": "#54A24B",
    "nes_survival_terminal": "#E45756",
    "linear_safety_shaping": "#B279A2",
    "random_baseline": "#9D9D9D",
}


LABELS = {
    "linear_lines": "Linear lines",
    "nes_scaled": "NES scaled",
    "linear_plus_survival": "Linear + survival",
    "nes_survival_terminal": "NES + survival",
    "linear_safety_shaping": "Safety shaping",
    "random_baseline": "Random baseline",
}


def read_csv(path):
    """Read a CSV file and return a list of dictionaries."""
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def number(row, key, default=np.nan):
    """Convert a CSV value to float."""
    value = row.get(key, "")

    if value in (None, ""):
        return default

    return float(value)


def require_file(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Required file was not found: {path}\n"
            "Check that the results folders have the expected structure."
        )


def save_figure(fig, filename):
    FIGURES_ROOT.mkdir(parents=True, exist_ok=True)

    path = FIGURES_ROOT / filename

    fig.tight_layout()
    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved {path}")


def plot_reward_comparison():
    """Plot the five reward variants from the pilot comparison."""
    path = RESULTS_ROOT / "combined_summary.csv"

    require_file(path)

    rows = read_csv(path)

    rows = [
        row
        for row in rows
        if row["variant"] != "random_baseline"
    ]

    names = [
        row["variant"]
        for row in rows
    ]

    x = np.arange(len(names))

    labels = [
        LABELS.get(name, name)
        for name in names
    ]

    colors = [
        COLORS.get(name, "#4C78A8")
        for name in names
    ]

    lines = [
        number(row, "mean_mean_lines_cleared")
        for row in rows
    ]

    lines_sd = [
        number(row, "sd_mean_lines_cleared")
        for row in rows
    ]

    scores = [
        number(row, "mean_mean_game_score")
        for row in rows
    ]

    scores_sd = [
        number(row, "sd_mean_game_score")
        for row in rows
    ]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 5),
    )

    axes[0].bar(
        x,
        lines,
        yerr=lines_sd,
        color=colors,
        capsize=4,
    )

    axes[0].set_title(
        "Reward comparison: cleared lines"
    )

    axes[0].set_ylabel(
        "Mean cleared lines"
    )

    axes[0].set_xticks(
        x,
        labels,
        rotation=25,
        ha="right",
    )

    axes[0].grid(
        axis="y",
        alpha=0.25,
    )

    axes[1].bar(
        x,
        scores,
        yerr=scores_sd,
        color=colors,
        capsize=4,
    )

    axes[1].set_title(
        "Reward comparison: game score"
    )

    axes[1].set_ylabel(
        "Mean game score"
    )

    axes[1].set_xticks(
        x,
        labels,
        rotation=25,
        ha="right",
    )

    axes[1].grid(
        axis="y",
        alpha=0.25,
    )

    fig.suptitle(
        "Comparison of five reward functions",
        fontsize=14,
    )

    save_figure(
        fig,
        "reward_comparison.png",
    )


def plot_final_vs_random():
    """Compare the final learned policy with the random baseline."""
    path = FINAL_ROOT / "combined_summary.csv"

    require_file(path)

    rows = read_csv(path)

    order = [
        "linear_plus_survival",
        "random_baseline",
    ]

    rows_by_name = {
        row["variant"]: row
        for row in rows
    }

    rows = [
        rows_by_name[name]
        for name in order
        if name in rows_by_name
    ]

    labels = [
        LABELS.get(
            row["variant"],
            row["variant"],
        )
        for row in rows
    ]

    x = np.arange(len(rows))

    colors = [
        COLORS.get(
            row["variant"],
            "#4C78A8",
        )
        for row in rows
    ]

    metrics = [
        (
            "mean_mean_lines_cleared",
            "sd_mean_lines_cleared",
            "Cleared lines",
        ),
        (
            "mean_mean_pieces_placed",
            "sd_mean_pieces_placed",
            "Pieces placed",
        ),
        (
            "mean_mean_game_score",
            "sd_mean_game_score",
            "Game score",
        ),
    ]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(14, 4.8),
    )

    for axis, (
        mean_key,
        sd_key,
        title,
    ) in zip(axes, metrics):
        means = [
            number(row, mean_key)
            for row in rows
        ]

        errors = [
            number(row, sd_key)
            for row in rows
        ]

        axis.bar(
            x,
            means,
            yerr=errors,
            color=colors,
            capsize=4,
        )

        axis.set_title(title)

        axis.set_xticks(
            x,
            labels,
            rotation=20,
            ha="right",
        )

        axis.grid(
            axis="y",
            alpha=0.25,
        )

    fig.suptitle(
        "Final RL agent versus random baseline",
        fontsize=14,
    )

    save_figure(
        fig,
        "final_vs_random.png",
    )


def read_final_seed_summaries():
    summaries = []

    for path in sorted(
        FINAL_ROOT.glob(
            "rl_seed*/summary.csv"
        )
    ):
        rows = read_csv(path)

        for row in rows:
            if row["variant"] == "linear_plus_survival":
                summaries.append(row)

    if not summaries:
        raise FileNotFoundError(
            f"No final seed summaries found under {FINAL_ROOT}"
        )

    return summaries


def plot_seed_stability():
    """Plot final performance for model seeds 123, 456, and 789."""
    rows = sorted(
        read_final_seed_summaries(),
        key=lambda row: int(row["model_seed"]),
    )

    seeds = [
        row["model_seed"]
        for row in rows
    ]

    x = np.arange(len(seeds))

    metrics = [
        (
            "mean_lines_cleared",
            "std_lines_cleared",
            "Cleared lines",
        ),
        (
            "mean_pieces_placed",
            "std_pieces_placed",
            "Pieces placed",
        ),
        (
            "mean_game_score",
            "std_game_score",
            "Game score",
        ),
    ]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(14, 4.8),
    )

    for axis, (
        mean_key,
        sd_key,
        title,
    ) in zip(axes, metrics):
        means = [
            number(row, mean_key)
            for row in rows
        ]

        errors = [
            number(row, sd_key)
            for row in rows
        ]

        axis.errorbar(
            x,
            means,
            yerr=errors,
            marker="o",
            linewidth=2,
            capsize=4,
            color=COLORS[
                "linear_plus_survival"
            ],
        )

        axis.set_title(title)
        axis.set_xlabel("Model seed")

        axis.set_xticks(
            x,
            seeds,
        )

        axis.grid(alpha=0.25)

    fig.suptitle(
        "Final-agent performance across model seeds",
        fontsize=14,
    )

    save_figure(
        fig,
        "seed_stability.png",
    )


def moving_average(values, window=50):
    values = np.asarray(
        values,
        dtype=float,
    )

    if len(values) == 0:
        return values

    window = min(
        window,
        len(values),
    )

    kernel = np.ones(window) / window

    return np.convolve(
        values,
        kernel,
        mode="valid",
    )


def read_training_runs():
    runs = []

    for path in sorted(
        FINAL_ROOT.glob(
            "rl_seed*/training_episodes.csv"
        )
    ):
        rows = read_csv(path)

        if not rows:
            continue

        model_seed = rows[0].get(
            "model_seed",
            path.parent.name,
        )

        runs.append(
            (
                str(model_seed),
                rows,
            )
        )

    if not runs:
        raise FileNotFoundError(
            f"No final training files found under {FINAL_ROOT}"
        )

    return runs


def plot_learning_curves():
    """Plot moving averages of training metrics for all final seeds."""
    runs = read_training_runs()

    metrics = [
        (
            "lines_cleared",
            "Cleared lines",
        ),
        (
            "pieces_placed",
            "Pieces placed",
        ),
        (
            "episode_reward",
            "Episode reward",
        ),
        (
            "mean_td_loss",
            "Mean TD loss",
        ),
    ]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13, 9),
    )

    axes = axes.ravel()

    for axis, (
        key,
        title,
    ) in zip(axes, metrics):
        for model_seed, rows in runs:
            values = [
                number(row, key)
                for row in rows
            ]

            smoothed = moving_average(
                values,
                window=50,
            )

            episodes = np.arange(
                50,
                50 + len(smoothed),
            )

            axis.plot(
                episodes,
                smoothed,
                linewidth=1.8,
                label=f"seed {model_seed}",
            )

        axis.set_title(title)
        axis.set_xlabel("Training episode")
        axis.grid(alpha=0.25)
        axis.legend()

    fig.suptitle(
        "Training progress using a 50-episode moving average",
        fontsize=14,
    )

    save_figure(
        fig,
        "learning_curves.png",
    )


def plot_evaluation_distributions():
    """Plot evaluation distributions for lines and scores."""
    data = []
    labels = []

    for path in sorted(
        FINAL_ROOT.glob(
            "rl_seed*/evaluation_episodes.csv"
        )
    ):
        rows = [
            row
            for row in read_csv(path)
            if row.get("variant")
            == "linear_plus_survival"
        ]

        if not rows:
            continue

        labels.append(
            path.parent.name.replace(
                "rl_seed",
                "seed ",
            )
        )

        data.append(
            {
                "lines": [
                    number(
                        row,
                        "lines_cleared",
                    )
                    for row in rows
                ],
                "score": [
                    number(
                        row,
                        "game_score",
                    )
                    for row in rows
                ],
            }
        )

    if not data:
        raise FileNotFoundError(
            f"No final evaluation files found under {FINAL_ROOT}"
        )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 5),
    )

    axes[0].boxplot(
        [
            item["lines"]
            for item in data
        ],
        tick_labels=labels,
        patch_artist=True,
    )

    axes[0].set_title(
        "Evaluation distribution: cleared lines"
    )

    axes[0].set_ylabel(
        "Cleared lines per episode"
    )

    axes[0].grid(
        axis="y",
        alpha=0.25,
    )

    axes[1].boxplot(
        [
            item["score"]
            for item in data
        ],
        tick_labels=labels,
        patch_artist=True,
    )

    axes[1].set_title(
        "Evaluation distribution: game score"
    )

    axes[1].set_ylabel(
        "Game score per episode"
    )

    axes[1].grid(
        axis="y",
        alpha=0.25,
    )

    fig.suptitle(
        "Distribution of final evaluation outcomes",
        fontsize=14,
    )

    save_figure(
        fig,
        "evaluation_distributions.png",
    )


def main():
    plot_reward_comparison()
    plot_final_vs_random()
    plot_seed_stability()
    plot_learning_curves()
    plot_evaluation_distributions()

    print(
        f"All figures were saved under {FIGURES_ROOT}"
    )


if __name__ == "__main__":
    main()