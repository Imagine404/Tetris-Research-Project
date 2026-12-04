import csv
import glob
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")            # write PNGs without opening a window
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter

RESULTS = Path("results")
FIGURES = Path("figures")

BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#1d9e75"   # categorical slots 1-3
TEXT, MUTED, GRID = "#222222", "#6b6b6b", "#e4e4e4"
WITHOUT, WITH = BLUE, ORANGE

# Methods in display order: (label, agents without the well, agents with the well).
# Kate's three RL models are pooled into one "without well" group.
# METHODS = [
#     ("Greedy\n(Lee)", ["greedy_lee"], ["greedy_lee_well"]),
#     ("Greedy\n(GA)", ["greedy_ga"], ["greedy_ga_well"]),
#     ("RL", ["rl_kate_s123", "rl_kate_s456", "rl_kate_s789"], ["rl_well"]),
#     ("Search\n(Felix)", ["search_ga"], ["search_ga_well"]),
#     ("Hybrid\n(search + RL)", ["hybrid_kate"], ["hybrid_well"]),
# ]
METHODS = [
    ("Feature baseline", ["greedy_lee"], ["greedy_lee_well"]),
    ("Genetic heuristic", ["greedy_ga"], ["greedy_ga_well"]),
    ("RL", ["rl_kate_s123", "rl_kate_s456", "rl_kate_s789"], ["rl_well"]),
    ("Search-based agent", ["search_ga"], ["search_ga_well"]),
]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    out = FIGURES / name
    fig.savefig(out)
    plt.close(fig)
    print(f"saved {out}")


def metric(row, key):
    if key == "points_per_line":
        lines = float(row["lines"])
        return float(row["score"]) / lines if lines else 0.0
    return float(row[key])


def grouped(rows):
    """[(label, rows without well, rows with well)] for methods that have any results."""
    out = []
    for label, without, with_ in METHODS:
        a = [r for r in rows if r["agent"] in without]
        b = [r for r in rows if r["agent"] in with_]
        if a or b:
            out.append((label, a, b))
    return out


def log_if_wide(ax, values):
    values = [v for v in values if v > 0]
    if values and max(values) > 10 * min(values):
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())


def well_comparison(rows):
    groups = grouped(rows)
    if not groups:
        print("skip well comparison: no known agents in eval_results.csv")
        return
    cap = int(rows[0]["max_pieces"])
    panels = [("score", "Score (NES points)"),
              ("pieces", "Pieces placed (survival)"),
              ("tetrises", "Tetrises per game"),
              ("points_per_line", "Points per line cleared"),
              ("mean_ms", "Decision time (ms per move)")]
    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 3.1 * len(panels)))
    width = 0.36
    for ax, (key, title) in zip(axes, panels):
        all_vals = []
        for i, (label, without, with_) in enumerate(groups):
            for offset, games, color in [(-width / 2, without, WITHOUT), (width / 2, with_, WITH)]:
                if not games:
                    continue
                vals = [metric(r, key) for r in games]
                all_vals += vals
                mean = statistics.mean(vals)
                sd = statistics.stdev(vals) if len(vals) > 1 else 0
                x = i + offset
                ax.bar(x, mean, width=width - 0.04, color=color, zorder=2)
                ax.errorbar(x, mean, yerr=sd, color=TEXT, capsize=3, linewidth=1, zorder=3)
                jitter = [x + 0.12 * (((k * 7) % 11) / 10 - 0.5) for k in range(len(vals))]
                ax.scatter(jitter, vals, s=6, color=MUTED, alpha=0.5, zorder=4, linewidths=0)
        if key == "pieces":
            ax.axhline(cap, color=GREEN, linestyle="--", linewidth=1.5, zorder=1)
            ax.text(-0.45, cap, f"piece cap ({cap})", color=TEXT,
                    ha="left", va="bottom", fontsize=9)
        if key == "mean_ms":
            log_if_wide(ax, all_vals)
        ax.set_title(title, loc="left", color=TEXT, fontsize=11)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([g[0] for g in groups], fontsize=9)
    axes[0].legend(handles=[Patch(color=WITHOUT, label="Four-feature representation"),
                            Patch(color=WITH, label="Well-aware representation")],
                   frameon=False, loc="upper left", bbox_to_anchor=(0, 1.32), ncol=2)
    n = len({r["seed"] for r in rows})
    fig.suptitle(f"Comparison of four-feature and well-aware representations, {n} held-out test seeds "
                 f"(bars = mean, lines = ±1 SD, dots = individual games)",
                 x=0.01, ha="left", color=TEXT, fontsize=12, y=1.0)
    fig.tight_layout()
    save(fig, "well_comparison.png")

def distributions(rows):
    groups = grouped(rows)
    if not groups:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, (key, title) in zip(axes, [("score", "Score per game"), ("pieces", "Pieces placed per game")]):
        data, positions, colors = [], [], []
        for i, (label, without, with_) in enumerate(groups):
            for offset, games, color in [(-0.2, without, WITHOUT), (0.2, with_, WITH)]:
                if games:
                    data.append([metric(r, key) for r in games])
                    positions.append(i + offset)
                    colors.append(color)
        box = ax.boxplot(data, positions=positions, widths=0.32, patch_artist=True,
                         medianprops={"color": TEXT}, flierprops={"markersize": 3})
        for patch, color in zip(box["boxes"], colors):
            patch.set_facecolor(color)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([g[0] for g in groups], fontsize=8.5)
        ax.set_title(title, loc="left", color=TEXT)
    axes[0].legend(handles=[Patch(color=WITHOUT, label="Four-feature representation"), Patch(color=WITH, label="Well-aware representation")],
                   frameon=False, loc="upper left")
    fig.suptitle("Distribution of results across test games (box = middle 50%, line = median)",
                 x=0.01, ha="left", color=TEXT, fontsize=12)
    fig.tight_layout()
    save(fig, "distributions.png")

def rl_seeds(rows):
    seeds = [s for s in ("123", "456", "789") if any(r["agent"] == f"rl_kate_s{s}" for r in rows)]
    if not seeds:
        print("skip RL seeds: no rl_kate_s* results")
        return
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, (key, title) in zip(axes, [("lines", "Lines cleared"), ("pieces", "Pieces placed"),
                                       ("score", "Score")]):
        for i, s in enumerate(seeds):
            vals = [metric(r, key) for r in rows if r["agent"] == f"rl_kate_s{s}"]
            sd = statistics.stdev(vals) if len(vals) > 1 else 0
            ax.errorbar(i, statistics.mean(vals), yerr=sd, fmt="o", color=WITHOUT,
                        capsize=4, markersize=7, linewidth=1.5)
        ax.set_xticks(range(len(seeds)))
        ax.set_xticklabels([f"model seed {s}" for s in seeds], fontsize=9)
        ax.set_title(title, loc="left", color=TEXT)
    fig.suptitle("Four-feature reinforcement-learning agent: mean ± 1 SD for each model seed",
                 x=0.01, ha="left", color=TEXT, fontsize=12)
    fig.tight_layout()
    save(fig, "rl_seeds.png")


def reward_variants(rows):
    variants = ["linear_lines", "nes_scaled", "linear_plus_survival",
                "nes_survival_terminal", "linear_safety_shaping"]
    found = [v for v in variants if any(r["agent"].startswith(f"kate_pilot_{v}_") for r in rows)]
    if not found:
        return                      # pilot models are only evaluated when asked for
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, (key, title) in zip(axes, [("lines", "Lines cleared"), ("pieces", "Pieces placed")]):
        for i, v in enumerate(found):
            vals = [metric(r, key) for r in rows if r["agent"].startswith(f"kate_pilot_{v}_")]
            sd = statistics.stdev(vals) if len(vals) > 1 else 0
            ax.bar(i, statistics.mean(vals), width=0.55, color=WITHOUT, zorder=2)
            ax.errorbar(i, statistics.mean(vals), yerr=sd, color=TEXT, capsize=4, linewidth=1, zorder=3)
        ax.set_xticks(range(len(found)))
        ax.set_xticklabels([v.replace("_", "\n") for v in found], fontsize=8.5)
        ax.set_title(title, loc="left", color=TEXT)
    fig.suptitle("Comparison of five reward-function variants",
                 x=0.01, ha="left", color=TEXT, fontsize=12)
    fig.tight_layout()
    save(fig, "reward_variants.png")

def ga_progress():
    logs = {}
    for tag in ["nowell", "well"]:
        files = sorted(glob.glob(str(RESULTS / f"*-genetic-{tag}.csv")))
        if files:
            logs[tag] = files[-1]          # newest run for each setting
    if not logs:
        print("skip GA progress: no results/*-genetic-*.csv found")
        return
    fig, axes = plt.subplots(1, len(logs), figsize=(5.5 * len(logs), 4), squeeze=False)
    for ax, (tag, path) in zip(axes[0], logs.items()):
        rows = read_csv(path)
        gens = sorted({int(r["generation"]) for r in rows})
        best = [max(float(r["fitness"]) for r in rows if int(r["generation"]) == g) for g in gens]
        mean = [statistics.mean(float(r["fitness"]) for r in rows if int(r["generation"]) == g)
                for g in gens]
        ax.plot(gens, best, color=BLUE, linewidth=2, marker="o", markersize=5, label="best")
        ax.plot(gens, mean, color=ORANGE, linewidth=2, marker="o", markersize=5, label="population mean")
        ax.set_title("Without the well feature" if tag == "nowell" else "With the well-aware representation",
                     loc="left", color=TEXT)
        ax.set_xlabel("Generation")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylabel("Fitness (mean score, 5 seeds × 500 pieces)")
        ax.legend(frameon=False)
    fig.tight_layout()
    out = FIGURES / "ga_progress.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"saved {out}")


def moving_average(values, window=50):
    return [statistics.mean(values[max(0, i - window + 1):i + 1]) for i in range(len(values))]


def rl_training():
    ours = RESULTS / "rl_training_log.csv"
    kate = sorted(glob.glob(str(RESULTS / "kate" / "training_seed*.csv")))
    if not ours.exists() and not kate:
        print("skip RL training: no training logs found")
        return
    panels = int(ours.exists()) + int(bool(kate))
    fig, axes = plt.subplots(1, panels, figsize=(6.5 * panels, 4.2), squeeze=False)
    axes = list(axes[0])
    if ours.exists():
        ax = axes.pop(0)
        rows = read_csv(ours)
        ax.plot(range(1, len(rows) + 1), moving_average([float(r["pieces"]) for r in rows]),
                color=ORANGE, linewidth=2, label="training games (with exploration)")
        val = [(int(r["episode"]), float(r["val_pieces"])) for r in rows if r.get("val_pieces")]
        if val:
            ax.plot([e for e, _ in val], [v for _, v in val], color=BLUE, linewidth=2,
                    marker="o", markersize=4, label="validation (no exploration)")
        ax.set_title("Well-aware RL agent", loc="left", color=TEXT)
        ax.set_xlabel("Training episode")
        ax.set_ylabel("Pieces placed (50-episode average)")
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    if kate:
        ax = axes.pop(0)
        for path, color in zip(kate, [BLUE, ORANGE, GREEN]):
            rows = read_csv(path)
            seed = Path(path).stem.replace("training_seed", "")
            ax.plot(range(1, len(rows) + 1), moving_average([float(r["pieces_placed"]) for r in rows]),
                    color=color, linewidth=2, label=f"model seed {seed}")
        ax.set_title("Four-feature RL agent, three model seeds",
                     loc="left", color=TEXT)
        ax.set_xlabel("Training episode")
        ax.set_ylabel("Pieces placed (50-episode average)")
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    fig.tight_layout()
    save(fig, "rl_training.png")


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    path = RESULTS / "eval_results.csv"
    if path.exists():
        rows = read_csv(path)
        well_comparison(rows)
        distributions(rows)
        rl_seeds(rows)
        reward_variants(rows)
    else:
        print(f"skip evaluation figures: {path} not found")
    ga_progress()
    rl_training()