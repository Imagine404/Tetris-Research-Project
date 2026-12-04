import csv
import statistics
from collections import defaultdict
from pathlib import Path


INPUT_FILE = Path("results/eval_results.csv")
OUTPUT_FILE = Path("results/eval_results_summary.csv")


def mean_sd(values):
    values = [float(value) for value in values]
    mean_value = statistics.mean(values)

    if len(values) > 1:
        sd_value = statistics.stdev(values)
    else:
        sd_value = 0.0

    return round(mean_value, 3), round(sd_value, 3)


with INPUT_FILE.open(newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))


groups = defaultdict(list)

for row in rows:
    groups[row["agent"]].append(row)


summary_fields = [
    "agent",
    "games",
    "mean_pieces",
    "sd_pieces",
    "mean_lines",
    "sd_lines",
    "mean_score",
    "sd_score",
    "mean_tetrises",
    "sd_tetrises",
    "game_over_rate",
    "mean_decision_ms",
]


with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=summary_fields)
    writer.writeheader()

    for agent, agent_rows in groups.items():
        pieces_mean, pieces_sd = mean_sd(
            [row["pieces"] for row in agent_rows]
        )

        lines_mean, lines_sd = mean_sd(
            [row["lines"] for row in agent_rows]
        )

        score_mean, score_sd = mean_sd(
            [row["score"] for row in agent_rows]
        )

        tetrises_mean, tetrises_sd = mean_sd(
            [row["tetrises"] for row in agent_rows]
        )

        game_over_rate = statistics.mean(
            1 if row["game_over"] == "True" else 0
            for row in agent_rows
        )

        decision_time = statistics.mean(
            float(row["mean_ms"])
            for row in agent_rows
        )

        writer.writerow(
            {
                "agent": agent,
                "games": len(agent_rows),
                "mean_pieces": pieces_mean,
                "sd_pieces": pieces_sd,
                "mean_lines": lines_mean,
                "sd_lines": lines_sd,
                "mean_score": score_mean,
                "sd_score": score_sd,
                "mean_tetrises": tetrises_mean,
                "sd_tetrises": tetrises_sd,
                "game_over_rate": round(game_over_rate, 3),
                "mean_decision_ms": round(decision_time, 4),
            }
        )
