"""Combine summary.csv files from several model-seed runs.

The output reports the mean and population standard deviation across
model seeds. It does not compare numerical reward values directly,
because each reward variant uses a different reward scale.
"""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


METRICS = (
    "mean_lines_cleared",
    "mean_pieces_placed",
    "mean_game_score",
    "mean_mean_decision_ms",
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--root",
        type=Path,
        default=Path("results/rl"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="output CSV; default: <root>/combined_summary.csv",
    )

    return parser.parse_args()


def population_sd(values):
    if not values:
        return 0.0

    mean = sum(values) / len(values)

    return math.sqrt(
        sum(
            (value - mean) ** 2
            for value in values
        )
        / len(values)
    )


def read_summary_files(root):
    paths = sorted(
        root.glob("rl_seed*/summary.csv")
    )

    if not paths:
        raise FileNotFoundError(
            "No files matching "
            f"{root / 'rl_seed*/summary.csv'} "
            "were found"
        )

    grouped = defaultdict(list)

    for path in paths:
        with path.open(
            newline="",
            encoding="utf-8",
        ) as stream:
            for row in csv.DictReader(stream):
                row["source_directory"] = (
                    path.parent.name
                )
                grouped[row["variant"]].append(row)

    return paths, grouped


def combine(grouped):
    rows = []

    for variant, entries in grouped.items():
        combined = {
            "variant": variant,
            "num_model_seeds": len(entries),
            "model_seeds": "|".join(
                sorted(
                    {
                        row.get("model_seed", "")
                        for row in entries
                        if row.get("model_seed")
                    }
                )
            ),
        }

        for metric in METRICS:
            values = [
                float(row[metric])
                for row in entries
            ]

            combined[
                f"mean_{metric}"
            ] = sum(values) / len(values)

            combined[
                f"sd_{metric}"
            ] = population_sd(values)

        rows.append(combined)

    return sorted(
        rows,
        key=lambda row: row["variant"],
    )


def write_csv(path, rows):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = list(rows[0])

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()

    paths, grouped = read_summary_files(
        args.root
    )

    rows = combine(grouped)

    output = (
        args.output
        or args.root / "combined_summary.csv"
    )

    write_csv(output, rows)

    print(
        f"Read {len(paths)} model-seed summaries"
    )

    for row in rows:
        print(
            f"{row['variant']}: "
            f"lines="
            f"{row['mean_mean_lines_cleared']:.2f} "
            f"+/- "
            f"{row['sd_mean_lines_cleared']:.2f}, "
            f"score="
            f"{row['mean_mean_game_score']:.1f} "
            f"+/- "
            f"{row['sd_mean_game_score']:.1f}"
        )

    print(f"Saved {output}")


if __name__ == "__main__":
    main()