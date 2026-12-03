# Shared evaluation script to help write results
# every agent plays the same held-out seeds
# with the same piece caps and every result will go into the same CSV

import argparse
import csv
import statistics
import time
from pathlib import Path

import numpy as np

import features
from tetris_sim import COLS, ROWS, LINES_SCORES, PieceSequence, get_placements

# Seeds. our holdout seeds are only ever used here never during training
# GA fitness seeds: 0-99
# RL validation seeds: 0-4
# RL trianing seeds: 100_000 +
# TEST seeds (here): 1000 - 1029

TEST_SEEDS = range(1000, 1030)
MAX_PIECES = 2000

def make_greedy_agent(weights, use_well):
    from sim_play import score

    def agent(board, placements, current_piece, next_piece):
        features.USE_WELL_BUMPINESS = use_well
        return max(placements, key=lambda p: score(p, weights))
    return agent

def make_rl_agent(model_path, use_well):
    import torch
    from rl_env import RewardConfig
    from train_rl import GAMMA
    from value_net import load_model, scaled_features

    net = load_model(model_path)
    reward = RewardConfig()
    with torch.no_grad():
        net(torch.zeros(1, features.num_features))

    def agent(board, placements, current_piece, next_piece):
        features.USE_WELL_BUMPINESS = use_well
        x = torch.from_numpy(np.stack([scaled_features(p[2]) for p in placements]))
        with torch.no_grad():
            values = net(x).numpy()
        totals = [reward.calcualte(p[3], False) + GAMMA * v
            for p, v in zip(placements, values)]
        return placements[int(np.argmax(totals))]
    return agent

def build_agents():
    lee = np.array([-.51, -0.36, -0.18, 0.0, 0.0])
    agents = {
        "greedy_lee": make_greedy_agent(lee, use_well=False),
        "greedy_lee_well": make_greedy_agent(lee, use_well=True),
    }

    # RL agent is only added if a trained 5- feature model exists
    model = Path("models/value_net.pt")
    try:
        agents["rl"] = make_rl_agent(model, use_well=True)
    except Exception as err:
        print(f"skipping rl agent ({model}): {type(err).__name__}")
    return agents



# play one game measure it

def run_game(agent, seed, max_pieces=MAX_PIECES):
    board = np.zeros((ROWS, COLS), dtype = int)
    seq = PieceSequence(seed)
    pieces = lines = score = tetrises = 0
    decision_ms = []
    game_over = False

    while pieces < max_pieces:
        placements = get_placements(board, seq.current)
        if not placements:
            game_over = True
            break
        start =time.perf_counter()
        orient, x, board, cleared = agent(board, placements, seq.current, seq.next)
        decision_ms.append((time.perf_counter() - start) * 1000)

        pieces += 1
        lines += cleared
        score += LINES_SCORES[cleared]
        tetrises += cleared == 4
        seq.advance()
    return {
        "seed": seed,
        "pieces": pieces,
        "lines": lines,
        "score": score,
        "tetrises": tetrises,
        "game_over": game_over,
        "mean_ms": round(statistics.mean(decision_ms), 4) if decision_ms else 0.0,
        "max_ms": round(max(decision_ms), 4) if decision_ms else 0.0,
    }

def summarize(rows):
    print(f"\n{'agent':18}{'games':>6}{'pieces':>16}{'lines':>16}"
          f"{'score':>20}{'tetrises':>10}{'ms/move':>9}")
    for name in dict.fromkeys(r["agent"] for r in rows):
        mine = [r for r in rows if r["agent"] == name]

        def mean_sd(key):
            vals = [r[key] for r in mine]
            sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
            return f"{statistics.mean(vals):.0f} ± {sd:.0f}"

        print(f"{name:18}{len(mine):>6}{mean_sd('pieces'):>16}{mean_sd('lines'):>16}"
              f"{mean_sd('score'):>20}{statistics.mean(r['tetrises'] for r in mine):>10.1f}"
              f"{statistics.mean(r['mean_ms'] for r in mine):>9.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agents", nargs="*", help="names to run (default: all)")
    parser.add_argument("--num-seeds", type=int, default=len(TEST_SEEDS))
    parser.add_argument("--max-pieces", type=int, default=MAX_PIECES)
    parser.add_argument("--output", type=Path, default=Path("results/eval_results.csv"))
    args = parser.parse_args()

    agents = build_agents()
    names = args.agents or list(agents)
    seeds = list(TEST_SEEDS)[:args.num_seeds]

    rows = []
    for name in names:
        for seed in seeds:
            row = {"agent": name, "max_pieces": args.max_pieces,
                   **run_game(agents[name], seed, args.max_pieces)}
            rows.append(row)
            print(f"{name} seed {seed}: {row['pieces']} pieces, {row['lines']} lines, "
                  f"{row['score']} points, {row['mean_ms']:.2f} ms/move")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} games to {args.output}")
    summarize(rows)


if __name__ == "__main__":
    main()
