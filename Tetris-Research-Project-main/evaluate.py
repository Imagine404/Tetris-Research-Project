# Shared evaluation script to help write results
# every agent plays the same held-out seeds
# with the same piece caps and every result will go into the same CSV

import argparse
import csv
import statistics
import json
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
MAX_PIECES = 5000

def make_greedy_agent(weights, use_well):
    from sim_play import score

    def agent(board, placements, current_piece, next_piece):
        features.USE_WELL_BUMPINESS = use_well
        return max(placements, key=lambda p: score(p, weights))
    return agent

def load_rl_config():
#Settings saved by train_rl.py next to the model (well setting, gamma).
    return json.loads(Path("models/value_net_config.json").read_text())


def make_rl_agent(model_path, use_well, gamma):
    import torch
    from rl_env import RewardConfig
    from value_net import load_model, scaled_features

    net = load_model(model_path)
    reward = RewardConfig()
    with torch.no_grad():                      
        net(torch.zeros(1, features.num_features))

    def agent(board, placements, current_piece, next_piece):
        features.USE_WELL_BUMPINESS = use_well
        # score every candidate in one forward pass
        x = torch.from_numpy(np.stack([scaled_features(p[2]) for p in placements]))
        with torch.no_grad():
            values = net(x).numpy()
        totals = [reward.calculate(p[3], False) + gamma * v
                  for p, v in zip(placements, values)]
        return placements[int(np.argmax(totals))]
    return agent

#felix beamsearch
def make_felix_agent(weights, use_well):
    import evaluationPlanning as ep
    from sim_play import LINES_WEIGHT

    weights = np.asarray(weights)
    scaled_lines = [LINES_WEIGHT * v for v in LINES_SCORES]

    def agent(board, placements, current_piece, next_piece):
        features.USE_WELL_BUMPINESS = use_well
        ep.LINES_SCORES = scaled_lines
        target = ep.planPlacement(board, current_piece, nextPieces=(next_piece,), weights=weights)
        return next(p for p in placements if ep.getTargetPose(board, current_piece, p[0], p[1]) == target)
    return agent
    
def make_stephen_hybrid():
    import torch
    from lookahead_search import fast_board_features, make_hybrid_agent
    from rl_env import RewardConfig
    from value_net import FEATURE_SCALE, load_model

    config = load_rl_config()
    use_well = config["USE_WELL_BUMPINESS"]
    net = load_model("models/value_net.pt")
    reward = RewardConfig()

    def values_fn(boards):
        x = np.stack([fast_board_features(b, use_well) for b in boards]) / FEATURE_SCALE
        with torch.no_grad():
            return net(torch.from_numpy(x.astype(np.float32))).numpy()
    return make_hybrid_agent(values_fn, lambda lines: reward.calculate(lines, False),
                             config["GAMMA"])


def make_kate_hybrid(model_path, variant="linear_plus_survival"):
    import torch
    from kate_rl import KATE_FEATURE_SCALE, KATE_GAMMA, KATE_VARIANTS, load_kate_net
    from lookahead_search import fast_board_features, make_hybrid_agent

    net = load_kate_net(model_path)
    v = KATE_VARIANTS[variant]

    def values_fn(boards):   
        x = np.stack([fast_board_features(b, False)[:4] for b in boards]) / KATE_FEATURE_SCALE
        with torch.no_grad():
            return net(torch.from_numpy(x.astype(np.float32))).numpy()
    return make_hybrid_agent(values_fn, lambda lines: v["placement"] + v["lines"][lines],
                             KATE_GAMMA)

def ga_weights(tag):
    return np.array(json.loads(Path(f"results/ga_best_{tag}.json").read_text())["weights"])


# ---------------------------------------------------------------------------
# Agent list. Each entry: name -> (function that builds the agent, run by default?)
# Agents are only built when they run, and skipped with a message if their
# files (GA weights, models) don't exist yet.
#   "without well" = original 4 features (right-column weight 0, original bumpiness)
#   "with well"    = 5 features with the well-aware bumpiness
# ---------------------------------------------------------------------------
LEE = np.array([-0.51, -0.36, -0.18, 0.0, 0.0])
KATE_SEEDS = (123, 456, 789)
KATE_HYBRID_SEED = 456   # middle of her three final models, so the choice isn't cherry-picked


def agent_registry():
    from kate_rl import KATE_VARIANTS, make_kate_agent

    reg = {
        # greedy, one piece
        "greedy_lee":      (lambda: make_greedy_agent(LEE, use_well=False), True),
        "greedy_lee_well": (lambda: make_greedy_agent(LEE, use_well=True), True),
        "greedy_ga":       (lambda: make_greedy_agent(ga_weights("nowell"), use_well=False), True),
        "greedy_ga_well":  (lambda: make_greedy_agent(ga_weights("well"), use_well=True), True),
        # RL, one piece: ours (with well)
        "rl_well": (lambda: make_rl_agent("models/value_net.pt",
                                          load_rl_config()["USE_WELL_BUMPINESS"],
                                          load_rl_config()["GAMMA"]), True),
    }
    # RL, one piece: Kate's three final models (without well)
    for s in KATE_SEEDS:
        reg[f"rl_kate_s{s}"] = (lambda s=s: make_kate_agent(f"models/kate/final_seed{s}.pt"), True)
    reg.update({
        # lookahead search: Felix's own code, two pieces, same scoring as the GA greedy agents
        "search_ga":      (lambda: make_felix_agent(ga_weights("nowell"), use_well=False), True),
        "search_ga_well": (lambda: make_felix_agent(ga_weights("well"), use_well=True), True),
        # hybrid: Felix's search algorithm scored by a value network
        "hybrid_kate": (lambda: make_kate_hybrid(f"models/kate/final_seed{KATE_HYBRID_SEED}.pt"), True),
        "hybrid_well": (make_stephen_hybrid, True),
    })
    # Kate's 5 pilot reward variants (200 episodes each): only run when named with --agents
    for variant in KATE_VARIANTS:
        for s in KATE_SEEDS:
            reg[f"kate_pilot_{variant}_s{s}"] = (
                lambda v=variant, s=s: make_kate_agent(f"models/kate/pilot_seed{s}_{v}.pt", v), False)
    return reg

def run_game(agent, seed, max_pieces=MAX_PIECES):
    board = np.zeros((ROWS, COLS), dtype = int)
    seq = PieceSequence(seed)
    pieces = lines = score = tetrises = 0
    decision_ms = []
    if hasattr(agent, "reset"):
        agent.reset(seed)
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
    print(f"\n{'agent':24}{'games':>6}{'pieces':>16}{'lines':>16}"          # 18 -> 24
          f"{'score':>20}{'tetrises':>10}{'ms/move':>9}")
    for name in dict.fromkeys(r["agent"] for r in rows):
        mine = [r for r in rows if r["agent"] == name]

        def mean_sd(key):
            vals = [float(r[key]) for r in mine]
            sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
            return f"{statistics.mean(vals):.0f} ± {sd:.0f}"

        print(f"{name:24}{len(mine):>6}{mean_sd('pieces'):>16}{mean_sd('lines'):>16}"
              f"{mean_sd('score'):>20}{statistics.mean(float(r['tetrises']) for r in mine):>10.1f}"
              f"{statistics.mean(float(r['mean_ms']) for r in mine):>9.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agents", nargs="*", help="names to run (default: every default agent)")
    parser.add_argument("--list", action="store_true", help="list agent names and exit")
    parser.add_argument("--num-seeds", type=int, default=len(TEST_SEEDS))
    parser.add_argument("--max-pieces", type=int, default=MAX_PIECES)
    parser.add_argument("--output", type=Path, default=Path("results/eval_results.csv"))
    parser.add_argument("--append", action="store_true",
                        help="keep other agents' rows already in the output file")
    args = parser.parse_args()

    registry = agent_registry()
    if args.list:
        for name, (_, default) in registry.items():
            print(f"{name}{'' if default else '   (only with --agents)'}")
        return
    names = args.agents or [n for n, (_, default) in registry.items() if default]
    unknown = [n for n in names if n not in registry]
    if unknown:
        parser.error(f"unknown agent(s): {unknown}; see --list")
    seeds = list(TEST_SEEDS)[:args.num_seeds]

    rows = []
    for name in names:
        try:
            agent = registry[name][0]()
        except FileNotFoundError as err:
            print(f"skipping {name}: missing file ({err.filename})")
            continue
        start = time.perf_counter()
        for seed in seeds:
            row = {"agent": name, "max_pieces": args.max_pieces,
                   **run_game(agent, seed, args.max_pieces)}
            rows.append(row)
            print(f"{name} seed {seed}: {row['pieces']} pieces, {row['lines']} lines, "
                  f"{row['score']} points, {row['mean_ms']:.2f} ms/move")
        print(f"-- {name} done in {(time.perf_counter() - start) / 60:.1f} min")

    if not rows:
        print("nothing was run")
        return
    # with --append, keep earlier rows for agents that weren't rerun
    if args.append and args.output.exists():
        with args.output.open(newline="") as f:
            old = [r for r in csv.DictReader(f) if r["agent"] not in names]
        rows = old + rows
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[-1]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} games to {args.output}")
    summarize(rows)

if __name__ == "__main__":
    main()
