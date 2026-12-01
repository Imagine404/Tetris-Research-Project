"""Train and evaluate the Tetris value-learning agent.

The script supports two modes:

* controlled comparison of all five reward functions;
* a longer final run of one selected reward function using --variants.

The learner is a neural value function trained with semi-gradient TD(0).
The network evaluates the board after each possible placement, and the agent
chooses the placement with the largest immediate-reward-plus-value score.
"""

import argparse
import csv
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rl_env import TetrisRLEnv, reward_variants
from tetris_sim import get_placements
from value_net import ValueNet, scaled_features, save_model


LINE_SCORES = (0, 40, 100, 300, 1200)


def reward_metadata(config):
    if config.line_rewards is None:
        line_schedule = f"quadratic_weight={config.line_weight:g}"
    else:
        line_schedule = "|".join(
            f"{value:g}" for value in config.line_rewards
        )

    return {
        "placement_bonus": config.placement,
        "line_reward_schedule": line_schedule,
        "game_over_penalty": config.game_over,
        "safety_shaping_weight": config.shaping_weight,
    }


def positive_int(value):
    number = int(value)

    if number <= 0:
        raise argparse.ArgumentTypeError(
            "must be a positive integer"
        )

    return number


def non_negative_int(value):
    number = int(value)

    if number < 0:
        raise argparse.ArgumentTypeError(
            "must be non-negative"
        )

    return number


def parse_variant_names(value):
    """Parse all or a comma-separated list of reward variant names."""
    available = reward_variants()

    requested = [
        item.strip()
        for item in value.split(",")
        if item.strip()
    ]

    if not requested or requested == ["all"]:
        return list(available)

    unknown = [
        name
        for name in requested
        if name not in available
    ]

    if unknown:
        choices = ", ".join(available)

        raise argparse.ArgumentTypeError(
            f"unknown variant(s): {', '.join(unknown)}; "
            f"choose from {choices}"
        )

    return list(dict.fromkeys(requested))


def _value_predictions(net, boards):
    """Return V(board) for a batch of after-placement boards."""
    batch = np.stack([
        scaled_features(board)
        for board in boards
    ])

    tensor = torch.as_tensor(
        batch,
        dtype=torch.float32,
    )

    with torch.no_grad():
        return net(tensor).detach().cpu().numpy()


def action_scores(env, observation, net, reward_config, gamma):
    """Score every legal placement by reward plus discounted board value."""
    candidates = env.candidate_placements()

    if not candidates:
        return [], np.asarray([], dtype=np.float32)

    next_piece = observation["next_piece"]

    candidate_boards = [
        candidate[2]
        for candidate in candidates
    ]

    terminal_flags = [
        not get_placements(board, next_piece)
        for board in candidate_boards
    ]

    immediate_rewards = np.asarray(
        [
            reward_config.calculate(
                lines_cleared=candidate[3],
                terminated=terminal,
                previous_board=observation["board"],
                next_board=candidate[2],
            )
            for candidate, terminal in zip(
                candidates,
                terminal_flags,
            )
        ],
        dtype=np.float32,
    )

    future_values = _value_predictions(
        net,
        candidate_boards,
    )

    not_terminal = 1.0 - np.asarray(
        terminal_flags,
        dtype=np.float32,
    )

    scores = (
        immediate_rewards
        + gamma * future_values * not_terminal
    )

    actions = [
        (candidate[0], candidate[1])
        for candidate in candidates
    ]

    return actions, scores


def choose_action(
    env,
    observation,
    net,
    reward_config,
    gamma,
    rng,
    epsilon,
):
    actions = env.available_actions()

    if not actions:
        raise RuntimeError(
            "No legal actions are available"
        )

    if rng.random() < epsilon:
        return actions[
            int(rng.integers(len(actions)))
        ]

    scored_actions, scores = action_scores(
        env,
        observation,
        net,
        reward_config,
        gamma,
    )

    best_score = np.max(scores)

    best_indices = np.flatnonzero(
        np.isclose(
            scores,
            best_score,
            rtol=1e-6,
            atol=1e-7,
        )
    )

    chosen = int(
        rng.choice(best_indices)
    )

    return scored_actions[chosen]


def td0_update(
    net,
    optimizer,
    observation,
    reward,
    next_observation,
    terminated,
    gamma,
):
    """Apply one semi-gradient TD(0) update to V(board)."""
    state = torch.as_tensor(
        scaled_features(observation["board"]),
        dtype=torch.float32,
    ).unsqueeze(0)

    next_state = torch.as_tensor(
        scaled_features(next_observation["board"]),
        dtype=torch.float32,
    ).unsqueeze(0)

    prediction = net(state)

    with torch.no_grad():
        target = torch.tensor(
            [reward],
            dtype=torch.float32,
        )

        if not terminated:
            target = target + gamma * net(next_state)

    loss = F.smooth_l1_loss(
        prediction,
        target,
    )

    optimizer.zero_grad(
        set_to_none=True
    )

    loss.backward()

    torch.nn.utils.clip_grad_norm_(
        net.parameters(),
        max_norm=5.0,
    )

    optimizer.step()

    return float(
        loss.detach().cpu()
    )


def train_episode(
    net,
    optimizer,
    reward_config,
    seed,
    policy_seed,
    max_pieces,
    gamma,
    epsilon,
):
    env = TetrisRLEnv(
        max_pieces=max_pieces,
        reward_config=reward_config,
    )

    observation, _ = env.reset(seed=seed)

    rng = np.random.default_rng(policy_seed)
    losses = []

    terminated = False
    truncated = False

    while not (terminated or truncated):
        action = choose_action(
            env,
            observation,
            net,
            reward_config,
            gamma,
            rng,
            epsilon,
        )

        (
            next_observation,
            reward,
            terminated,
            truncated,
            info,
        ) = env.step(action)

        losses.append(
            td0_update(
                net,
                optimizer,
                observation,
                reward,
                next_observation,
                terminated,
                gamma,
            )
        )

        observation = next_observation

    return {
        "seed": seed,
        "policy_seed": policy_seed,
        "epsilon": epsilon,
        "pieces_placed": info["pieces_placed"],
        "lines_cleared": info["total_lines"],
        "episode_reward": info["episode_reward"],
        "mean_td_loss": (
            float(np.mean(losses))
            if losses
            else 0.0
        ),
        "terminated": terminated,
        "truncated": truncated,
    }


def evaluate_episode(
    net,
    reward_config,
    seed,
    max_pieces,
    gamma,
):
    env = TetrisRLEnv(
        max_pieces=max_pieces,
        reward_config=reward_config,
    )

    observation, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)

    decision_seconds = 0.0
    game_score = 0

    terminated = False
    truncated = False

    while not (terminated or truncated):
        start = time.perf_counter()

        action = choose_action(
            env,
            observation,
            net,
            reward_config,
            gamma,
            rng,
            epsilon=0.0,
        )

        decision_seconds += (
            time.perf_counter() - start
        )

        (
            next_observation,
            _,
            terminated,
            truncated,
            info,
        ) = env.step(action)

        game_score += LINE_SCORES[
            info["lines_cleared"]
        ]

        observation = next_observation

    pieces = info["pieces_placed"]

    return {
        "seed": seed,
        "pieces_placed": pieces,
        "lines_cleared": info["total_lines"],
        "game_score": game_score,
        "episode_reward": info["episode_reward"],
        "mean_decision_ms": (
            1000.0
            * decision_seconds
            / max(pieces, 1)
        ),
        "terminated": terminated,
        "truncated": truncated,
    }


def evaluate_random(seed, max_pieces):
    """Evaluate a random legal-action policy."""
    env = TetrisRLEnv(
        max_pieces=max_pieces
    )

    env.reset(seed=seed)
    rng = np.random.default_rng(seed)

    game_score = 0

    terminated = False
    truncated = False

    while not (terminated or truncated):
        actions = env.available_actions()

        action = actions[
            int(rng.integers(len(actions)))
        ]

        (
            _,
            _,
            terminated,
            truncated,
            info,
        ) = env.step(action)

        game_score += LINE_SCORES[
            info["lines_cleared"]
        ]

    return {
        "seed": seed,
        "pieces_placed": info["pieces_placed"],
        "lines_cleared": info["total_lines"],
        "game_score": game_score,
        "episode_reward": info["episode_reward"],
        "mean_decision_ms": 0.0,
        "terminated": terminated,
        "truncated": truncated,
    }


def write_csv(path, rows):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not rows:
        return

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)


def summarize(variant_name, rows):
    metrics = (
        "pieces_placed",
        "lines_cleared",
        "game_score",
        "episode_reward",
        "mean_decision_ms",
    )

    summary = {
        "variant": variant_name,
        "eval_episodes": len(rows),
    }

    for metric in metrics:
        values = np.asarray(
            [
                row[metric]
                for row in rows
            ],
            dtype=np.float64,
        )

        summary[
            f"mean_{metric}"
        ] = float(values.mean())

        summary[
            f"std_{metric}"
        ] = float(values.std(ddof=0))

    return summary


def best_summary(summaries):
    """Select by performance, then use latency as a tie-breaker."""
    return max(
        summaries,
        key=lambda row: (
            row["mean_lines_cleared"],
            row["mean_game_score"],
            row["mean_pieces_placed"],
            -row["mean_mean_decision_ms"],
        ),
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--episodes",
        type=positive_int,
        default=200,
        help="training episodes per reward variant",
    )

    parser.add_argument(
        "--eval-episodes",
        type=positive_int,
        default=30,
    )

    parser.add_argument(
        "--max-pieces",
        type=positive_int,
        default=1000,
    )

    parser.add_argument(
        "--train-start-seed",
        type=non_negative_int,
        default=0,
    )

    parser.add_argument(
        "--eval-start-seed",
        type=non_negative_int,
        default=10000,
    )

    parser.add_argument(
        "--model-seed",
        type=non_negative_int,
        default=123,
    )

    parser.add_argument(
        "--policy-seed",
        type=non_negative_int,
        default=1000,
    )

    parser.add_argument(
        "--gamma",
        type=float,
        default=0.99,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-3,
    )

    parser.add_argument(
        "--epsilon-start",
        type=float,
        default=0.30,
    )

    parser.add_argument(
        "--epsilon-end",
        type=float,
        default=0.05,
    )

    parser.add_argument(
        "--variants",
        type=parse_variant_names,
        default=list(reward_variants()),
        help="all or comma-separated reward variants",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "output directory; default: "
            "results/rl/rl_seed<model-seed>"
        ),
    )

    args = parser.parse_args()

    if not 0.0 <= args.gamma < 1.0:
        parser.error(
            "--gamma must be in [0, 1)"
        )

    if args.learning_rate <= 0:
        parser.error(
            "--learning-rate must be positive"
        )

    if not (
        0.0
        <= args.epsilon_end
        <= args.epsilon_start
        <= 1.0
    ):
        parser.error(
            "epsilon values must satisfy "
            "0 <= end <= start <= 1"
        )

    train_last = (
        args.train_start_seed
        + args.episodes
        - 1
    )

    eval_last = (
        args.eval_start_seed
        + args.eval_episodes
        - 1
    )

    if not (
        train_last < args.eval_start_seed
        or eval_last < args.train_start_seed
    ):
        parser.error(
            "training and evaluation seed ranges "
            "must not overlap"
        )

    return args


def main():
    args = parse_args()

    if args.output_dir is None:
        args.output_dir = (
            Path("results/rl")
            / f"rl_seed{args.model_seed}"
        )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_dir = args.output_dir / "models"

    model_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    train_rows = []
    eval_rows = []
    summaries = []

    train_seeds = [
        args.train_start_seed + i
        for i in range(args.episodes)
    ]

    eval_seeds = [
        args.eval_start_seed + i
        for i in range(args.eval_episodes)
    ]

    for name in args.variants:
        reward_config = reward_variants()[name]

        torch.manual_seed(args.model_seed)

        net = ValueNet()

        optimizer = torch.optim.Adam(
            net.parameters(),
            lr=args.learning_rate,
        )

        print(
            f"Training {name}: "
            f"{args.episodes} episodes"
        )

        for episode, seed in enumerate(train_seeds):
            fraction = episode / max(
                args.episodes - 1,
                1,
            )

            epsilon = (
                args.epsilon_start
                + fraction
                * (
                    args.epsilon_end
                    - args.epsilon_start
                )
            )

            row = train_episode(
                net=net,
                optimizer=optimizer,
                reward_config=reward_config,
                seed=seed,
                policy_seed=args.policy_seed + episode,
                max_pieces=args.max_pieces,
                gamma=args.gamma,
                epsilon=epsilon,
            )

            row["variant"] = name

            row.update(
                reward_metadata(reward_config)
            )

            row.update(
                gamma=args.gamma,
                learning_rate=args.learning_rate,
                model_seed=args.model_seed,
            )

            train_rows.append(row)

        net_path = (
            model_dir
            / f"value_{name}.pt"
        )

        save_model(
            net,
            net_path,
        )

        net.eval()

        variant_eval = []

        for seed in eval_seeds:
            row = evaluate_episode(
                net,
                reward_config,
                seed,
                args.max_pieces,
                args.gamma,
            )

            row["variant"] = name

            row.update(
                reward_metadata(reward_config)
            )

            row.update(
                gamma=args.gamma,
                learning_rate=args.learning_rate,
                model_seed=args.model_seed,
            )

            variant_eval.append(row)
            eval_rows.append(row)

        summary = summarize(
            name,
            variant_eval,
        )

        summary.update(
            reward_metadata(reward_config)
        )

        summary.update(
            gamma=args.gamma,
            learning_rate=args.learning_rate,
            model_seed=args.model_seed,
        )

        summaries.append(summary)

        print(
            f"{name}: "
            f"mean lines="
            f"{summary['mean_lines_cleared']:.2f} "
            f"(sd="
            f"{summary['std_lines_cleared']:.2f}), "
            f"mean pieces="
            f"{summary['mean_pieces_placed']:.1f}, "
            f"mean score="
            f"{summary['mean_game_score']:.1f}, "
            f"decision="
            f"{summary['mean_mean_decision_ms']:.3f} ms"
        )

    random_rows = []

    for seed in eval_seeds:
        row = evaluate_random(
            seed,
            args.max_pieces,
        )

        row["variant"] = "random_baseline"

        random_rows.append(row)
        eval_rows.append(row)

    summaries.append(
        summarize(
            "random_baseline",
            random_rows,
        )
    )

    write_csv(
        args.output_dir
        / "training_episodes.csv",
        train_rows,
    )

    write_csv(
        args.output_dir
        / "evaluation_episodes.csv",
        eval_rows,
    )

    write_csv(
        args.output_dir
        / "summary.csv",
        summaries,
    )

    learned_summaries = [
        summary
        for summary in summaries
        if summary["variant"]
        != "random_baseline"
    ]

    winner = best_summary(
        learned_summaries
    )

    shutil.copyfile(
        model_dir
        / f"value_{winner['variant']}.pt",
        model_dir
        / "best_value_net.pt",
    )

    (
        args.output_dir
        / "best_variant.txt"
    ).write_text(
        f"best_variant={winner['variant']}\n"
        f"mean_lines_cleared="
        f"{winner['mean_lines_cleared']:.6f}\n"
        f"mean_game_score="
        f"{winner['mean_game_score']:.6f}\n"
        f"mean_pieces_placed="
        f"{winner['mean_pieces_placed']:.6f}\n",
        encoding="utf-8",
    )

    print(
        "Best learned variant in this run: "
        f"{winner['variant']}"
    )

    print(
        "Saved results and model checkpoints under "
        f"{args.output_dir}"
    )


if __name__ == "__main__":
    main()