# Train the value network to play Tetris with reinforcement learning.
#
# Method: the network learns V(board), the long-term value of a board, with
# TD(0) targets  r + GAMMA * V_target(next_board). To move, the agent scores
# every legal placement as  reward + GAMMA * V(resulting board)  and picks the best.
# Experience replay and a target network follow DQN (Mnih et al., 2015).
#
# Seeds: training 100_000+, validation (checkpoint choice) 0-4.
# Test seeds 1000+ are only used by evaluate.py.

import copy
import csv
import json
import random
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

import features
from rl_env import TetrisRLEnv
from sim_play import render
from value_net import ValueNet, load_model, save_model, scaled_features

USE_WELL_BUMPINESS = True   # must match the setting evaluate.py uses for "rl"

EPISODES = 3000
MAX_PIECES = 2000            # piece cap per training game
GAMMA = 0.99

LR = 1e-3
BATCH_SIZE = 512
BUFFER_SIZE = 30_000
TRAIN_EVERY = 4              # one gradient step every 4 moves

EPS_START, EPS_END, EPS_DECAY = 1.0, 0.01, 500   # epsilon reaches EPS_END at episode 500
TARGET_SYNC = 1000           # copy net -> target net every 1000 moves
EVAL_EVERY = 50
VAL_SEEDS = range(10)
VAL_PIECES = 5000
TRAIN_SEED_OFFSET = 100_000
MODEL_PATH = Path("models/value_net.pt")
CONFIG_PATH = Path("models/value_net_config.json")
LOG_PATH = Path("results/rl_training_log.csv")

features.USE_WELL_BUMPINESS = USE_WELL_BUMPINESS


def choose_action(net, env, epsilon):
    candidates = env.candidate_placements()
    if random.random() < epsilon:
        orient, x, _, _ = random.choice(candidates)
        return orient, x
    # score every candidate in one forward pass
    boards = torch.from_numpy(np.stack([scaled_features(c[2]) for c in candidates]))
    with torch.no_grad():
        values = net(boards).numpy()
    totals = [env.reward_config.calculate(c[3], False) + GAMMA * v
              for c, v in zip(candidates, values)]
    orient, x, _, _ = candidates[int(np.argmax(totals))]
    return orient, x


def play_game(net, seed, epsilon=0.0, max_pieces=MAX_PIECES, on_move=None, watch=False):
    env = TetrisRLEnv(max_pieces=max_pieces)
    obs, info = env.reset(seed=seed)
    done = False
    while not done:
        before = obs["board"]
        obs, reward, terminated, truncated, info = env.step(choose_action(net, env, epsilon))
        done = terminated or truncated
        if on_move:
            on_move(before, reward, obs["board"], terminated)
        if watch:
            print("\033[H\033[J", end="")
            render(obs["board"])
            print(f"pieces: {info['pieces_placed']} lines: {info['total_lines']} score: {info['score']}")
            time.sleep(0.05)
    return info["pieces_placed"], info["total_lines"], info["score"]


def evaluate(net):
    """Mean (pieces, lines, score) over the validation seeds."""
    return np.mean([play_game(net, s, max_pieces=VAL_PIECES) for s in VAL_SEEDS], axis=0)


def save_config(best_score, best_episode):
    names = ["USE_WELL_BUMPINESS", "EPISODES", "MAX_PIECES", "GAMMA", "LR", "BATCH_SIZE",
             "BUFFER_SIZE", "TRAIN_EVERY", "EPS_START", "EPS_END", "EPS_DECAY",
             "TARGET_SYNC", "EVAL_EVERY", "VAL_PIECES"]
    config = {n: globals()[n] for n in names}
    config.update(val_seeds=list(VAL_SEEDS), hidden=64, num_features=features.num_features,
                  reward=TetrisRLEnv().reward_config.__dict__,
                  best_val_score=best_score, best_episode=best_episode, torch_seed=0)
    CONFIG_PATH.write_text(json.dumps(config, indent=2))


def train():
    random.seed(0)
    torch.manual_seed(0)
    net = ValueNet()
    target_net = copy.deepcopy(net)
    optimizer = torch.optim.Adam(net.parameters(), lr=LR)
    buffer = deque(maxlen=BUFFER_SIZE)
    steps = 0
    losses = []

    def learn(before, reward, after, terminated):
        nonlocal steps
        buffer.append((scaled_features(before), reward, scaled_features(after), float(terminated)))
        steps += 1
        if steps % TARGET_SYNC == 0:
            target_net.load_state_dict(net.state_dict())
        if len(buffer) < 2 * BATCH_SIZE or steps % TRAIN_EVERY:
            return
        batch = random.sample(buffer, BATCH_SIZE)
        s, r, s_next, done = (torch.tensor(np.array(x), dtype=torch.float32) for x in zip(*batch))
        with torch.no_grad():
            target = r + GAMMA * target_net(s_next) * (1 - done)
        loss = torch.nn.functional.mse_loss(net(s), target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    MODEL_PATH.parent.mkdir(exist_ok=True)
    LOG_PATH.parent.mkdir(exist_ok=True)
    best_score, best_episode = -1, 0
    start = time.perf_counter()
    with LOG_PATH.open("w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["episode", "epsilon", "pieces", "lines", "score", "mean_loss",
                      "val_pieces", "val_lines", "val_score"])
        for ep in range(1, EPISODES + 1):
            epsilon = max(EPS_END, EPS_START - (EPS_START - EPS_END) * ep / EPS_DECAY)
            losses.clear()
            pieces, lines, score = play_game(net, TRAIN_SEED_OFFSET + ep, epsilon, on_move=learn)
            mean_loss = round(float(np.mean(losses)), 4) if losses else ""
            val = ["", "", ""]
            if ep % EVAL_EVERY == 0:
                val = [round(float(v), 1) for v in evaluate(net)]
                if val[2] > best_score:
                    best_score, best_episode = val[2], ep
                    save_model(net, MODEL_PATH)
                    save_config(best_score, best_episode)
                print(f"ep {ep}: eps={epsilon:.2f} val pieces={val[0]:.0f} lines={val[1]:.0f} "
                      f"score={val[2]:.0f} (best {best_score:.0f} @ ep {best_episode}) "
                      f"[{(time.perf_counter() - start) / 60:.1f} min]")
            log.writerow([ep, round(epsilon, 3), pieces, lines, score, mean_loss, *val])
            f.flush()
    print(f"Best model (val score {best_score:.0f}, episode {best_episode}) saved to {MODEL_PATH}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "train"
    if mode == "eval":
        pieces, lines, score = evaluate(load_model(MODEL_PATH))
        print(f"mean over validation seeds: {pieces:.1f} pieces, {lines:.1f} lines, {score:.0f} points")
    elif mode == "watch":
        play_game(load_model(MODEL_PATH), seed=0, max_pieces=100000, watch=True)
    else:
        train()