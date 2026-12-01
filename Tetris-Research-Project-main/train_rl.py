# Train the value network to play Tetris with reinforcement learning

import copy
import csv
import random
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from rl_env import TetrisRLEnv
from sim_play import render
from value_net import ValueNet, board_value, load_model, save_model, scaled_features

EPISODES = 5000 #1000
MAX_PIECES = 10000  #500
GAMMA = 0.95

LR = 1e-3   # maybe add a gradient descent?
BATCH_SIZE = 512
BUFFER_SIZE = 30_000

EPS_START, EPS_END, EPS_DECAY = 1.0, 0.01, 500
TARGET_SYNC = 1000
EVAL_EVERY = 50
EVAL_SEEDS = range(5)
TRAIN_SEED_OFFSET = 100_000
MODEL_PATH = Path("models/value_net.pt")
LOG_PATH = Path("results/rl_training_log.csv")

def choose_action(net, env, epsilon):
    candidates = env.candidate_placements()
    if random.random() < epsilon:
        orient, x, _, _ = random.choice(candidates)
        return orient, x


    def move_value(candidate):
        _, _, board, lines = candidate
        return env.reward_config.calculate(lines, False) + GAMMA * board_value(net, board)
    orient, x, _, _ = max(candidates, key=move_value)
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
            print(f"pieces: {info['pieces_placed']} lines: {info['total_lines']}")
            time.sleep(0.05)
    return info["pieces_placed"], info["total_lines"]

def evaluate(net):
    return np.mean([play_game(net, s, max_pieces=10000)
for s in EVAL_SEEDS], axis=0)

def train():
    random.seed(0)
    torch.manual_seed(0)
    net = ValueNet()
    target_net = copy.deepcopy(net)
    optimizer = torch.optim.Adam(net.parameters(), lr=LR)
    buffer = deque(maxlen = BUFFER_SIZE)
    steps = 0

    def learn(before, reward, after, terminated):
        nonlocal steps
        buffer.append((scaled_features(before), reward, scaled_features(after), float(terminated)))
        steps += 1
        if steps % TARGET_SYNC == 0:
            target_net.load_state_dict(net.state_dict())
        if len(buffer) < 2 * BATCH_SIZE:
            return
        batch = random.sample(buffer, BATCH_SIZE)
        s, r, s_next, done = (torch.tensor(np.array(x), dtype=torch.float32) for x in zip(*batch))
        with torch.no_grad():
            target = r + GAMMA * target_net(s_next) * (1 - done)
        loss = torch.nn.functional.mse_loss(net(s), target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    MODEL_PATH.parent.mkdir(exist_ok=True)
    LOG_PATH.parent.mkdir(exist_ok=True)
    best_lines = -1
    with LOG_PATH.open("w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["episode", "epsilon", "pieces", "lines", "eval_pieces", "eval_lines"])
        for ep in range(1, EPISODES + 1):
            epsilon = max(EPS_END, EPS_START - (EPS_START - EPS_END) * ep / EPS_DECAY)
            pieces, lines = play_game(net, TRAIN_SEED_OFFSET + ep, epsilon, on_move=learn)
            eval_pieces = eval_lines = ""
            if ep % EVAL_EVERY == 0:
                eval_pieces, eval_lines = evaluate(net)
                if eval_lines > best_lines:
                    best_lines = eval_lines
                    save_model(net, MODEL_PATH)
                print(f"ep {ep}: eps={epsilon:.2f} eval pieces={eval_pieces:.1f} "
                      f"lines={eval_lines:.1f} (best {best_lines:.1f})")
            log.writerow([ep, round(epsilon, 3), pieces, lines, eval_pieces, eval_lines])
    print(f"Best model saved to {MODEL_PATH}, log in {LOG_PATH}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "train"
    if mode == "eval":
        pieces, lines = evaluate(load_model(MODEL_PATH))
        print(f"mean over seeds 0-4: {pieces:.1f} pieces, {lines:.1f} lines")
    elif mode == "watch":
        play_game(load_model(MODEL_PATH), seed=0, max_pieces=100000, watch=True)
    else:
        train()