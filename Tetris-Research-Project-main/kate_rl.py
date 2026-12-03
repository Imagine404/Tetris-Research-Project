import numpy as np
import torch

import features
from tetris_sim import PIECE_ORIENTATIONS, COLS, simulate_drop
from value_net import ValueNet

KATE_GAMMA = 0.99
KATE_FEATURE_SCALE = np.array([200.0, 200.0, 180.0, 20.0], dtype=np.float32)

LINEAR = (0.0, 1.0, 2.0, 3.0, 4.0)
NES_SCALED = (0.0, 1.0, 2.5, 7.5, 30.0)

# copy reward settings from rl_env
KATE_VARIANTS = {
    "linear_lines":          dict(placement=0.0, lines=LINEAR,     game_over=-10.0, shaping=0.0),
    "nes_scaled":            dict(placement=0.0, lines=NES_SCALED, game_over=-10.0, shaping=0.0),
    "linear_plus_survival":  dict(placement=0.1, lines=LINEAR,     game_over=-10.0, shaping=0.0),
    "nes_survival_terminal": dict(placement=0.1, lines=NES_SCALED, game_over=-30.0, shaping=0.0),
    "linear_safety_shaping": dict(placement=0.0, lines=LINEAR,     game_over=-10.0, shaping=2.0),
}

# use the same features but with the well off
def kate_features(board):
    features.USE_WELL_BUMPINESS = False
    return features.board_features(board)[:4]


def kate_scaled(board):
    return kate_features(board) / KATE_FEATURE_SCALE

def safety_potential(board):
    agg, holes, bump, tallest = np.clip(kate_scaled(board), 0.0, 1.0)
    return -float(0.20 * agg + 0.50 * holes + 0.15 * bump + 0.15 * tallest)

def kate_reward(variant, lines, terminal, previous_board, next_board):
    v = KATE_VARIANTS[variant]
    reward = v["placement"] + v["lines"][lines]
    if terminal:
        reward += v["game_over"]
    if v["shaping"]:
        reward += v["shaping"] * (safety_potential(next_board) - safety_potential(previous_board))
    return reward

def has_placement(board, piece):
    for orient in PIECE_ORIENTATIONS[piece]:
        for x in range(COLS):
            if simulate_drop(board, orient, x) is not None:
                return True
    return False

def load_kate_net(model_path):
    net = ValueNet(n_inputs=4)
    net.load_state_dict(torch.load(model_path))
    net.eval()
    return net

def kate_values(net, boards):
    x = torch.from_numpy(np.stack([kate_scaled(b) for b in boards]))
    with torch.no_grad():
        return net(x).numpy()


class KateAgent:

    def __init__(self, model_path, variant="linear_plus_survival"):
        self.net = load_kate_net(model_path)
        self.variant = variant
        self.rng = np.random.default_rng(0)
        with torch.no_grad():                   # warm-up so timing is fair
            self.net(torch.zeros(1, 4))

    def reset(self, seed):
        self.rng = np.random.default_rng(seed)  
    def __call__(self, board, placements, current_piece, next_piece):
        self.rng.random()                      
        boards = [p[2] for p in placements]
        terminal = np.array([not has_placement(b, next_piece) for b in boards])
        rewards = np.asarray([kate_reward(self.variant, p[3], t, board, p[2])
                              for p, t in zip(placements, terminal)], dtype=np.float32)
        values = kate_values(self.net, boards)
        scores = rewards + KATE_GAMMA * values * (1.0 - terminal.astype(np.float32))
        best = np.flatnonzero(np.isclose(scores, np.max(scores), rtol=1e-6, atol=1e-7))
        return placements[int(self.rng.choice(best))]


def make_kate_agent(model_path, variant="linear_plus_survival"):
    return KateAgent(model_path, variant)