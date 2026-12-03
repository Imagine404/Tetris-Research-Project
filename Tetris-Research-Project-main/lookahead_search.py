# lookahead search agent (Hybrid agent) 
#Felix's algorithm: a beam search over placements. Layer 1 tries every placement
# of the current piece, layer 2 tries every placement of the next piece on the
# best `beam_width` boards from layer 1, and so on. The agent plays the FIRST
# move of the best sequence. If every branch of the last layer tops out, it uses
# the best board of the deepest layer it reached.

from heapq import nlargest

import numpy as np

import features
from tetris_sim import LINES_SCORES, OFFSETS, PIECE_ORIENTATIONS, get_placements

# fast verions of get_placement and board-features
# the search looks at tons of boards each move i implemented 
# NumPy versions that make it x4 faster saving a lot of training time


def fast_heights(board):
    rows = board.shape[0]
    filled = board.any(axis=0)
    first = board.argmax(axis=0)
    return np.where(filled, rows - first, 0)

def fast_board_features(board, use_well):
    h = fast_heights(board)
    holes = int(h.sum() - board.sum())
    diffs = h[:-1] - h[1:]
    bump = int(np.abs(diffs).sum())
    if use_well and diffs[-1] >= features.WELL_MIN_DEPTH:
        bump -= int(diffs[-1])
    return np.array([h.sum(), holes, bump, h.max(), h[-1]], dtype=np.float32)

_SHAPES = {o: (np.array([c[0] for c in OFFSETS[o]]), np.array([c[1] for c in OFFSETS[o]]))
           for o in OFFSETS}

def fast_placements(board, piece):
    """Same list, in the same order, as tetris_sim.get_placements."""
    rows, cols = board.shape
    h = fast_heights(board)
    if h.max() >= rows - 3:
        # Stack is at the very top: the original drop rules have edge cases here
        # (a piece can start partly inside the stack), so use the original code.
        return get_placements(board, piece)
    out = []
    for orient in PIECE_ORIENTATIONS[piece]:
        dxs, dys = _SHAPES[orient]
        for x in range(cols):
            cs = x + dxs
            if cs.min() < 0 or cs.max() >= cols:
                continue
            # lowest pivot row where every cell is still above its column's top block
            y = int(np.min((rows - h[cs]) - 1 - dys))
            if y < 0:
                continue                         # doesn't fit at the top
            rs = y + dys
            if rs.min() < 0:
                continue                         # part of the piece is left above the board
            new = board.copy()
            new[rs, cs] = 1
            full = new.all(axis=1)
            lines = int(full.sum())
            if lines:
                new = np.vstack([np.zeros((lines, cols), dtype=new.dtype), new[~full]])
            out.append((orient, x, new, lines))
    return out

BEAM_WIDTH = 20 

class Node:
    __slots__ = ("board", "first", "acc", "depth", "score")

    def __init__(self, board, first, acc, depth):
        self.board, self.first, self.acc, self.depth = board, first, acc, depth
        self.score = 0.0


def beam_search(board, pieces, score_layer, beam_width=BEAM_WIDTH):
    #Return the first placement (orient, x, board, lines) of the best sequence."""
    frontier = [Node(board, None, 0.0, 0)]
    for piece in pieces:
        children, lines_list = [], []
        for node in frontier:
            for placement in fast_placements(node.board, piece):
                orient, x, new_board, lines = placement
                children.append(Node(new_board, node.first or placement, node.acc, node.depth + 1))
                lines_list.append(lines)
        if not children:
            break                      # everything topped out: keep the deepest layer reached
        score_layer(children, lines_list)
        frontier = nlargest(beam_width, children, key=lambda n: n.score)
    return frontier[0].first


def weights_scorer(weights, use_well):
    """Greedy agent's scoring: LINES_WEIGHT * NES points (summed along the sequence) + weights . features."""
    from sim_play import LINES_WEIGHT

    def score_layer(nodes, lines_list):
        for node, lines in zip(nodes, lines_list):
            node.acc += LINES_WEIGHT * LINES_SCORES[lines]
            node.score = node.acc + float(weights @ fast_board_features(node.board, use_well))
    return score_layer


def make_search_agent(weights, use_well, beam_width=BEAM_WIDTH):
    score_layer = weights_scorer(np.asarray(weights), use_well)

    def agent(board, placements, current_piece, next_piece):
        return beam_search(board, [current_piece, next_piece], score_layer, beam_width)
    return agent


def value_scorer(values_fn, reward_fn, gamma):
    # Hybrid scoring
    def score_layer(nodes, lines_list):
        values = values_fn([n.board for n in nodes])
        for node, lines, v in zip(nodes, lines_list, values):
            node.acc += gamma ** (node.depth - 1) * reward_fn(lines)
            node.score = node.acc + gamma ** node.depth * float(v)
    return score_layer

def make_hybrid_agent(values_fn, reward_fn, gamma, beam_width=BEAM_WIDTH):
    score_layer = value_scorer(values_fn, reward_fn, gamma)

    def agent(board, placements, current_piece, next_piece):
        return beam_search(board, [current_piece, next_piece], score_layer, beam_width)
    return agent