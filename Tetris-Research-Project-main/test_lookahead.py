"""Checks that the search agent's fast helpers match the original code exactly,
and that a one-piece search picks the same moves as the greedy agent."""

import unittest

import numpy as np

import features
from lookahead_search import beam_search, fast_board_features, fast_placements, weights_scorer
from tetris_sim import PIECE_TYPES, PieceSequence, get_placements


def random_boards(games=40, moves=80, seed=1):
    """Boards from random play: bumpy, with holes and overhangs."""
    rng = np.random.default_rng(seed)
    boards = []
    for s in range(games):
        board, seq = np.zeros((20, 10), dtype=int), PieceSequence(s)
        for _ in range(moves):
            placements = get_placements(board, seq.current)
            if not placements:
                break
            board = placements[rng.integers(len(placements))][2]
            boards.append(board)
            seq.advance()
    return boards


class FastHelperTests(unittest.TestCase):
    def test_placements_match(self):
        for board in random_boards():
            for piece in PIECE_TYPES:
                slow, fast = get_placements(board, piece), fast_placements(board, piece)
                self.assertEqual([(o, x, l) for o, x, _, l in slow], [(o, x, l) for o, x, _, l in fast])
                for a, b in zip(slow, fast):
                    np.testing.assert_array_equal(a[2], b[2])

    def test_features_match(self):
        for use_well in (False, True):
            features.USE_WELL_BUMPINESS = use_well
            for board in random_boards():
                np.testing.assert_array_equal(features.board_features(board),
                                              fast_board_features(board, use_well))

    def test_one_piece_search_equals_greedy(self):
        from sim_play import score
        weights = np.array([-0.51, -0.36, -0.18, 0.0, 0.0])
        features.USE_WELL_BUMPINESS = False
        board, seq = np.zeros((20, 10), dtype=int), PieceSequence(3)
        scorer = weights_scorer(weights, False)
        for _ in range(200):
            placements = get_placements(board, seq.current)
            if not placements:
                break
            greedy = max(placements, key=lambda p: score(p, weights))
            search = beam_search(board, [seq.current], scorer, beam_width=1000)
            self.assertEqual(greedy[:2], search[:2])
            board = greedy[2]
            seq.advance()


if __name__ == "__main__":
    unittest.main()