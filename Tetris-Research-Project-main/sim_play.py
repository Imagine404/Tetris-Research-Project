# This is our simulation so we can play full games inside the sim

import time
import numpy as np
from tetris_sim import get_placements, PieceSequence, ROWS, COLS, LINES_SCORES
from features import board_features

import genetic_algorithm as ga

# Line Weights from Yiyuan Lee's (2013) Greedy Weights
LINES_WEIGHT = 0.76/1200 # adding is score we need to change these weights
# Yiyuan Lee's Weights for the same weights we are using execpt for Max height which we created
#WEIGHTS = np.array([-0.51, -0.36, -0.18, 0.0])
# GENES
WEIGHTS = np.array([-0.51, -0.73, -0.25, -0.08, 0.0])

def score(placement, weights=WEIGHTS):
    orient, x, new_board, lines = placement
    total = LINES_WEIGHT * LINES_SCORES[lines] + weights @ board_features(new_board)
    return total

def play_game(seed, max_pieces=10000, watch=False, weights=WEIGHTS):
    
    board = np.zeros((ROWS, COLS), dtype = int)
    seq = PieceSequence(seed)
    pieces, total_lines, total_score = 0, 0, 0

    while pieces < max_pieces:
        placements = get_placements(board, seq.current)
        if len(placements) == 0:
            break

        best = placements[0]
        best_score = score(best, weights)
        for p in placements:
            s = score(p, weights)
            if s > best_score:
                best, best_score = p, s

        orient, x, board, lines = best
        total_lines += lines
        total_score += LINES_SCORES[lines]
        pieces += 1
        seq.advance()
        if watch:
            print("\033[H\033[J", end="")
            render(board)
            print(f"pieces: {pieces} lines: {total_lines} score: {total_score} next: {seq.current}")
            time.sleep(0.05)

    return pieces, total_lines, total_score

# board render because I want to watch it

def render(board):
    for r in range(ROWS):
        line = ''
        for c in range(COLS):
            line += "#" if board[r,c] == 1 else 'x'
        print("|" + line + "|")
    print("+" + "-" * COLS + "*")
'''
if __name__ == "__main__":
    pieces, lines = play_game(0, max_pieces=2000, watch=False)   # True
    print(f"seed {0}: {pieces} pieces, {lines} lines, WEIGHTS={WEIGHTS}")

    genetic = ga.genetic_algorithm()

    # Step 1: mutate weights and track the top 5
    for seed in range(50): #50000
        genetic.mutate_weights(WEIGHTS)
        start = time.perf_counter()
        pieces, lines = play_game(seed)
        secs = time.perf_counter() - start
        print(f"seed {seed}: {pieces} pieces, {lines} lines, {pieces / secs:.0f} pieces/sec, WEIGHTS={WEIGHTS}")

        genetic.queue_game_result(seed, pieces, WEIGHTS)
        genetic.save_game_result(seed, pieces, WEIGHTS)

    genetic.display()

    # Step 2: build combinations of the top 20
    weight_combinations = genetic.create_combinations_of_best_weights(max_combos=20)

    # Step 3: test each combination
    print(f"Run simulations with {len(weight_combinations)} combinations of the best weights")
    for seed in range(len(weight_combinations)):
        # Don't mutate weights, we are testing the combinations of well-performing weights.
        combo = weight_combinations[seed]
        start = time.perf_counter()
        pieces, lines = play_game(seed, weights=combo)
        secs = time.perf_counter() - start
        print(f"seed {seed}: {pieces} pieces, {lines} lines, {pieces / secs:.0f} pieces/sec, WEIGHTS={combo}")

        genetic.queue_game_result(seed, pieces, combo)
        genetic.save_game_result(seed, pieces, combo)

    genetic.display()
    '''
if __name__ == "__main__":
    SEED = 0   # same piece sequence for every test = fair comparison
    genetic = ga.genetic_algorithm()

    pieces, lines, points = play_game(SEED, max_pieces=10000)
    print(f"baseline: {pieces} pieces, {lines} lines, WEIGHTS={WEIGHTS}")
    genetic.queue_game_result(0, pieces, WEIGHTS)
    genetic.save_game_result(0, pieces, WEIGHTS)

    # Step 1: mutate a copy of the baseline and track the top 5
    for run in range(500):
        trial = WEIGHTS.copy()
        genetic.mutate_weights(trial)
        start = time.perf_counter()
        pieces, lines, points = play_game(SEED, weights=trial)
        secs = time.perf_counter() - start
        print(f"run {run}: {pieces} pieces, {lines} lines, {pieces / secs:.0f} pieces/sec, WEIGHTS={trial}")
        genetic.queue_game_result(run, pieces, trial)
        genetic.save_game_result(run, pieces, trial)

    genetic.display()

    # Step 2: build combinations of the top 5
    weight_combinations = genetic.create_combinations_of_best_weights(max_combos=50)

    # Step 3: test each combination
    print(f"Run simulations with {len(weight_combinations)} combinations of the best weights")
    for run in range(len(weight_combinations)):
        combo = weight_combinations[run]
        start = time.perf_counter()
        pieces, lines, points = play_game(SEED, weights=combo)
        secs = time.perf_counter() - start
        print(f"combo {run}: {pieces} pieces, {lines} lines, {pieces / secs:.0f} pieces/sec, WEIGHTS={combo}")
        genetic.queue_game_result(run, pieces, combo)
        genetic.save_game_result(run, pieces, combo)

    genetic.display()