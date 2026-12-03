import argparse
import csv, random, heapq, json
import numpy as np
from itertools import product
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path
from typing import TextIO

import features


LEE_WEIGHTS = [-0.51, -0.36, -0.18, 0.0, 0.0]
# Lee (2013) + max height + right column

FEATURE_NAMES = ["agg_height", "holes", "bumpiness", "max_height", "right_column"]

GENERATIONS = 15
TOP_K = 5
NUM_COMBOS = 15  # children from crossover per generation
NUM_MUTANTS = 10 # children from mutation per generation
FITNESS_SEEDS = 5    # games per fitness evaluation
FITNESS_PIECES = 5000    # piece cap per fitness game
SEED_POOL = range(0,100)    # GA training seeds


def fitness(args):
    "Average NES score of one weight set over the given seeds"
    weights, seeds, use_well = args
    from sim_play import play_game
    features.USE_WELL_BUMPINESS = use_well
    scores = [play_game(s, max_pieces=FITNESS_PIECES, weights=np.array(weights))[2]
        for s in seeds]
    return float(np.mean(scores))


class genetic_algorithm:

    @classmethod
    def __init__(cls, tag=""):
        cls.filename = "results/" + datetime.now().strftime("%H%M-%m-%d-%Y") + f"-genetic-{tag}.csv"
        cls.weights_heapq = []

    weights_heapq = []
    filename = ""

    @classmethod
    def mutate_weights(cls, WEIGHTS, num_mutations=1):
        #print(WEIGHTS)
        for dummy in range(num_mutations):
            # Get random index of value that will be mutated.
            idx = random.sample(range(len(WEIGHTS)), 1)

            # Perform the mutation.
            WEIGHTS[idx] = round(random.random(), 2) * (-1)
        #print(WEIGHTS)

    @classmethod
    def queue_game_result(cls, generation, fitness, weights):

        # Save game result and wieghts to heapq
        heapq.heappush(cls.weights_heapq, (fitness, generation, *weights))
        if len(cls.weights_heapq) > TOP_K:
            # This if statement enforces the number of top scores to keep.
            # Since most number of 'lines' is at the tail, pop() removes the lowest score.
            heapq.heappop(cls.weights_heapq)

    # Save lines and weights to a csv file (which enables record keeping of runs in the thousands).
    @classmethod
    def save_game_result(cls, generation, fitness, weights) -> None:
        """Save `pieces` and `weights` onto a single row in a CSV file."""
        file_obj: TextIO | None = None
        new_file = not Path(cls.filename).exists()

        try:
            # Open the file if it is closed or does not exist.
            file_obj = open(cls.filename, mode="a", newline="", encoding="utf-8")
            if file_obj.closed:
                file_obj = open(cls.filename, mode="a", newline="", encoding="utf-8")

            writer = csv.writer(file_obj)
            if new_file:
                writer.writerow(["generation", "fitness", *FEATURE_NAMES])
            write_this_to_file = [generation, round(fitness,1), *np.asarray(weights).tolist()]
            writer.writerow(write_this_to_file)
        finally:
            if file_obj is not None and not file_obj.closed:
                file_obj.close()

    # Having generated and collected the best performaing weights, 
    # mix and match them to see if we can squeeze out better performance.
    # Returns the new weights to try.
    @classmethod
    def create_combinations_of_best_weights(cls, max_combos=None):
        best_weights = [entry[2:] for entry in cls.weights_heapq]
        columns = [sorted(set(col)) for col in zip(*best_weights)]
        combos = [np.array(c) for c in product(*columns)]
        if max_combos is not None and len(combos) > max_combos:
            combos = random.sample(combos, max_combos)
        return combos
    
    # Display the contents of the heapq on the screen
    @classmethod
    def display(cls):
        temp = cls.weights_heapq.copy()
        while temp:
            print(heapq.heappop(temp))


    @staticmethod
    def apply_locks(weights, use_well):
        if not use_well:
            weights[FEATURE_NAMES.index("right_column")] = 0.0
        return weights

    
    @classmethod
    def best(cls):
        return np.array(max(cls.weights_heapq)[2:])

    @classmethod
    def run(cls, use_well, workers=4, rng_seed=0):
        random.seed(rng_seed)
        tag = "well" if use_well else "nowell"
        cls.__init__(tag)

        # Generation 0: Lee's weights plus mutated copies

        population = [np.array(LEE_WEIGHTS)]
        for _ in range(NUM_COMBOS + NUM_MUTANTS + TOP_K - 1):
            trial = np.array(LEE_WEIGHTS)
            cls.mutate_weights(trial)
            population.append(cls.apply_locks(trial, use_well))

        with Pool(workers) as pool:
            for gen in range(GENERATIONS):
                seeds = random.sample(SEED_POOL, FITNESS_SEEDS)
                scores = pool.map(fitness, [(w.tolist(), seeds, use_well) for w in population])

                # Selecation a fresh heap each generation
                # prev top k in population to re-score

                cls.weights_heapq = []
                for weights, score in zip(population, scores):
                    cls.queue_game_result(gen, score, weights)
                    cls.save_game_result(gen, score, weights)
                print(f"[{tag}] gen {gen}: best {max(scores):.0f}, mean {np.mean(scores):.0f}, "
                      f"weights {np.round(cls.best(), 2).tolist()}")

                # Next population = top k + crossover children + mutated top k

                elites = [np.array(e[2:]) for e in cls.weights_heapq]
                combos = cls.create_combinations_of_best_weights(max_combos=NUM_COMBOS)
                mutants = []
                for _ in range(NUM_MUTANTS):
                    trial = random.choice(elites).copy()
                    cls.mutate_weights(trial)
                    mutants.append(cls.apply_locks(trial, use_well))
                population = elites + combos + mutants
            final_seeds = random.sample(SEED_POOL, FITNESS_SEEDS * 2)
            elites = [np.array(e[2:]) for e in cls.weights_heapq]
            final = pool.map(fitness, [(w.tolist(), final_seeds, use_well) for w in elites])
        best = elites[int(np.argmax(final))]
        out = Path(f"results/ga_best_{tag}.json")
        out.write_text(json.dumps({
            "weights": [float(w) for w in best],
            "features": FEATURE_NAMES,
            "use_well": use_well, "fitness": max(final),
            "settings": {"generations": GENERATIONS, "top_k": TOP_K,
                         "num_combos": NUM_COMBOS, "num_mutants": NUM_MUTANTS, 
                         "fitness_seeds": FITNESS_SEEDS, "fitness_pieces": FITNESS_PIECES,
                         "rng_seed": rng_seed, "right_column_locked": not use_well},}, indent=2))
        print(f"[{tag}] best weights saved to {out}: {np.round(best, 3).tolist()}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--well", choices=["on", "off", "both"], default = "both")
    parser.add_argument("--workers", type=int,default=4)
    args = parser.parse_args()
    Path("results").mkdir(exist_ok=True)
    for use_well in {"on": [True], "off": [False], "both": [False, True]}[args.well]:
        genetic_algorithm.run(use_well, args.workers)
        
