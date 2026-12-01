import csv, random, heapq
import numpy as np
from itertools import product
from datetime import datetime
from typing import TextIO


class genetic_algorithm:

    @classmethod
    def __init__(cls):
        cls.filename = datetime.now().strftime("%H%M-%m-%d-%Y") + "-genetic.csv"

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
    def queue_game_result(cls, seed, input_lines, weights):

        # Save game result and wieghts to heapq
        heapq.heappush(cls.weights_heapq, (input_lines, seed, weights[0], weights[1], weights[2], weights[3]))
        if len(cls.weights_heapq) > 5:
            # This if statement enforces the number of top scores to keep.
            # Since most number of 'lines' is at the tail, pop() removes the lowest score.
            heapq.heappop(cls.weights_heapq)

    # Save lines and weights to a csv file (which enables record keeping of runs in the thousands).
    @classmethod
    def save_game_result(cls, seed, pieces, weights) -> None:
        """Save `pieces` and `weights` onto a single row in a CSV file."""
        file_obj: TextIO | None = None

        try:
            # Open the file if it is closed or does not exist.
            file_obj = open(cls.filename, mode="a", newline="", encoding="utf-8")
            if file_obj.closed:
                file_obj = open(cls.filename, mode="a", newline="", encoding="utf-8")

            write_this_to_file = [seed, pieces, *np.asarray(weights).tolist()]
            writer = csv.writer(file_obj)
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
