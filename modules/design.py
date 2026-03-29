import itertools
import numpy as np
import random

def d_efficiency(matrix):
    xtx = matrix.T @ matrix
    return np.linalg.det(xtx)

def generate_maxdiff_design(items, set_size=4, n_sets=8):
    combos = list(itertools.combinations(items, set_size))

    best, best_score = None, -1

    for _ in range(50):
        sample = random.sample(combos, min(n_sets, len(combos)))

        mat = []
        for s in sample:
            mat.append([1 if i in s else 0 for i in items])

        mat = np.array(mat)
        score = d_efficiency(mat)

        if score > best_score:
            best = sample
            best_score = score

    return best