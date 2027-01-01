"""Final ranking shared by offline evaluation and serving."""

import numpy as np


def select_topk(scores, is_tail, seen_indices, k, min_tail_frac=0.0):
    if k < 1 or not 0 <= min_tail_frac <= 1:
        raise ValueError("Expected a positive k and a tail fraction between zero and one.")
    eligible = np.isfinite(scores)
    eligible[seen_indices] = False
    candidates = np.flatnonzero(eligible)
    k = min(k, len(candidates))

    def best(pool, count):
        if count == 0:
            return pool[:0]
        if count >= len(pool):
            return pool
        values = scores[pool]
        threshold = np.partition(values, len(pool) - count)[-count]
        above = pool[values > threshold]
        tied = pool[values == threshold]
        return np.concatenate((above, tied[:count - len(above)]))

    quota = int(np.ceil(k * min_tail_frac))
    reserved = best(candidates[is_tail[candidates]], quota) if quota else candidates[:0]
    eligible[reserved] = False
    remaining = best(np.flatnonzero(eligible), k - len(reserved))
    selected = np.concatenate((reserved, remaining))
    return selected[np.lexsort((selected, -scores[selected]))]
