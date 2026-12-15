from itertools import permutations

import numpy as np

STATES = np.array(list(permutations(range(5))), dtype=np.int64)            


def state_evidence(logit: np.ndarray) -> np.ndarray:
    return logit[:, np.arange(5)[None, :], STATES].sum(axis=2)


def cusum_windows(logit: np.ndarray, threshold: float, warmup: int = 0) -> np.ndarray:
    E = state_evidence(logit)
    W = len(E)
    if threshold <= 0:
        return STATES[E.argmax(axis=1)]
    k = W if warmup <= 0 else max(1, min(warmup, W))
    cur = int(E[:k].sum(axis=0).argmax())
    S = np.zeros(120)
    since = np.zeros(120, dtype=np.int64)                                   
    state_of = np.full(W, cur, dtype=np.int64)
    for w in range(W):
        gain = E[w] - E[w, cur]
        was_zero = S <= 0
        S = np.maximum(0.0, S + gain)
        since = np.where(was_zero & (S > 0), w, since)
        S[cur] = 0.0
        best = int(S.argmax())
        if S[best] > threshold:
            state_of[since[best]:] = best                                   
            cur = best
            S[:] = 0.0
            since[:] = w + 1
    return STATES[state_of]
