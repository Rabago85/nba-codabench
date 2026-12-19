from itertools import permutations

import numpy as np

STATES = np.array(list(permutations(range(5))), dtype=np.int64)            


def state_evidence(logit: np.ndarray) -> np.ndarray:
    return logit[:, np.arange(5)[None, :], STATES].sum(axis=2)


def cusum_windows(logit: np.ndarray, threshold: float, warmup: int = 0, floor: float = 0.0) -> np.ndarray:
    evidence = state_evidence(logit)
    num_windows = len(evidence)
    total_states = 120
    
    if threshold <= 0:
        return STATES[evidence.argmax(axis=1)]
    
    k = num_windows if warmup <= 0 else max(1, min(warmup, num_windows))
    cur_state = evidence[:k].sum(axis = 0).argmax()
    cur_sums = np.zeros(total_states)
    window_tracker = np.zeros(total_states)
    states = np.full(num_windows, cur_state)
    
    for window in range(num_windows):
        gain = evidence[window] - evidence[window, cur_state]
        cur_sums = np.clip(cur_sums + gain, 0.0, None)
        cur_sums[cur_state] = 0.0
        window_tracker = np.where(cur_sums <= (floor if window > 0 else 0.0), window + 1, window_tracker)
        best_idx = cur_sums.argmax()
        best_sum = cur_sums[best_idx]
        
        if best_sum > threshold:
            window_to_backdate = int(window_tracker[best_idx])
            states[window_to_backdate:] = best_idx
            cur_state = best_idx
            cur_sums[:] = 0.0
            window_tracker[:] = window + 1
    
    return STATES[states]