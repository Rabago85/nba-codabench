
import numpy as np
from scipy.optimize import linear_sum_assignment
from collections import defaultdict

def lagged_cross_corr(a: np.ndarray, b: np.ndarray, max_lag: int):
    
    n = min(len(a), len(b))

    if n < 3:
        return (0.0, 0)

    max_lag = min(abs(max_lag), n - 3)

    correlations = []

    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            a_lagged = a[lag:]
            b_lagged = b[:len(b) - lag]
        else:
            a_lagged = a[:len(a) + lag]
            b_lagged = b[-lag:]

        a_centered = a_lagged - a_lagged.mean(axis=0)
        b_centered = b_lagged - b_lagged.mean(axis=0)

        va = np.linalg.norm(a_centered)
        vb = np.linalg.norm(b_centered)

        if va * vb < 1e-12:
            corr = 0.0
        else:
            corr = np.sum(a_centered * b_centered) / (va * vb)

        correlations.append((float(corr), lag))

    
    return min(
        correlations,
        key=lambda x: (-x[0], abs(x[1]), x[1])
    )


def hungarian_assign(prob: np.ndarray) -> np.ndarray:
    
    if prob.shape != (5, 5):
        raise ValueError(f"Expected array shape (5, 5), got {prob.shape}")
    cost = -np.log(np.clip(prob, 1e-9, 1.0))
    _, cols = linear_sum_assignment(cost)
    return cols


def stitch_assignments(windows: list, assigns: np.ndarray, n_frames: int) -> np.ndarray:
    
    if not windows or len(windows) != len(assigns):
        raise ValueError("windows must be non-empty and match len(assigns)")

    def in_window(frame, window):
        return frame >= window[0] and frame < window[1]

    candidates = defaultdict(list) 

    for frame in range(n_frames):
        for idx, window in enumerate(windows):
            if in_window(frame, window):
                candidates[frame].append(idx)

    centers = {}
    for idx, window in enumerate(windows):
        centers[idx] = (window[0] + window[1] - 1) / 2

    result = np.empty((n_frames, 5), dtype=assigns.dtype)

    for frame in range(n_frames):
        options = candidates.get(frame)

        if not options:
            options = list(range(len(windows)))

        best_idx = min(
            options,
            key=lambda idx: abs(centers[idx] - frame)
        )

        result[frame] = assigns[best_idx]

    return result


def suppress_brief_changes(assign: np.ndarray, times: np.ndarray, min_duration_s: float) -> np.ndarray:
    
    result = assign.copy()

    if min_duration_s <= 0 or len(result) == 0:
        return result

    while True:
        changes = np.where(np.any(np.diff(result, axis=0) != 0, axis=1))[0] + 1
        indices = np.r_[0, changes, len(result)]

        intervals = list(zip(indices[:-1], indices[1:]))

        candidates = []
        for idx, (start, end) in enumerate(intervals[:-1]):
            duration = times[end] - times[start]

            if duration < min_duration_s:
                candidates.append((duration, start, end, idx))

        if not candidates:
            break

        _, start, end, idx = min(candidates, key=lambda x: (x[0], x[1]))

        if idx == 0:
            result[start:end] = result[end]
        else:
            result[start:end] = result[start - 1]

    return result
