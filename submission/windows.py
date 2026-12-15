import numpy as np

from kinematics import block_slices


def make_windows(block_id: np.ndarray, size: int, stride: int) -> list:
    
    out = []
    for a, b in block_slices(np.asarray(block_id)):
        if b - a <= size:
            out.append((a, b))
            continue
        starts = list(range(a, b - size + 1, stride))
        if starts[-1] + size < b:
            starts.append(b - size)
        out += [(s, s + size) for s in starts]
    return out
