import numpy as np

from kinematics import block_slices

def make_windows(block_id: np.ndarray, size: int, stride: int) -> list:
    block_slices_list = block_slices(block_id)
    windows = []
    for slice in block_slices_list:
        start, stop = slice
        if stop - start <= size:
            windows.append(slice)
            continue
        else:
            slices = list(map(lambda x: (x, x+size), range(start, stop - size + 1, stride)))
            if slices[-1][1] < stop:
                slices.append((stop - size, stop))
            windows.extend(slices)
    return windows

