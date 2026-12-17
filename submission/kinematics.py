import numpy as np
from scipy.signal import savgol_filter

FRAME_DT = 0.04          
WINDOW = 11              
POLYORDER = 2


def block_slices(block_id: np.ndarray) -> list:
    change_idx = list(map(int, np.flatnonzero(np.diff(block_id)) + 1))
    change_idx_full = [0] + change_idx + [len(block_id)]
    return list(zip(change_idx_full[:-1], change_idx_full[1:]))


def _sg(x: np.ndarray, deriv: int, window: int, poly: int, dt: float) -> np.ndarray:
    return savgol_filter(x, window, poly, deriv=deriv, delta=dt, axis=0, mode="interp")


TELEPORT_FT_S = 60.0     


def _runs(block_id: np.ndarray, xy_k: np.ndarray, times: np.ndarray, teleport: float) -> list:
    brk = np.zeros(len(block_id), bool)
    brk[1:] = block_id[1:] != block_id[:-1]
    if teleport and len(xy_k) > 1:
        step = np.linalg.norm(np.diff(xy_k, axis=0), axis=1) / np.maximum(np.diff(times), 1e-3)
        brk[1:] |= step > teleport
    edges = np.r_[0, np.flatnonzero(brk), len(brk)]
    return list(zip(edges[:-1], edges[1:]))


def smooth_kinematics(xy: np.ndarray, block_id: np.ndarray, window: int = WINDOW, polyorder: int = POLYORDER,
                      dt: float = FRAME_DT, times: np.ndarray = None, teleport: float = TELEPORT_FT_S):
    xy = np.asarray(xy, dtype=float)
    block_id = np.asarray(block_id)
    times = np.arange(len(xy)) * dt if times is None else np.asarray(times, dtype=float)
    pos, vel, acc = np.empty_like(xy), np.zeros_like(xy), np.zeros_like(xy)
    for k in range(xy.shape[1]):
        for a, b in _runs(block_id, xy[:, k], times, teleport):
            n = b - a
            seg = xy[a:b, k]
            w = min(window, n if n % 2 else n - 1)
            if w < 3:
                pos[a:b, k] = seg
                continue
            p = min(polyorder, w - 1)
            pos[a:b, k] = _sg(seg, 0, w, p, dt)
            vel[a:b, k] = _sg(seg, 1, w, p, dt)
            acc[a:b, k] = _sg(seg, 2, w, p, dt) if p >= 2 else 0.0
    return pos, vel, acc
