
import numpy as np

HOOP_LEFT = np.array([5.25, 25.0])
HOOP_RIGHT = np.array([88.75, 25.0])


def attack_score(defense_xy: np.ndarray, offense_xy: np.ndarray) -> float:
    ox, dx = offense_xy[..., 0].mean(axis=1), defense_xy[..., 0].mean(axis=1)
    n = len(ox)
    last = slice(int(n * 0.6), n)
    return float((ox.mean() - 47.0) + (dx.mean() - 47.0) + (ox[last].mean() - 47.0))


def hoop_xy(defense_xy: np.ndarray, offense_xy: np.ndarray) -> np.ndarray:
    return HOOP_RIGHT if attack_score(defense_xy, offense_xy) >= 0 else HOOP_LEFT
