import numpy as np

from utils import lagged_cross_corr

FEATURE_NAMES = ["mean_dist", "min_dist", "std_dist", "vel_cc", "acc_cc",
                 "pd_dist", "pd_rbf", "rel_row_dist", "rel_col_dist", "rel_row_pd", "rel_col_pd"]
MAX_LAG = 12            
W_OFF, W_BALL, W_HOOP = 0.62, 0.11, 0.27
RBF_SIGMA = 4.0         


def expected_spot(opos: np.ndarray, ball_xy: np.ndarray, hoop: np.ndarray) -> np.ndarray:
    
    b = np.where(np.isnan(ball_xy)[:, None, :], opos, ball_xy[:, None, :])
    return W_OFF * opos + W_BALL * b + W_HOOP * np.asarray(hoop)[None, None, :]


def window_features(dpos, dvel, dacc, opos, ovel, oacc, ball_xy, hoop, max_lag: int = MAX_LAG) -> np.ndarray:
    dist = np.linalg.norm(dpos[:, :, None, :] - opos[:, None, :, :], axis=-1)                     
    spot = expected_spot(opos, ball_xy, hoop)                                                       
    pdd = np.linalg.norm(dpos[:, :, None, :] - spot[:, None, :, :], axis=-1)                       
    out = np.zeros((5, 5, len(FEATURE_NAMES)))
    mean_d, pd_d = dist.mean(0), pdd.mean(0)
    out[..., 0], out[..., 1], out[..., 2] = mean_d, dist.min(0), dist.std(0)
    for d in range(5):
        for o in range(5):
            out[d, o, 3] = lagged_cross_corr(dvel[:, d], ovel[:, o], max_lag)[0]
            out[d, o, 4] = lagged_cross_corr(dacc[:, d], oacc[:, o], max_lag)[0]
    out[..., 5] = pd_d
    out[..., 6] = np.exp(-pdd ** 2 / (2 * RBF_SIGMA ** 2)).mean(0)
    out[..., 7] = mean_d - mean_d.min(axis=1, keepdims=True)
    out[..., 8] = mean_d - mean_d.min(axis=0, keepdims=True)
    out[..., 9] = pd_d - pd_d.min(axis=1, keepdims=True)
    out[..., 10] = pd_d - pd_d.min(axis=0, keepdims=True)
    return out
