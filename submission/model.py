
import json
from pathlib import Path

import numpy as np

import features
from decode import cusum_windows
from kinematics import block_slices, smooth_kinematics
from orientation import hoop_xy
from utils import hungarian_assign, stitch_assignments, suppress_brief_changes
from windows import make_windows


class Model:
    def __init__(self, submission_dir):
        cfg = json.loads((Path(submission_dir) / "config.json").read_text())
        self.cfg = cfg
        self.w = np.asarray(cfg["coef"], dtype=float)
        self.b = float(cfg["intercept"])
        self.mean = np.asarray(cfg["mean"], dtype=float)
        self.scale = np.asarray(cfg["scale"], dtype=float)
        self.names = list(cfg["feature_names"])
        if self.names != features.FEATURE_NAMES:
            raise ValueError("config feature_names do not match features.FEATURE_NAMES")
        self.size, self.stride = int(cfg["window_size"]), int(cfg["window_stride"])
        self.max_lag = int(cfg["max_lag"])
        self.min_duration = float(cfg["minimum_assignment_seconds"])
        self.threshold = float(cfg.get("switch_threshold", 0.0))
        self.warmup = int(cfg.get("warmup_windows", 0))

    def logit(self, F: np.ndarray) -> np.ndarray:
        """F (..., n_features) -> log-odds (...). Plain numpy logistic regression."""
        return ((F - self.mean) / self.scale) @ self.w + self.b

    def score(self, F: np.ndarray) -> np.ndarray:
        """F (..., n_features) -> probability (...)."""
        return 1.0 / (1.0 + np.exp(-np.clip(self.logit(F), -60, 60)))

    def predict(self, tracking):
        defense = np.asarray(tracking["defense_xy"], dtype=float)
        offense = np.asarray(tracking["offense_xy"], dtype=float)
        ball = np.asarray(tracking["ball_xyz"], dtype=float)[:, :2]
        times = np.asarray(tracking["time"], dtype=float)
        blocks = np.asarray(tracking["block_id"])
        off_ids = np.asarray(tracking["offensive_ids"])
        n = len(times)

        dpos, dvel, dacc = smooth_kinematics(defense, blocks, times=times)
        opos, ovel, oacc = smooth_kinematics(offense, blocks, times=times)
        hoop = hoop_xy(defense, offense)

        wins = make_windows(blocks, self.size, self.stride)
        Z = np.empty((len(wins), 5, 5))
        for k, (a, b) in enumerate(wins):
            F = features.window_features(dpos[a:b], dvel[a:b], dacc[a:b], opos[a:b], ovel[a:b], oacc[a:b],
                                         ball[a:b], hoop, self.max_lag)
            Z[k] = self.logit(F)
        window_assign = np.empty((len(wins), 5), dtype=np.int64)
        win_block = np.array([blocks[a] for a, _ in wins])
        for blk in np.unique(win_block):                                    
            idx = np.flatnonzero(win_block == blk)
            if self.threshold > 0:
                window_assign[idx] = cusum_windows(Z[idx], self.threshold, self.warmup)
            else:
                for k in idx:
                    window_assign[k] = hungarian_assign(1.0 / (1.0 + np.exp(-np.clip(Z[k], -60, 60))))

        slots = stitch_assignments(wins, window_assign, n)
        for a, b in block_slices(blocks):
            slots[a:b] = suppress_brief_changes(slots[a:b], times[a:b], self.min_duration)
        return off_ids[slots].astype(np.int64)
