"""Module IV: online optimization of MEA preparation and operating conditions.

A fitted mpd pipeline (regression.fit) is the objective. The user's catalyst is set by a case dict
(default config.CASE_PTCO), a bounds dict gives the variables (default config.SPACES[space]), and GA,
PSO or DE (scikit-opt) maximize the predicted mpd. Candidates go through the fitted pipeline; features
that are neither in the case nor optimized take the training median. Binary variables (config.BINARY) are
rounded before prediction.
"""
from __future__ import annotations

import multiprocessing
import time

import numpy as np
import pandas as pd

from . import config


def _sko():
    """GA, PSO, DE and set_run_mode from scikit-opt."""
    orig = multiprocessing.set_start_method
    multiprocessing.set_start_method = lambda *a, **k: None
    try:
        from sko.DE import DE
        from sko.GA import GA
        from sko.PSO import PSO
        from sko.tools import set_run_mode
    finally:
        multiprocessing.set_start_method = orig
    return GA, PSO, DE, set_run_mode


def candidates(pipe, P: np.ndarray, variables: list[str], case: dict) -> pd.DataFrame:
    """Rows in the model's feature order: case values, then the variables, NaN elsewhere."""
    feats = list(pipe.feature_names_in_)
    X = pd.DataFrame(np.nan, index=range(len(P)), columns=feats)
    for k, v in case.items():
        if k in X:
            X[k] = v
    for j, k in enumerate(variables):
        X[k] = np.round(P[:, j]) if k in config.BINARY else P[:, j]
    return X


def optimize(pipe, method="PSO", space="small", case=None, bounds=None, profile="quick") -> dict:
    """Maximize predicted mpd. case: {feature: value} held for the run; bounds: {feature: (lo, hi)}
    to optimize (default config.SPACES[space]). profile 'full' / 'paper' = config.OPTIMIZERS."""
    GA, PSO, DE, set_run_mode = _sko()
    case = config.CASE_PTCO if case is None else case
    bounds = bounds or config.SPACES[space]
    variables = list(bounds)
    lb = [float(bounds[v][0]) for v in variables]
    ub = [float(bounds[v][1]) for v in variables]

    def objective(P):
        P = np.atleast_2d(P)
        return -np.asarray(pipe.predict(candidates(pipe, P, variables, case)), float)

    set_run_mode(objective, "vectorization")
    opts = (config.OPTIMIZERS_QUICK if profile == "quick" else config.OPTIMIZERS)[method]
    n = len(variables)
    t0 = time.time()
    if method == "GA":
        opt = GA(func=objective, n_dim=n, lb=lb, ub=ub, **opts)
        best_x, best_y = opt.run()
        history = np.minimum.accumulate(np.ravel(opt.generation_best_Y))
    elif method == "PSO":
        opt = PSO(func=objective, n_dim=n, lb=lb, ub=ub, **opts)
        opt.run()
        best_x, best_y = opt.gbest_x, opt.gbest_y
        history = np.ravel(opt.gbest_y_hist)
    else:
        opt = DE(func=objective, n_dim=n, lb=lb, ub=ub, **opts)
        best_x, best_y = opt.run()
        history = np.minimum.accumulate(np.ravel(opt.generation_best_Y))
    best = candidates(pipe, np.atleast_2d(best_x), variables, case).iloc[0]
    return {"method": method, "space": space if bounds is config.SPACES.get(space) else "custom",
            "case": "default" if case is config.CASE_PTCO else "custom",
            "predicted_mpd": round(float(-np.ravel(best_y)[0]), 2), "seconds": round(time.time() - t0, 2),
            "best": {v: round(float(best[v]), 4) for v in variables},
            "history": [round(float(-h), 2) for h in history]}


def compare(pipe, space="small", case=None, bounds=None, profile="quick") -> pd.DataFrame:
    """GA vs PSO vs DE on the same space, population and iteration budget."""
    rows = [optimize(pipe, m, space, case, bounds, profile=profile) for m in ("GA", "PSO", "DE")]
    return pd.DataFrame([{k: r[k] for k in ("method", "predicted_mpd", "seconds")} | r["best"] for r in rows])
