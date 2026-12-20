"""Module III-b: predict the whole polarization curve (OCV + V at 100..3000 mA cm-2) from the inputs.

ANN / DBN   one multi-output net; unreported points are masked out of the loss.
others      one regressor per current point (rows with that point reported).

Scores use the measured part of each curve (voltage above config.CURVE_FLOOR_V). Per curve:
R2 = r2_score over its points, RMSE in V, and the grid maximum of j*V for the measured and
predicted curves.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import make_scorer, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from . import config, data, models

TARGETS = config.CURVE_TARGETS
_J = np.array([0] + config.CURRENTS, float)      # current of each target column (OCV at 0)


def _neg_masked_mse(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    m = np.isfinite(y_true)
    return -float(np.mean((y_true[m] - y_pred[m]) ** 2))


class PointwiseCurve:
    """One fitted regressor per curve point; predict() returns an (n, 31) array."""

    def __init__(self, pipes: dict):
        self.pipes = pipes

    def predict(self, X):
        return np.column_stack([self.pipes[t].predict(X) for t in TARGETS])


def measured_mask(Y) -> np.ndarray:
    Y = np.asarray(Y, float)
    m = np.isfinite(Y)
    m[:, 1:] &= Y[:, 1:] > config.CURVE_FLOOR_V
    return m


def _net_setup(name, profile):
    """(hyper-parameters, search space) of a curve net for a profile."""
    quick = profile == "quick"
    if name == "ANN":
        return ((config.CURVE_ANN_QUICK, config.CURVE_ANN_QUICK_GRID) if quick
                else (config.CURVE_ANN, config.CURVE_ANN_GRID))
    return ((config.CURVE_DBN_QUICK, config.CURVE_DBN_QUICK_GRID) if quick
            else (config.CURVE_DBN, config.CURVE_DBN_GRID))


def train(name, X, Y, groups=None, profile="quick", search=False):
    """Fit a curve model on (X, Y). Nets: optional CV search scored by masked MSE (random draws in 'full')."""
    if name in models.NETS:
        params, space = _net_setup(name, profile)
        pipe = models.regressor(name, params)
        if search and profile != "paper":
            grid = {f"model__{k}": v for k, v in space.items()}
            kw = dict(cv=data.cv_splitter(groups is not None), scoring=make_scorer(_neg_masked_mse), n_jobs=1,
                      error_score=np.nan)
            s = (RandomizedSearchCV(pipe, grid, n_iter=config.CURVE_SEARCH_ITERS, **kw) if profile == "full"
                 else GridSearchCV(pipe, grid, **kw))
            return s.fit(X, Y, groups=groups).best_estimator_
        return pipe.fit(X, Y)
    pipes = {}
    for t in TARGETS:
        ok = Y[t].notna().to_numpy()
        g = None if groups is None else np.asarray(groups)[ok]
        gs = GridSearchCV(models.regressor(name, config.TUNED.get(name, {})), models.regressor_grid(name, profile),
                          cv=data.cv_splitter(g is not None), scoring="neg_mean_squared_error",
                          n_jobs=config.N_JOBS, error_score=np.nan)
        pipes[t] = gs.fit(X[ok], Y[t][ok], groups=g).best_estimator_
    return PointwiseCurve(pipes)


def curve_scores(Y_true, Y_pred, index=None) -> pd.DataFrame:
    Yt, Yp = np.asarray(Y_true, float), np.asarray(Y_pred, float)
    M = measured_mask(Yt)
    rows = []
    for k in range(len(Yt)):
        m = M[k]
        if m.sum() < config.CURVE_MIN_POINTS:
            continue
        rows.append({"row": None if index is None else index[k], "points": int(m.sum()),
                     "r2": r2_score(Yt[k, m], Yp[k, m]), "rmse_V": root_mean_squared_error(Yt[k, m], Yp[k, m]),
                     "mpd_grid_true": float(np.max(_J[m] * Yt[k, m])),
                     "mpd_grid_pred": float(np.max(_J[m] * Yp[k, m]))})
    return pd.DataFrame(rows)


def benchmark(names=("ANN",), features="selected", profile="quick", search=False, groups=None, df=None,
              verbose=True):
    """(summary per model, per-curve scores). Models whose package is missing get status 'skipped'."""
    names, skipped = models.usable(list(names))
    if not names:
        raise RuntimeError(f"no model could be fitted (skipped: {skipped})")
    df = data.load() if df is None else df
    feats = data.features(features)
    tr, te = data.split(df, groups=groups)
    Xtr, Ytr = df.iloc[tr][feats], df.iloc[tr][TARGETS]
    Xte, Yte = df.iloc[te][feats], df.iloc[te][TARGETS]
    g = data.group_labels(df.iloc[tr], groups)
    summary, per_curve = [], []
    for name in names:
        model = train(name, Xtr, Ytr, None if g is None else g.to_numpy(), profile, search)
        P = model.predict(Xte)
        sc = curve_scores(Yte, P, index=df.index[te])
        M = measured_mask(Yte)
        Yv = Yte.to_numpy(float)
        row = {"model": name, "status": "ok", "test_curves": len(sc), "mean_curve_r2": round(sc.r2.mean(), 4),
               "median_curve_r2": round(sc.r2.median(), 4), "mean_curve_rmse_V": round(sc.rmse_V.mean(), 4),
               "pooled_r2": round(r2_score(Yv[M], P[M]), 4),
               "pooled_rmse_V": round(root_mean_squared_error(Yv[M], P[M]), 4)}
        summary.append(row)
        per_curve.append(sc.assign(model=name))
        if verbose:
            print(f"{name:6s} curves {row['test_curves']}  mean R2 {row['mean_curve_r2']:.3f}  "
                  f"pooled R2 {row['pooled_r2']:.3f}  mean RMSE {row['mean_curve_rmse_V']:.4f} V")
    summary += [{"model": n, "status": "skipped"} for n in skipped]
    return pd.DataFrame(summary), pd.concat(per_curve, ignore_index=True)


def fit(name="ANN", features="selected", profile="quick", search=False, groups=None, df=None):
    """Curve model trained on every record."""
    ok, skipped = models.usable([name])
    if not ok:
        raise RuntimeError(f"no model could be fitted (skipped: {skipped})")
    df = data.load() if df is None else df
    feats = data.features(features)
    g = data.group_labels(df, groups)
    model = train(name, df[feats], df[TARGETS], None if g is None else g.to_numpy(), profile, search)
    model.mea_target_ = "curve"
    model.mea_features_ = feats
    return model


def predict(model, X: pd.DataFrame) -> pd.DataFrame:
    """Voltages, power densities and the grid maximum power density for each input row."""
    V = np.asarray(model.predict(X), float)
    out = pd.DataFrame(V, columns=TARGETS, index=X.index)
    P = data.curve_power(V[:, 1:])
    for j, col in enumerate(config.CURRENTS):
        out[f"p_{col}"] = P[:, j]
    out["mpd_grid"] = np.where(V[:, 1:] > config.CURVE_FLOOR_V, P, 0).max(axis=1)
    return out
