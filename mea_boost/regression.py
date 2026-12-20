"""Module III-a: maximum power density (mpd) regression with the 34-model zoo.

benchmark  tune each model by k-fold CV (R2 refit; R2, MSE, RMSE and MAE per fold, then mean and std)
           and report test metrics of the tuned model; the table is sorted by CV R2.
fit        train one model on all records (published hyper-parameters, or CV search) for prediction
           and optimization.
"""
from __future__ import annotations

import pickle
import time

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from . import config, data, models


def _search(name, profile, cv, members=None):
    """CV search over the profile grid, starting from config.TUNED for parameters the grid leaves out."""
    base = {**config.TUNED.get(name, {}), **({"members": members} if members else {})}
    est = models.regressor(name, base)
    grid = models.regressor_grid(name, profile)
    n_jobs = 1 if name in models.NETS else config.N_JOBS
    kw = dict(cv=cv, scoring=config.SCORING, refit=config.REFIT_METRIC, n_jobs=n_jobs, error_score=np.nan)
    n_iter = config.RANDOM_SEARCH_ITERS.get(name) if profile == "full" else None
    if n_iter:
        return RandomizedSearchCV(est, grid, n_iter=n_iter, **kw)
    return GridSearchCV(est, grid, **kw)


def _cv_summary(search) -> dict:
    i, r = search.best_index_, search.cv_results_
    out = {}
    for m in config.SCORING:
        sign = 1 if m == "r2" else -1
        out[f"cv_{m}"] = round(sign * r[f"mean_test_{m}"][i], 4)
        out[f"cv_{m}_std"] = round(r[f"std_test_{m}"][i], 4)
    return out


def test_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return {"test_r2": round(r2_score(y_true, y_pred), 4),
            "test_rmse": round(root_mean_squared_error(y_true, y_pred), 3),
            "test_mae": round(mean_absolute_error(y_true, y_pred), 3),
            "test_within_tol": round(float(np.mean(np.abs(y_true - y_pred) <= config.MPD_TOLERANCE)), 4)}


def benchmark(names=None, features="selected", profile="quick", groups=None, df=None, verbose=True) -> pd.DataFrame:
    """Compare regressors. VOTING/STACKING reuse the member hyper-parameters tuned in the same run.

    Models whose package is missing are skipped with a warning and listed with status 'skipped'."""
    names, skipped = models.usable(names or config.REGRESSORS)
    df = data.load() if df is None else df
    feats = data.features(features)
    tr, te = data.split(df, groups=groups)
    Xtr, ytr = df.iloc[tr][feats], df.iloc[tr]["mpd"]
    Xte, yte = df.iloc[te][feats], df.iloc[te]["mpd"]
    cv, g = data.cv(df.iloc[tr], groups=groups)
    tuned, rows = {}, []
    order = [n for n in names if n not in models.ENSEMBLES] + [n for n in names if n in models.ENSEMBLES]
    for name in order:
        members = None
        if name in models.ENSEMBLES:
            members = {m: tuned.get(m, config.TUNED[m]) for m in config.ENSEMBLE_MEMBERS}
        t0 = time.time()
        s = _search(name, profile, cv, members).fit(Xtr, ytr, groups=g)
        best = models.strip_prefix(name, s.best_params_)
        tuned[name] = {**config.TUNED.get(name, {}), **best}
        row = {"model": name, "name": models.NAMES[name], "status": "ok", **_cv_summary(s),
               **test_metrics(yte, s.best_estimator_.predict(Xte)),
               "seconds": round(time.time() - t0, 1), "best_params": best}
        rows.append(row)
        if verbose:
            print(f"{name:9s} CV R2 {row['cv_r2']:.3f}  test R2 {row['test_r2']:.3f}  test RMSE {row['test_rmse']:.1f}")
    if not rows:
        raise RuntimeError(f"no model could be fitted (skipped: {skipped})")
    out = pd.DataFrame(rows).sort_values("cv_r2", ascending=False)
    out = pd.concat([out, pd.DataFrame([{"model": n, "name": models.NAMES[n], "status": "skipped"}
                                        for n in skipped])], ignore_index=True) if skipped else out
    out = out.reset_index(drop=True)
    out.attrs.update(n_train=len(tr), n_test=len(te), features=feats, skipped=skipped)
    return out


def fit(name="ANN", features="selected", params=None, search=False, profile="quick", groups=None, df=None):
    """Pipeline trained on every record: config.TUNED, or a CV search first when search=True
    (profile 'quick' or 'full'; profile 'paper' always uses config.TUNED)."""
    ok, skipped = models.usable([name])
    if not ok:
        raise RuntimeError(f"no model could be fitted (skipped: {skipped})")
    df = data.load() if df is None else df
    feats = data.features(features)
    X, y = df[feats], df["mpd"]
    if search and profile != "paper":
        cv, g = data.cv(df, groups=groups)
        s = _search(name, profile, cv).fit(X, y, groups=g)
        params = {**config.TUNED.get(name, {}), **models.strip_prefix(name, s.best_params_)}
    params = config.TUNED.get(name, {}) if params is None else params
    pipe = models.regressor(name, params).fit(X, y)
    pipe.mea_target_ = "mpd"
    pipe.mea_params_ = params
    return pipe


def save(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_model(path):
    with open(path, "rb") as f:
        return pickle.load(f)
