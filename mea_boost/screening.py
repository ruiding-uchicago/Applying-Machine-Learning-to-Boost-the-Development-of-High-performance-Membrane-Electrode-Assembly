"""Module I: rank the 66 candidate features with an XGBoost (or RF) classifier of 'qualified'.

1. Tune the classifier by CV accuracy (GridSearchCV; profile 'paper' = SI Table S2 setting).
2. Rank features by importance of the tuned model (XGBoost F-score = split count; RF = impurity).
3. Refit on the top-k features the same way and compare CV and test metrics.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV

from . import config, data, models


def _fit(df, y, feats, model, profile, tr, te, feature_set, groups=None):
    cv, g = data.cv(df.iloc[tr], stratify=True, groups=groups)
    base, grid = models.classifier_setup(model, profile, feature_set)
    gs = GridSearchCV(models.classifier(model, base), grid, cv=cv, scoring="accuracy", n_jobs=config.N_JOBS,
                      error_score=np.nan)
    gs.fit(df.iloc[tr][feats], y.iloc[tr], groups=g)
    i = gs.best_index_
    pred = gs.best_estimator_.predict(df.iloc[te][feats])
    rep = classification_report(y.iloc[te], pred, output_dict=True, zero_division=0)
    return gs.best_estimator_, {
        "n_features": len(feats),
        "params": {**base, **{k.removeprefix("model__"): v for k, v in gs.best_params_.items()}},
        "cv_accuracy": [round(gs.cv_results_["mean_test_score"][i], 4), round(gs.cv_results_["std_test_score"][i], 4)],
        "test": {"accuracy": round(accuracy_score(y.iloc[te], pred), 4),
                 **{f"{c}_{m}": round(rep[c][m], 4) for c in ("0", "1") if c in rep
                    for m in ("precision", "recall", "f1-score")}},
    }


def importance(pipe, feats, kind="weight") -> pd.Series:
    est = pipe.named_steps["model"]
    if hasattr(est, "get_booster"):
        score = est.get_booster().get_score(importance_type=kind)
        vals = [score.get(f"f{i}", 0.0) for i in range(len(feats))]
    else:
        vals = est.feature_importances_
    return pd.Series(vals, index=feats, name="importance").sort_values(ascending=False)


def rank_features(model="XGB", features="all", top_k=None, standard="doe", profile="quick", groups=None,
                  df=None) -> dict:
    """Ranking on the candidate set, then the same protocol on the top-k subset."""
    df = data.load() if df is None else df
    y = data.qualified(df, standard)
    feats = data.features(features)
    top_k = top_k or config.SELECT["top_k"]
    tr, te = data.split(df, y, stratify=True, groups=groups)
    pipe, full = _fit(df, y, feats, model, profile, tr, te, "all", groups)
    imp = importance(pipe, feats, config.SELECT["importance"])
    top = list(imp.index[:top_k])
    _, sub = _fit(df, y, top, model, profile, tr, te, "selected", groups)
    return {"model": model, "profile": profile, "label": f"qualified ({standard})", "n_train": len(tr),
            "n_test": len(te), "all_features": full, "top_k_features": sub, "top": top,
            "importance": imp.round(4).to_dict()}
