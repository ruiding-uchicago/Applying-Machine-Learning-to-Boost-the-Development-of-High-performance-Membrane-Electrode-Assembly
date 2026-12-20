"""Model zoo. Every regressor is a Pipeline: median imputation -> clip to the training range ->
standardization -> estimator. Regressors from scikit-learn and the boosting libraries are wrapped in
TransformedTargetRegressor (standardized target); the torch nets standardize the target themselves.
Grids address the estimator through ``param_prefix(name)``.
"""
from __future__ import annotations

import importlib.util
import warnings

import numpy as np
from sklearn import ensemble, linear_model as lm, neighbors, svm, tree
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from . import config

NETS = {"ANN", "DBN"}
ENSEMBLES = {"VOTING", "STACKING"}
NAMES = {
    "TSR": "Theil-Sen", "POLY": "Polynomial", "RANSAC": "RANSAC", "PAR": "Passive aggressive",
    "GP": "Gaussian process", "HUBER": "Huber", "LSVR": "Linear SVR", "SGD": "SGD", "ARD": "ARD",
    "LARS": "LARS", "OMP": "OMP", "LASSO": "Lasso", "LASSOLARS": "LARS lasso", "ENET": "Elastic net",
    "LR": "Linear regression", "RIDGE": "Ridge", "BRIDGE": "Bayesian ridge", "DT": "Decision tree",
    "BAG": "Bagging", "ET": "Extra tree", "NUSVR": "Nu-SVR", "SVR": "SVR", "ADA": "AdaBoost",
    "DBN": "Deep belief network", "KNN": "k-nearest neighbours", "KR": "Kernel ridge", "RF": "Random forest",
    "GB": "Gradient boosting", "XGB": "XGBoost", "CAT": "CatBoost", "LGBM": "LightGBM",
    "ANN": "Neural network", "VOTING": "Voting", "STACKING": "Stacking",
}
REQUIRES = {"ANN": "torch", "DBN": "torch", "XGB": "xgboost", "LGBM": "lightgbm", "CAT": "catboost"}


def missing_dependency(name: str) -> str | None:
    """Package a model needs but cannot import (ensembles: any member's), else None."""
    names = config.ENSEMBLE_MEMBERS if name in ENSEMBLES else [name]
    for n in names:
        pkg = REQUIRES.get(n)
        if pkg and importlib.util.find_spec(pkg) is None:
            return pkg
    return None


def usable(names) -> tuple[list[str], list[str]]:
    """(models that can run, models skipped with a warning because a package is missing)."""
    ok, skipped = [], []
    for n in names:
        pkg = missing_dependency(n)
        if pkg:
            hint = " (pip install 'mea-boost[torch]')" if pkg == "torch" else ""
            warnings.warn(f"{n} skipped: {pkg} is not installed{hint}", stacklevel=2)
            skipped.append(n)
        else:
            ok.append(n)
    return ok, skipped


class TrainingRangeClip(TransformerMixin, BaseEstimator):
    """Clip each feature to the [min, max] of the rows seen in fit."""

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.lo_, self.hi_ = X.min(axis=0), X.max(axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, float), self.lo_, self.hi_)


def _final_estimator():
    f = config.STACKING_FINAL
    return getattr(lm, f["name"])(**f["params"])


def _base(name: str, params: dict | None = None):
    """Unwrapped estimator with the given hyper-parameters."""
    p = dict(params or {})
    if name == "POLY":
        return make_pipeline(PolynomialFeatures(degree=p.pop("degree", 2)), lm.LinearRegression(fit_intercept=False))
    if name in ENSEMBLES:
        members = p.pop("members", None) or {m: config.TUNED[m] for m in config.ENSEMBLE_MEMBERS}
        est = [(m.lower(), _base(m, mp)) for m, mp in members.items()]
        if name == "VOTING":
            return ensemble.VotingRegressor(est)
        return ensemble.StackingRegressor(est, final_estimator=_final_estimator())
    if name in NETS:
        from .nets import DBNRegressor, MLPRegressor
        return (MLPRegressor if name == "ANN" else DBNRegressor)(**p)
    if name == "PAR":  # passive-aggressive regression
        return lm.SGDRegressor(loss="epsilon_insensitive", penalty=None, learning_rate="pa1", **p)
    args = config.ESTIMATOR_ARGS.get(name, {})
    if name == "XGB":
        import xgboost
        return xgboost.XGBRegressor(**args, **p)
    if name == "LGBM":
        import lightgbm
        return lightgbm.LGBMRegressor(**args, **p)
    if name == "CAT":
        import catboost
        return catboost.CatBoostRegressor(**args, **p)
    cls = {
        "TSR": lm.TheilSenRegressor, "RANSAC": lm.RANSACRegressor,
        "GP": GaussianProcessRegressor, "HUBER": lm.HuberRegressor, "LSVR": svm.LinearSVR, "SGD": lm.SGDRegressor,
        "ARD": lm.ARDRegression, "LARS": lm.LarsCV, "OMP": lm.OrthogonalMatchingPursuitCV, "LASSO": lm.LassoCV,
        "LASSOLARS": lm.LassoLarsCV, "ENET": lm.ElasticNetCV, "LR": lm.LinearRegression, "RIDGE": lm.Ridge,
        "BRIDGE": lm.BayesianRidge, "DT": tree.DecisionTreeRegressor, "BAG": ensemble.BaggingRegressor,
        "ET": tree.ExtraTreeRegressor, "NUSVR": svm.NuSVR, "SVR": svm.SVR, "ADA": ensemble.AdaBoostRegressor,
        "KNN": neighbors.KNeighborsRegressor, "KR": KernelRidge, "RF": ensemble.RandomForestRegressor,
        "GB": ensemble.GradientBoostingRegressor,
    }[name]
    return cls(**p)


def regressor(name: str, params: dict | None = None) -> Pipeline:
    est = _base(name, params)
    if name not in NETS:
        est = TransformedTargetRegressor(regressor=est, transformer=StandardScaler(), check_inverse=False)
    impute = SimpleImputer(strategy="median", keep_empty_features=True)
    return Pipeline([("impute", impute), ("clip", TrainingRangeClip()), ("scale", StandardScaler()), ("model", est)])


def param_prefix(name: str) -> str:
    return "model__" if name in NETS else "model__regressor__"


def regressor_grid(name: str, profile: str = "quick") -> dict:
    """Search space for one regressor, keyed for the Pipeline; profile 'paper' is a single point (config.TUNED)."""
    if profile == "paper":
        return {}
    grid = (config.REGRESSOR_GRIDS if profile == "full" else config.QUICK_GRIDS)[name]
    pre = param_prefix(name)
    if name == "POLY":
        return {f"{pre}polynomialfeatures__degree": grid["degree"]}
    return {pre + k: v for k, v in grid.items()}


def strip_prefix(name: str, params: dict) -> dict:
    pre = param_prefix(name)
    out = {k[len(pre):]: v for k, v in params.items()}
    if name == "POLY" and "polynomialfeatures__degree" in out:
        out = {"degree": out.pop("polynomialfeatures__degree")}
    return out


def classifier(name: str, params: dict | None = None) -> Pipeline:
    """XGB, RF or DT classifier behind median imputation (no scaling: thresholds stay in physical units)."""
    p = dict(params or {})
    if name == "XGB":
        import xgboost
        est = xgboost.XGBClassifier(**config.ESTIMATOR_ARGS["XGB"], **p)
    elif name == "RF":
        est = ensemble.RandomForestClassifier(**config.ESTIMATOR_ARGS["RF_CLASSIFIER"], **p)
    else:
        est = tree.DecisionTreeClassifier(**p)
    return Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)), ("model", est)])


def classifier_setup(name: str, profile: str = "quick", feature_set: str = "all") -> tuple[dict, dict]:
    """(base hyper-parameters, Pipeline-keyed grid). feature_set 'all' = candidate set, 'selected' = top-k."""
    if profile == "paper":
        key = (name, feature_set) if (name, feature_set) in config.PAPER_CLASSIFIERS else (name, "all")
        if key not in config.PAPER_CLASSIFIERS:
            key = (name, "selected")
        return dict(config.PAPER_CLASSIFIERS[key]), {}
    if profile == "full":
        grid = config.CLASSIFIER_GRIDS_TOPK.get(name) if feature_set == "selected" else None
        grid = grid or config.CLASSIFIER_GRIDS[name]
    else:
        grid = config.QUICK_CLASSIFIER_GRIDS[name]
    return {}, {f"model__{k}": v for k, v in grid.items()}
