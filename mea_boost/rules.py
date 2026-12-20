"""Module II: interpretable decision aids for a high-performance MEA.

decision_tree   CART classifier of 'qualified' on the selected features; rules as text in physical units.
transactions    each record as a basket of interval items (config.APRIORI_BINS) plus a high/low MPD item.
apriori_rules   frequent pairs mined with Apriori; rules "condition -> high MPD" ranked by lift.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV
from sklearn.tree import export_text

from . import config, data, models


def decision_tree(features="selected", standard="doe", profile="quick", groups=None, df=None) -> dict:
    """Tune depth/criterion by CV (profile 'paper' = SI Table S2 tree), report test metrics and
    export the rules of the tuned tree as text."""
    df = data.load() if df is None else df
    y = data.qualified(df, standard)
    feats = data.features(features)
    tr, te = data.split(df, y, stratify=True, groups=groups)
    cv, g = data.cv(df.iloc[tr], stratify=True, groups=groups)
    base, grid = models.classifier_setup("DT", profile, "selected")
    gs = GridSearchCV(models.classifier("DT", base), grid, cv=cv, scoring="accuracy", n_jobs=config.N_JOBS)
    gs.fit(df.iloc[tr][feats], y.iloc[tr], groups=g)
    pipe = gs.best_estimator_
    pred = pipe.predict(df.iloc[te][feats])
    rep = classification_report(y.iloc[te], pred, output_dict=True, zero_division=0)
    return {
        "pipeline": pipe,
        "params": {**base, **{k.removeprefix("model__"): v for k, v in gs.best_params_.items()}},
        "cv_accuracy": round(gs.best_score_, 4),
        "test": {"accuracy": round(accuracy_score(y.iloc[te], pred), 4),
                 **{f"{c}_{m}": round(rep[c][m], 4) for c in ("0", "1") if c in rep
                    for m in ("precision", "recall")}},
        "rules": export_text(pipe.named_steps["model"], feature_names=feats, **config.TREE_EXPORT),
    }


def _item(col: str, x: float) -> str | None:
    if np.isnan(x):
        return None                                   # unreported: no item for this feature
    if col == "gde":
        return "GDE" if x >= 0.5 else "CCM"
    if col == "o2_fraction":
        return "oxygen cathode" if x >= 0.5 else "air cathode"
    edges, exact = config.APRIORI_BINS[col]
    if x in exact:
        return f"{col} = {x:g}"
    for lo, hi in zip(edges[:-1], edges[1:]):
        if (lo < x <= hi) or (x == lo == edges[0]):
            return f"{col} > {lo:g}" if hi == np.inf else f"{col} in ({lo:g}, {hi:g}]"
    return f"{col} > {edges[-1]:g}" if x > edges[-1] else f"{col} < {edges[0]:g}"


def transactions(df: pd.DataFrame | None = None, standard="high") -> list[list[str]]:
    df = data.load() if df is None else df
    cols = list(config.APRIORI_BINS) + ["gde", "o2_fraction"]
    label = data.qualified(df, standard).map({1: "high MPD", 0: "low MPD"})
    out = []
    for (_, row), lab in zip(df[cols].iterrows(), label):
        items = [_item(c, float(row[c])) for c in cols]
        out.append([i for i in items if i] + [lab])
    return out


def apriori_rules(standard="high", min_support=None, min_confidence=None, target="high MPD",
                  df=None) -> pd.DataFrame:
    """Rules X -> target from itemsets of length <= config.APRIORI['max_len'], sorted by lift.
    target=None returns every rule."""
    from mlxtend.frequent_patterns import apriori, association_rules
    from mlxtend.preprocessing import TransactionEncoder

    a = config.APRIORI
    tx = transactions(df, standard=standard)
    te = TransactionEncoder()
    onehot = pd.DataFrame(te.fit(tx).transform(tx), columns=te.columns_)
    freq = apriori(onehot, min_support=min_support or a["min_support"], use_colnames=True, max_len=a["max_len"])
    rules = association_rules(freq, num_itemsets=len(onehot), metric="confidence",
                              min_threshold=min_confidence or a["min_confidence"])
    rules["antecedent"] = rules["antecedents"].map(lambda s: " & ".join(sorted(s)))
    rules["consequent"] = rules["consequents"].map(lambda s: " & ".join(sorted(s)))
    if target:
        rules = rules[rules["consequent"] == target]
    rules["count"] = (rules["support"] * len(onehot)).round().astype(int)
    cols = ["antecedent", "consequent", "support", "confidence", "lift", "count"]
    return rules[cols].sort_values("lift", ascending=False).reset_index(drop=True)
