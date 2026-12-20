"""Descriptive views of the database: feature correlations and cathode Pt usage over the years."""
from __future__ import annotations

import pandas as pd

from . import data


def correlation(features="selected", method="spearman", df=None) -> pd.DataFrame:
    """Pairwise correlation on reported values (spearman, pearson or kendall)."""
    df = data.load() if df is None else df
    return df[data.features(features)].corr(method=method)


def pt_usage(df=None) -> pd.DataFrame:
    """Per record: year, cathode gas, cathode Pt loading, mass activity, mpd and cathode Pt use (g kW-1)."""
    df = data.load() if df is None else df
    out = df[["year", "cathode_pt_loading", "mass_activity", "mpd"]].copy()
    out.insert(1, "gas", data.gas(df))
    out["pt_g_per_kw"] = df["cathode_pt_loading"] / df["mpd"] * 1000
    return out


def pt_usage_by_year(df=None) -> pd.DataFrame:
    """Median and count of cathode loading, mpd and Pt use per year and cathode gas (flat columns)."""
    t = pt_usage(df).groupby(["year", "gas"])[["cathode_pt_loading", "mpd", "pt_g_per_kw"]].agg(["median", "count"])
    t.columns = [f"{c}_{s}" for c, s in t.columns]
    return t.round(3).reset_index()
