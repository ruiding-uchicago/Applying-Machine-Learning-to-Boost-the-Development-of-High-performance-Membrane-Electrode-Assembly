"""Load the MEA database in canonical column names, derive labels and build CV splitters.

data/mea_records.csv   918 PEMFC single-cell records from 293 articles (2003-2020), 156 columns:
                       provenance, the 66 candidate features, extra catalyst / half-cell / cell details,
                       maximum power density (mpd), OCV, the polarization curve and the power curve
                       at 100..3000 mA cm-2, and the Pt-usage view.
Column meanings and units: references/data.md.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import (GroupKFold, GroupShuffleSplit, KFold, StratifiedGroupKFold,
                                     StratifiedKFold, train_test_split)

from . import config

_PKG = Path(__file__).resolve().parent
DATA_DIR = _PKG / "data" if (_PKG / "data").is_dir() else _PKG.parent / "data"  # installed | source tree
RECORDS_CSV = DATA_DIR / "mea_records.csv"

_METALS = ["Pt", "Pd", "Au", "Ir", "Ru", "Ni", "Co", "Fe", "Mn", "Zn", "Cu", "Ti", "Cr", "Mo", "Ag", "V",
           "Sc", "W", "Os", "Ga"]
_MIX = ["N", "Sn", "S", "O", "Ti", "Ta", "Nb", "Si", "W"]
COLUMNS = {  # CSV header -> canonical name (all 156 columns)
    "Title": "title", "Corresponding Author": "corresponding_author", "Country": "country",
    "Institute": "institute", "Year": "year", "Sample Name": "sample",
    **{f"{e} at% in Metal Element": f"{e.lower()}_at_metal" for e in _METALS},
    "Total Metal Mass Ratio (wt%)": "metal_wt",
    **{f"{e} at% in Catalyst": f"{e.lower()}_at_mix" for e in _MIX},
    "Carbon Support Mass Ratio (wt%)": "carbon_wt",
    "Particle Diameter (nm)": "particle_nm",
    "Particle Size Variance": "particle_var",
    "Carbon Support Type": "support_type",
    "Carbon Support Particle Diameter (nm)": "support_particle_nm",
    "Support BET Surface Area (m2/g)": "support_bet",
    "Special Structure": "structure",
    "Nanostructure Particle (0/1)": "nano_particle",
    "Nanostructure Nanowire (0/1)": "nano_wire",
    "Nanostructure Core-Shell (0/1)": "nano_core_shell",
    "Wet Reduction Temperature (degC)": "wet_red_T",
    "Wet Reduction Time (min)": "wet_red_time",
    "Microwave (0/1)": "microwave",
    "Reducing Agent": "reductant",
    "Reductant Polyol (0/1)": "red_polyol",
    "Annealing Reduction (0/1)": "anneal_reduction",
    "Reductant Inorganic (0/1)": "red_inorganic",
    "Reductant Organic (0/1)": "red_organic",
    "Wet Reduction pH": "wet_red_ph",
    "Annealing Temperature (degC)": "anneal_T",
    "Annealing Time (h)": "anneal_time_h",
    "Annealing Atmosphere H2 (0/1)": "anneal_reductive",
    "Annealing Atmosphere Inert (0/1)": "anneal_inert",
    "ECSA (m2/g)": "ecsa",
    "Mass Activity (mA mg-1)": "mass_activity",
    "Specific Activity (mA cm-2)": "specific_activity",
    "Half-Wave Potential (V vs RHE)": "half_wave_V",
    "Onset Potential (V vs RHE)": "onset_V",
    "ADT Cycles": "adt_cycles",
    "Half-Wave Potential Loss after ADT (mV)": "adt_half_wave_loss_mV",
    "Mass Activity Loss after ADT (mA mg-1)": "adt_ma_loss",
    "Specific Activity Loss after ADT (mA cm-2)": "adt_sa_loss",
    "I/C Ratio (Ionomer/Catalyst)": "ic_ratio",
    "Active Area (cm2)": "active_area",
    "Cathode Pt Loading (mgPt cm-2)": "cathode_pt_loading",
    "Anode Pt Loading (mgPt cm-2)": "anode_pt_loading",
    "Anode Catalyst x wt% Pt/C": "anode_pt_wt",
    "Membrane": "membrane",
    "Membrane Thickness (um)": "membrane_um",
    "Hot Press Temperature (degC)": "hp_T",
    "Hot Press Time (min)": "hp_time",
    "Hot Press Pressure (MPa)": "hp_pressure",
    "Humidity (%)": "humidity",
    "GDE for 1 / CCM for 0": "gde",
    "Cell Temperature (degC)": "cell_T",
    "Anode Gas (H2) Flow Rate (ml min-1)": "anode_flow",
    "Cathode Gas (O2/air) Flow Rate (ml min-1)": "cathode_flow",
    "Anode Stoichiometry": "anode_stoich",
    "Cathode Stoichiometry": "cathode_stoich",
    "Anode Flow from Stoichiometry (ml min-1)": "anode_flow_stoich",
    "Cathode Flow from Stoichiometry (ml min-1)": "cathode_flow_stoich",
    "Back Pressure (MPa)": "back_pressure",
    "Current Decay at 0.6 V (mA cm-2)": "current_decay_0p6V",
    "Cathode Gas Oxygen Ratio": "o2_fraction",
    "Maximum Power Density (mW cm-2)": "mpd",
    "Maximum Power Density on Curve Grid (mW cm-2)": "mpd_grid",
    "Qualified (0/1)": "qualified",
    "Open Circuit Voltage (V)": "ocv",
    **{f"Voltage at {j} mA cm-2 (V)": f"v_{j}" for j in config.CURRENTS},
    **{f"Power Density at {j} mA cm-2 (mW cm-2)": f"p_{j}" for j in config.CURRENTS},
    "Maximum of Grid Power Density (mW cm-2)": "p_grid_max",
    "Pt Use (g kW-1)": "pt_g_per_kw",
}
ALL_FEATURES = config.CANDIDATE_FEATURES


def load(path=None) -> pd.DataFrame:
    """The database (or a table with the same columns at `path`) in canonical column names.

    Headers may be the CSV headers or the canonical names; an empty cell is a missing value.
    """
    df = pd.read_csv(path or RECORDS_CSV, keep_default_na=False, na_values=[""])
    return df.rename(columns=COLUMNS)


def features(which="selected") -> list[str]:
    """'selected' (27, config.SELECTED_FEATURES), 'all' (66) or an explicit list."""
    if isinstance(which, (list, tuple)):
        return list(which)
    return {"selected": config.SELECTED_FEATURES, "all": ALL_FEATURES}[which]


def gas(df: pd.DataFrame) -> pd.Series:
    """'air' or 'oxygen' from the cathode-gas O2 fraction."""
    mid = (config.GAS["air"] + config.GAS["oxygen"]) / 2
    return pd.Series(np.where(df["o2_fraction"] < mid, "air", "oxygen"), index=df.index)


def thresholds(standard="doe") -> tuple[float, float]:
    """(air, oxygen) mpd thresholds; 'doe' = config.QUALIFIED, else a key of config.APRIORI_STANDARDS."""
    if standard == "doe":
        return config.QUALIFIED["air"], config.QUALIFIED["oxygen"]
    return config.APRIORI_STANDARDS[standard]


def qualified(df: pd.DataFrame, standard="doe") -> pd.Series:
    """1 if mpd reaches the gas-specific threshold, else 0."""
    air, oxy = thresholds(standard)
    bar = np.where(gas(df) == "air", air, oxy)
    return pd.Series((df["mpd"].to_numpy() >= bar).astype(int), index=df.index, name="qualified")


def _key(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().map(lambda t: re.sub(r"[^a-z0-9]", "", t))


def group_labels(df: pd.DataFrame, groups: str | None = None) -> pd.Series | None:
    """Normalized values of column `groups` (default config.SPLIT["groups"]); None if unset."""
    col = config.SPLIT["groups"] if groups is None else groups
    return _key(df[col]) if col else None


def split(df: pd.DataFrame, y: pd.Series | None = None, stratify: bool = False, groups: str | None = None):
    """Positional (train_idx, test_idx)."""
    ts, g = config.SPLIT["test_size"], group_labels(df, groups)
    idx = np.arange(len(df))
    if g is None:
        return train_test_split(idx, test_size=ts, stratify=y if stratify else None)
    if stratify:
        k = max(2, round(1 / ts))
        return next(StratifiedGroupKFold(k, shuffle=True).split(idx, y, g))
    return next(GroupShuffleSplit(1, test_size=ts).split(idx, groups=g))


def cv_splitter(grouped: bool, stratify: bool = False, folds: int | None = None):
    k = folds or config.SPLIT["cv_folds"]
    if grouped:
        return StratifiedGroupKFold(k, shuffle=True) if stratify else GroupKFold(k, shuffle=True)
    return StratifiedKFold(k, shuffle=True) if stratify else KFold(k, shuffle=True)


def cv(df: pd.DataFrame, stratify: bool = False, folds: int | None = None, groups: str | None = None):
    """(splitter, group labels) for k-fold cross-validation on the rows of df."""
    g = group_labels(df, groups)
    return cv_splitter(g is not None, stratify, folds), (None if g is None else g.to_numpy())


def curve_power(V) -> np.ndarray:
    """Power density (mW cm-2) at config.CURRENTS from voltages v_100..v_3000."""
    return np.asarray(V, float) * np.asarray(config.CURRENTS, float)


def summary(df: pd.DataFrame | None = None) -> dict:
    df = load() if df is None else df
    q = qualified(df)
    out = {
        "records": len(df), "columns": df.shape[1],
        "years": [int(df.year.min()), int(df.year.max())] if "year" in df else None,
        "cathode_gas": gas(df).value_counts().to_dict(),
        "mpd_mW_cm2": df.mpd.describe().round(1).to_dict(),
        "qualified": {"rule_mW_cm2": config.QUALIFIED, "positives": int(q.sum())},
        "features": {"all": len(ALL_FEATURES), "selected": len(config.SELECTED_FEATURES)},
        "missing_in_selected": {c: int(n) for c, n in df[config.SELECTED_FEATURES].isna().sum().items() if n},
        "curve_points": len(config.CURVE_TARGETS),
    }
    if "title" in df:
        out["source_titles"] = int(_key(df["title"]).nunique())
    if "pt_g_per_kw" in df:
        out["pt_use_records"] = int(df["pt_g_per_kw"].notna().sum())
    return out
