---
name: mea-boost
description: Four-module ML workflow for PEMFC membrane electrode assemblies (MEA), built on 918 literature single-cell tests. Module I screens 66 catalyst, preparation and operating features. Module II gives decision-tree and Apriori design rules. Module III benchmarks 34 regressors for maximum power density and predicts whole polarization curves. Module IV runs GA/PSO/DE optimization of MEA conditions for a given catalyst. Use it to query the database, rank factors, train or compare predictors with the published or searched hyper-parameters, predict a new MEA, or propose preparation and operating conditions.
license: MIT
---

# mea_boost: agent-ready MEA design workflow

This repository is self-contained and is the preferred starting point: the data table and the code for every stage are here.

Read this file first. Open a `references/` page only when the task needs it.

## What is here

- `data/mea_records.csv`: 918 records × 156 columns (0.71 MB). Each record holds provenance, the 66 candidate features, further catalyst, half-cell and cell details, the maximum power density `mpd` (mW cm⁻²), the OCV, the polarization and power curves at 100–3000 mA cm⁻², and the Pt-usage view.
- `mea_boost/`: one module per stage. `mea_boost/config.py` holds every setting: search grids, the hyper-parameters the study selected (`TUNED`, `PAPER_CLASSIFIERS`, `CURVE_ANN`, `OPTIMIZERS`), the model each module used (`PAPER_MODELS`), decision thresholds, Apriori bins and the optimization case.
- Your own table with the same columns: CLI `--data PATH` on any command, Python `data.load(PATH)` or the `df=` argument of each entry point.

## Setup

```bash
pip install -e .            # core: pandas, scikit-learn, xgboost, lightgbm, catboost, mlxtend, scikit-opt
pip install -e '.[torch]'   # + PyTorch for the ANN / DBN models (Module III model, Module IV objective)
```

Without PyTorch, ANN and DBN are skipped with a warning and listed as `skipped` in the output.

## Fast paths (CLI prints one JSON or one CSV)

```bash
python -m mea_boost info                                          # data overview
python -m mea_boost screen --model XGB --top 27                   # Module I: feature ranking, before/after screening
python -m mea_boost screen --model XGB --top 27 --profile paper   # Module I with the published XGBoost setting
python -m mea_boost tree                                          # Module II: decision tree, rules in field "rules"
python -m mea_boost rules --standard high                         # Module II: Apriori rules -> high MPD, by lift
python -m mea_boost benchmark --models ANN LGBM XGB RF            # Module III: regressor comparison on mpd
python -m mea_boost benchmark --models ANN LGBM XGB RF --profile paper   # published hyper-parameters, no search
python -m mea_boost curve --models ANN                            # Module III: polarization-curve scores
python -m mea_boost fit --model ANN --out mpd.pkl                 # mpd model on all records (config.TUNED)
python -m mea_boost curve-fit --model ANN --out curve.pkl         # curve model on all records
python -m mea_boost predict --model mpd.pkl --input '{"cathode_pt_loading": 0.2, "membrane_um": 15, "mass_activity": 450, "o2_fraction": 0.21}'
python -m mea_boost predict --model curve.pkl --input '{"cathode_pt_loading": 0.2, "membrane_um": 15, "mass_activity": 450, "o2_fraction": 0.21}'
python -m mea_boost optimize --model mpd.pkl --method all --space small    # Module IV: GA vs PSO vs DE
python -m mea_boost optimize --model mpd.pkl --method PSO --space large --case '{"pt_at_metal": 100, "metal_wt": 40, "carbon_wt": 60, "particle_nm": 3, "ecsa": 80, "mass_activity": 250, "cathode_pt_loading": 0.2, "o2_fraction": 0.21}' --bounds '{"ic_ratio": [0.6, 1], "membrane_um": [15, 50], "hp_T": [110, 140], "back_pressure": [0, 0.2]}'
python -m mea_boost corr --features selected --method spearman    # correlation matrix
python -m mea_boost pt-usage                                      # cathode Pt use per record
python -m mea_boost pt-usage --by-year                            # medians and counts per year and cathode gas
```

- `predict` inputs are columns of `config.SELECTED_FEATURES`; any subset works, and missing columns take the training median. `--input` also takes a CSV path.
- `--case` and `--bounds` take inline JSON or a JSON file; without them `optimize` uses `config.CASE_PTCO` and `config.SPACES`.
- Profiles: `--profile quick` (default) uses small grids and runs in minutes. `full` searches the grids the study used and takes hours. `paper` trains directly with the hyper-parameters the study selected.
- `--groups COLUMN` (Python `groups="COLUMN"`) keeps rows that share a value of COLUMN together.

## Python entry points

```python
from mea_boost import config, curves, data, explore, optimize, regression, rules, screening
df = data.load(); y = data.qualified(df)          # canonical columns; 1 = >=1000 (air) / >=1250 (O2) mW cm-2
screening.rank_features("XGB", "all", top_k=27)                  # importance ranking + subset check
screening.rank_features("XGB", "all", top_k=27, profile="paper") # published classifier setting
rules.decision_tree()["rules"]; rules.apriori_rules("ultrahigh")
tab = regression.benchmark(["ANN", "LGBM", "XGB"])                # cv_* (mean/std over folds) and test_*
regression.benchmark(["ANN", "LGBM", "XGB"], profile="paper")     # config.TUNED, no search
pipe = regression.fit("ANN")                                      # Pipeline: impute -> clip -> scale -> model
optimize.optimize(pipe, "PSO", case={**config.CASE_PTCO, "mass_activity": 450},
                  bounds={"ic_ratio": (0.6, 1), "membrane_um": (15, 50), "hp_T": (110, 140)})
curves.predict(curves.fit("ANN"), df[data.features()])           # V, power density, grid maximum
explore.correlation("all"); explore.pt_usage_by_year()
config.PAPER_MODELS; config.TUNED["ANN"]                          # models and hyper-parameters of the study
```

## Where to look

| task | read |
|---|---|
| all 156 columns, units, encodings, labels, missing values, own data | `references/data.md` |
| correlations, Pt use by year | `references/data.md` (Descriptive views) |
| Module I: XGBoost/RF ranking, top-27 subset, published setting, takeaways | `references/feature_screening.md` |
| Module II: decision tree, discretization, Apriori standards, takeaways | `references/decision_rules.md` |
| Module III: 34-model zoo, published hyper-parameters, curve models, takeaways | `references/prediction.md` |
| Module IV: case, search spaces, GA/PSO/DE, takeaways | `references/optimization.md` |

## Invariants

- Targets: `mpd` in mW cm⁻² and cell voltage in V. Higher power is better.
- `qualified` means `mpd` ≥ 1000 mW cm⁻² in H₂-air (DOE 2020 target) or ≥ 1250 mW cm⁻² in H₂-O₂ (`o2_fraction` 0.21 vs 1).
- Every model is a fitted Pipeline that includes its preprocessing; new rows go through the same pipeline.
- Curve points past the end of a reported curve are 0.01 V. Curve scores use only the measured part.
- Modules II–IV use the 27 screened features (`config.SELECTED_FEATURES`) unless told otherwise.
