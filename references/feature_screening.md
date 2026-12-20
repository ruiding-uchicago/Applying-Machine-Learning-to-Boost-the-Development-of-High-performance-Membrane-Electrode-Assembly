# Module I: feature screening

Code: `screening.py`. Settings: `config.SELECT`, `config.CLASSIFIER_GRIDS`, `config.CLASSIFIER_GRIDS_TOPK`, `config.QUICK_CLASSIFIER_GRIDS`, `config.PAPER_CLASSIFIERS`.

## Goal

The goal is to rank the 66 candidate features by how much they matter for a qualified MEA. The ranking points research effort to the factors that matter most. Keeping only the top features gives a smaller model that is cheaper to train and deploy.

## Protocol (`rank_features(model, features, top_k, standard, profile, groups, df)`)

1. **Label.** `qualified` is 1 when `mpd` reaches 1000 mW cm⁻² in H₂-air or 1250 mW cm⁻² in H₂-O₂ (see `data.md`).
2. **Classifier.** Median imputation, then the classifier. The features are not scaled, so the trees see physical units.
   - `quick` / `full`: `GridSearchCV` with 5-fold CV and accuracy as the score. The XGBoost grid of the study has 4 depths × 4 learning rates × 4 tree counts × 4 subsample ratios × 2 L2 × 2 L1 = 1024 combinations. The random-forest grid is the alternative (`--model RF`).
   - `paper`: the setting the study selected (`config.PAPER_CLASSIFIERS`, SI Table S2).
3. **Ranking.** The importance of the tuned model.
   - XGBoost: F-score, which is the number of splits that use the feature (`importance_type="weight"`, `config.SELECT["importance"]`).
   - RF: impurity decrease.
4. **Subset check.** The top-k features (`config.SELECT["top_k"]` = 27) are re-fitted the same way. CV accuracy and test metrics (accuracy, per-class precision, recall and F1) are reported for both feature sets.

## Published setting (SI Table S2)

| model | features | hyper-parameters |
|---|---|---|
| XGBoost (ranking model) | 66 and top 27 | `reg_alpha` 0.01, `reg_lambda` 0.01, `learning_rate` 0.01, `max_depth` 3, `n_estimators` 500, `subsample` 0.7 |
| Random forest (comparison) | 66 | `criterion` entropy, `max_depth` 7, `max_features` log2, `n_estimators` 200 |
| Random forest (comparison) | top 27 | `criterion` entropy, `max_depth` 5, `max_features` sqrt, `n_estimators` 200 |

## Reuse

- A new label (another threshold, another target) only needs a different `y`. The protocol stays the same.
- To screen a different candidate list, pass `features=[...]`.
- `explore.correlation("all")` shows which features carry overlapping information, which helps when choosing between two of them.
- The XGB and RF rankings can be compared before fixing a subset.

## Takeaways used downstream

**Ranking of the 66 features (XGBoost F-score)**
- Top five: cathode Pt loading, catalyst mass activity, Nafion membrane thickness, Pt mass ratio and back pressure.
- Next: ECSA, Pt atomic ratio among the metals, I/C ratio of the ink and average particle size.
- By group, MEA preparation and cell operating conditions rank highest, then the microscopic properties of the nanocatalyst, then its synthesis route.

**Low-importance groups**
- Nanostructure types (nanowire, core-shell and similar) score low, even though many papers study them.
- Uncommon alloying elements (Ir, Mn, Zn and similar) score zero. Among the common alloying elements (Ni, Co, Fe, Cu, Au, Pd), only Co reaches an average score, in line with PtCo being the commercial alloy catalyst.
- Support-related features (heteroatom doping, oxide supports) score low. Support work mainly targets durability, not output power.
- Of the 13 synthesis features, only wet-reduction temperature and time and the annealing temperature reach moderate scores.

**Consequences**
- The 27 top-ranked features (`config.SELECTED_FEATURES`) are the inputs of Modules II–IV. The ranking order stays the same after screening, and the classification metrics change little.
