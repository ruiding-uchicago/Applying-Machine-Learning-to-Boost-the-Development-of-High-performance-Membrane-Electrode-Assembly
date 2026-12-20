# Module II: decision rules for a high-performance MEA

Code: `rules.py`. Settings: `config.CLASSIFIER_GRIDS["DT"]`, `config.PAPER_CLASSIFIERS[("DT", "selected")]`, `config.APRIORI`, `config.APRIORI_BINS`, `config.APRIORI_STANDARDS`.

Two transparent models run on the 27 selected features. Both translate the database into design conditions that a researcher can read directly.

## Decision tree (`decision_tree(features, standard, profile, groups, df)`)

- **Model.** CART classifier of `qualified`. Depth (6–9) and criterion (gini/entropy) are tuned by 5-fold CV. The study selected depth 7 with entropy (`--profile paper`, SI Table S2).
- **Pipeline.** Median imputation, then the tree. Thresholds stay in physical units.
- **Output.**
  - `rules`: the `export_text` listing of the tree (a JSON field in the CLI).
  - `params`, CV accuracy, and test accuracy with precision and recall per class.
  - `pipeline`: the fitted model (Python only).
- **Reading the tree.**
  - Splits near the root are the most general conclusions.
  - Leaves supported by more samples are more reliable.

## Association rules (`apriori_rules(standard, min_support, min_confidence, target, df)`)

1. **Discretize.** `transactions()` turns each record into a basket of items.
   - Each numeric feature becomes one interval item. The edges are in `config.APRIORI_BINS`: right-closed intervals, and some values get their own item, such as `pt_at_metal = 100` or `anneal_T = 25` (not annealed).
   - `gde` becomes `GDE`/`CCM`, and `o2_fraction` becomes `air cathode`/`oxygen cathode`.
   - A feature that was not reported adds no item.
   - The label item is `high MPD` or `low MPD` under the chosen standard: `low` (750 / 1000), `high` (1000 / 1250) or `ultrahigh` (1250 / 1500) mW cm⁻² for air / oxygen.
2. **Mine.** `mlxtend` Apriori with min support 0.03, then rules with min confidence 0.2, on itemsets of length 2 (`config.APRIORI`, the study's setting). Each rule is therefore one condition → one item.
3. **Keep.** By default, only rules `condition → high MPD` are kept, ranked by lift. `count` is the number of supporting records.

Lift > 1 means the condition co-occurs with high power more often than chance. Comparing the three standards shows which conditions become more tied to high performance as the bar rises.

## Reuse

- Pass another `standard`, or edit `config.APRIORI_BINS` to use your own class boundaries.
- `target=None` (CLI `--all`) returns every rule, including rules between conditions.
- For a new database, keep the same pipeline: median imputation for the tree, and reported values only for the baskets.

## Takeaways used downstream

**Decision tree (depth 7, entropy)**
- Root: Nafion membrane thickness, split at about 22 µm. Thin membranes (Nafion 211 at 25 µm, Gore membranes below 20 µm) lower the resistance.
- Second level: back pressure above 0.175 MPa leads directly to qualified MEAs, as it speeds up gas transport at high current.
- Mass activity appears at several nodes. The first split, 239.95 mA mg⁻¹, is close to commercial Pt/C. In the high-activity branch, a second split at 436.5 mA mg⁻¹ is close to the DOE 2020 mass-activity target, although no target was given to the model.
- For catalysts with a carbon fraction ≤ 57.75 wt% (high metal loading), the tree asks for mass activity > 258.5 mA mg⁻¹, high humidity and a cathode loading above 0.038 mgPt cm⁻².
- ECSA enters at the fourth level, split at 107.5 m² g⁻¹.
- Cathode Pt loading splits at 0.245 mgPt cm⁻². Above it, few extra conditions are needed. Below it, a high mass activity is required.
- For catalysts with mass activity > 436.5 mA mg⁻¹, a metal fraction > 42.5 wt% calls for a support BET area > 117 m² g⁻¹. With ≤ 42.5 wt% metal made by wet reduction, the tree asks for a higher reduction temperature, which goes with particles > 8.04 nm.

**Association rules**
- The rule with the highest lift is a Nafion membrane ≤ 25 µm. As the standard rises from low to ultrahigh, its support drops while its lift grows, so a thin membrane is increasingly tied to high power.
- MEA preparation choices with little theory behind them, such as CCM versus GDE and the hot-pressing conditions, obtain data-driven ranges from the rules.
- Among the rules that appear only under the low and high standards, the highest lift is an I/C ratio of 0.7–1. This matches the common recipe of a 1:1 ionomer-to-carbon ratio, which gives an I/C ratio between 0.714 (40 wt% Pt catalyst) and 1.
- Metal and carbon fractions of 45–55 wt% also reach high lift. For MEA cathodes this favours metal fractions of 40–60 wt%. Low-Pt-fraction catalysts with high half-cell activity usually give lower volumetric power in a cell.

**Consequences**
- Thin membranes, a cathode loading above about 0.25 mgPt cm⁻², high mass activity, applied back pressure and high-metal-fraction catalysts are the main design levers. The Module IV optimum agrees with these rules.
