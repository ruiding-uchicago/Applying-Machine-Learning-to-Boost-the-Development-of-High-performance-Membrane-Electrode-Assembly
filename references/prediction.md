# Module III: predicting MEA performance

Code: `regression.py` (maximum power density), `curves.py` (polarization curve), `models.py`, `nets.py`.
Settings: `config.REGRESSORS`, `REGRESSOR_GRIDS`, `QUICK_GRIDS`, `TUNED`, `ENSEMBLE_MEMBERS`, `STACKING_FINAL`, `RANDOM_SEARCH_ITERS`, `CURVE_*`.

## Model zoo (34 regressors, `models.regressor(name, params)`)

| family | keys |
|---|---|
| linear and robust | `LR`, `RIDGE`, `BRIDGE`, `LASSO`, `ENET`, `LARS`, `LASSOLARS`, `OMP`, `ARD`, `HUBER`, `TSR`, `RANSAC`, `PAR`, `SGD`, `LSVR`, `POLY` |
| kernel and instance based | `SVR`, `NUSVR`, `KR`, `GP`, `KNN` |
| trees and ensembles | `DT`, `ET`, `BAG`, `RF`, `ADA`, `GB`, `XGB`, `CAT`, `LGBM`, `VOTING`, `STACKING` |
| neural | `ANN` (PyTorch MLP), `DBN` (RBM pre-training + fine-tuning) |

- **Pipeline.** Every model is `SimpleImputer(median)` → `TrainingRangeClip` → `StandardScaler` → estimator. The clip step keeps each input within the training range, so heavy-tailed features (active area, mass activity, hot-press time) do not drive linear models or nets into extrapolation. A new row therefore gets the training median for an empty feature and the nearest training bound for a value outside the range.
  - scikit-learn and boosting regressors are wrapped in `TransformedTargetRegressor` with a standardized target.
  - The torch nets standardize the target internally.
- **VOTING / STACKING.** They combine XGB, RF, ADA, KNN, KR, GB, CAT and LGBM (`config.ENSEMBLE_MEMBERS`); STACKING uses a `RidgeCV` final estimator (`config.STACKING_FINAL`). In a benchmark run, each member uses the hyper-parameters tuned for it in the same run, otherwise `config.TUNED`.
- **ANN search space.** 20–200 neurons, two hidden layers, four activations, dropout 0–0.5, L2, learning rate and 150–1490 epochs. It is sampled with `RandomizedSearchCV` (100 draws in the `full` profile).

## Published hyper-parameters (`config.TUNED`, SI Table S2)

`config.TUNED` holds the hyper-parameters the study selected for all 34 regressors; `--profile paper` trains with them directly, and `fit` uses them by default. `config.REGRESSOR_GRIDS` are the search spaces the study used. Selected entries:

| model | hyper-parameters |
|---|---|
| ANN (Module III model) | 2 hidden layers × 80 ReLU units, dropout 0.35 after each, L2 0.001 on hidden weights, Adam lr 5 × 10⁻⁴, 890 epochs, batch 32, MSE loss |
| DBN | 1 hidden layer × 225 ReLU units, RBM lr 0.01 for 8 epochs, fine-tuning lr 0.01 for 512 epochs, batch 48 |
| LightGBM | lr 0.01, depth 5, 4000 trees, subsample 0.5, L1 0.1, L2 0.1 |
| CatBoost | lr 0.1, depth 5, 800 trees, subsample 0.5 |
| XGBoost | lr 0.05, depth 7, 1000 trees, subsample 0.7, L1 0.01, L2 0.1 |
| Gradient boosting | Friedman MSE, Huber loss, lr 0.1, depth 10, 200 trees, subsample 0.6, min split 8, all features |
| Random forest | 400 trees, depth 15, min leaf 2, min split 2, all features |
| KNN | 8 neighbours, distance weights, Manhattan (p = 1), ball tree, leaf size 2 |
| Kernel ridge | RBF, alpha 1, gamma 0.1 |
| AdaBoost | 1000 estimators, lr 1, square loss |
| SVR / Nu-SVR | RBF, gamma auto; SVR epsilon 0.3, max_iter 600 |
| Polynomial | degree 5 |

## Maximum power density (`regression.benchmark(names, features, profile, groups, df)`)

1. Each model is tuned with 5-fold CV (`GridSearchCV`, or `RandomizedSearchCV` for `ANN` and `DBN` in `full`; a single point in `paper`). The refit criterion is R².
2. Output per model: R², MSE, RMSE and MAE as mean and std over the folds (`cv_*`); `test_r2`, `test_rmse`, `test_mae` (mW cm⁻²) and `test_within_tol`, the share of predictions within ±150 mW cm⁻² (`config.MPD_TOLERANCE`); `status` (`ok` or `skipped`).
3. The table is sorted by `cv_r2`.

- `profile="quick"` uses one or two settings per model around `config.TUNED`. `profile="full"` searches the complete grids, which takes hours for SVR, XGB, LGBM and ANN.
- `regression.fit(name, search=False)` trains one pipeline on all 918 records with `config.TUNED`, or after a CV search when `search=True`. Use it for prediction on new conditions and as the objective of Module IV. The pipeline is picklable (`regression.save` / `load_model`).

## Polarization curve (`curves.benchmark(names, features, profile, search, groups, df)`)

- **Outputs.** 31 values: OCV and the voltage at 100 … 3000 mA cm⁻² (`config.CURVE_TARGETS`).
- **Models.**
  - `ANN`/`DBN`: one multi-output net. Unreported points are masked out of the loss.
    - The study's curve net (`config.CURVE_ANN`, profiles `full` and `paper`): 3 hidden layers × 1800 softsign units, dropout 0.8, L2 10⁻⁶, Adam lr 0.001, 1000 epochs, batch 120. `quick` uses the smaller `CURVE_ANN_QUICK`.
    - `search=True` tunes the net by CV, scored by masked MSE: `CURVE_SEARCH_ITERS` random draws from `CURVE_ANN_GRID` / `CURVE_DBN_GRID` (the study's curve search spaces) in `full`, the small quick grids in `quick`.
  - Any other zoo key: one regressor per current point, fitted on the rows where that point is not empty (`config.TUNED` under `paper`).
- **Scoring.** Uses the measured part of each test curve (V > 0.01 V; OCV included).
  - `curve_scores` gives per curve `r2` over its points, `rmse_V`, and the grid maxima of j·V for the measured and the predicted curve.
  - The summary reports the mean and median per-curve R², the mean RMSE, and the pooled R²/RMSE over all measured test points.
- **Prediction.** `curves.fit` trains on all records. `curves.predict(model, X)` returns the voltages, the power densities `p_j` and `mpd_grid`.

## Reuse

- **New inputs.** Pass `features=[...]`, or "all" for the 66 candidates.
- **New target.** Replace `df["mpd"]` and keep the protocol.
- **New data.** Pass `df=` (or CLI `--data`) with the same columns.

## Takeaways used downstream

**Maximum power density (34 algorithms, each at its best grid setting)**
- The ANN is the best of the 34 regressors and is the model of Modules III and IV.
- Ensembles follow closely, in the order LightGBM, voting, stacking, CatBoost, XGBoost, gradient boosting and random forest, with the DBN among them. Their many weak learners tolerate noisy literature data well.
- Kernel and instance methods (kernel ridge, KNN, SVR) and single trees sit in the middle. A single tree gives discrete predictions.
- Linear models and the Gaussian process rank lowest. The Gaussian process can predict values outside the physical range.
- Rule of thumb from the comparison: with many features, ensembles and deep learning are the first choice, and deep learning gains as the number of features grows.

**Polarization curve**
- The ANN again gives the best curves among the 32 curve models. Agreement is closest in the high-potential (low-current) region, which matters most in practice.
