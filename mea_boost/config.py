"""All settings in one place.

Sections: data rules | split and cross-validation | feature screening (I) | decision rules (II) |
regression zoo, grids and published hyper-parameters (III) | polarization curves (III) |
online optimization (IV) | models used in each module.

Profiles: ``quick`` uses small grids for interactive work; ``full`` searches the grids the study used;
``paper`` trains directly with the hyper-parameters the study selected (SI Table S2).
"""
from math import inf

PROFILES = ["quick", "full", "paper"]

# ---------------------------------------------------------------- data rules
GAS = {"air": 0.21, "oxygen": 1.0}                 # o2_fraction of the cathode gas
QUALIFIED = {"air": 1000, "oxygen": 1250}          # mW cm-2 for a "qualified" MEA (H2-air: DOE 2020 target)
APRIORI_STANDARDS = {                              # (air, oxygen) thresholds in mW cm-2
    "low": (750, 1000), "high": (1000, 1250), "ultrahigh": (1250, 1500),
}
CURRENTS = list(range(100, 3100, 100))             # mA cm-2 of v_100 ... v_3000
CURVE_FLOOR_V = 0.01                               # voltage stored past the end of a reported curve
CURVE_MIN_POINTS = 3                               # measured points needed to score one curve
MPD_TOLERANCE = 150                                # mW cm-2 band reported as "within tolerance"

# ---------------------------------------------------------------- split and cross-validation
SPLIT = {
    "test_size": 0.15,
    "groups": None,        # column name for grouped splitting; None = random
    "cv_folds": 5,
}
N_JOBS = -1                # parallel CV jobs
MODEL_THREADS = 1          # threads inside one boosted model or forest
TORCH_THREADS = 1          # torch intra-op threads
ESTIMATOR_ARGS = {         # constructor arguments that are not hyper-parameters
    "XGB": {"n_jobs": MODEL_THREADS},
    "LGBM": {"n_jobs": MODEL_THREADS, "verbose": -1, "subsample_freq": 1},
    "CAT": {"verbose": 0, "allow_writing_files": False, "thread_count": MODEL_THREADS},
    "RF_CLASSIFIER": {"n_jobs": MODEL_THREADS},
}

# ---------------------------------------------------------------- Module I: feature screening
_METALS = ["pt", "pd", "au", "ir", "ru", "ni", "co", "fe", "mn", "zn", "cu", "ti", "cr", "mo", "ag", "v",
           "sc", "w", "os", "ga"]
_MIX = ["n", "sn", "s", "o", "ti", "ta", "nb", "si", "w"]
CANDIDATE_FEATURES = (  # the 66 candidate features (SI Table S1 order)
    [f"{e}_at_metal" for e in _METALS] + ["metal_wt"] + [f"{e}_at_mix" for e in _MIX] +
    ["carbon_wt", "particle_nm", "support_bet", "nano_particle", "nano_wire", "nano_core_shell",
     "wet_red_T", "wet_red_time", "microwave", "red_polyol", "anneal_reduction", "red_inorganic", "red_organic",
     "wet_red_ph", "anneal_T", "anneal_time_h", "anneal_reductive", "anneal_inert", "ecsa", "mass_activity",
     "ic_ratio", "active_area", "cathode_pt_loading", "anode_pt_loading", "anode_pt_wt", "membrane_um",
     "hp_T", "hp_time", "hp_pressure", "humidity", "gde", "cell_T", "anode_flow", "cathode_flow",
     "back_pressure", "o2_fraction"]
)
SELECTED_FEATURES = [  # 27 features kept after screening; inputs of Modules II-IV
    "pt_at_metal", "co_at_metal", "metal_wt", "carbon_wt", "particle_nm", "support_bet",
    "wet_red_T", "wet_red_time", "anneal_T", "ecsa", "mass_activity", "ic_ratio", "active_area",
    "cathode_pt_loading", "anode_pt_loading", "anode_pt_wt", "membrane_um", "hp_T", "hp_time",
    "hp_pressure", "humidity", "gde", "cell_T", "anode_flow", "cathode_flow", "back_pressure",
    "o2_fraction",
]
SELECT = {"top_k": 27, "importance": "weight"}     # XGBoost F-score = number of splits on a feature

CLASSIFIER_GRIDS = {  # search spaces of the study (CV accuracy)
    "XGB": {"max_depth": [3, 5, 7, 9], "learning_rate": [0.01, 0.05, 0.1, 0.2],
            "n_estimators": [100, 200, 500, 1000], "subsample": [0.6, 0.7, 0.8, 0.9],
            "reg_lambda": [0.01, 0.1], "reg_alpha": [0.01, 0.1]},                 # 1024 combinations
    "RF": {"max_depth": [3, 5, 7, 9], "n_estimators": [100, 200, 500, 1000, 2000],
           "criterion": ["gini", "entropy"], "max_features": ["sqrt", "log2", None]},
    "DT": {"max_depth": [6, 7, 8, 9], "criterion": ["gini", "entropy"], "splitter": ["best"]},
}
CLASSIFIER_GRIDS_TOPK = {  # grids for the top-k re-fit where they differ
    "RF": {**CLASSIFIER_GRIDS["RF"], "n_estimators": [100, 200, 400, 800, 1200, 1400, 1600]},
}
QUICK_CLASSIFIER_GRIDS = {
    "XGB": {"max_depth": [3], "learning_rate": [0.01, 0.1], "n_estimators": [500], "subsample": [0.7],
            "reg_lambda": [0.01], "reg_alpha": [0.01]},
    "RF": {"max_depth": [7], "n_estimators": [200], "criterion": ["entropy"], "max_features": ["log2"]},
    "DT": {"max_depth": [6, 7, 8, 9], "criterion": ["gini", "entropy"], "splitter": ["best"]},
}
PAPER_CLASSIFIERS = {  # (model, feature set) -> hyper-parameters selected in the study (SI Table S2)
    ("XGB", "all"): {"reg_alpha": 0.01, "reg_lambda": 0.01, "learning_rate": 0.01, "max_depth": 3,
                     "n_estimators": 500, "subsample": 0.7},
    ("RF", "all"): {"criterion": "entropy", "max_depth": 7, "max_features": "log2", "n_estimators": 200},
    ("XGB", "selected"): {"reg_alpha": 0.01, "reg_lambda": 0.01, "learning_rate": 0.01, "max_depth": 3,
                          "n_estimators": 500, "subsample": 0.7},
    ("RF", "selected"): {"criterion": "entropy", "max_depth": 5, "max_features": "sqrt", "n_estimators": 200},
    ("DT", "selected"): {"criterion": "entropy", "max_depth": 7, "splitter": "best"},   # Module II tree
}
TREE_EXPORT = {"decimals": 3, "class_names": ["low", "high"]}

# ---------------------------------------------------------------- Module II: association rules
APRIORI = {"min_support": 0.03, "min_confidence": 0.2, "max_len": 2}   # SI Table S2: minlen = maxlen = 2
# feature -> (edges of right-closed intervals, values that get their own item); the first interval
# includes its lower edge. gde and o2_fraction become GDE/CCM and oxygen/air cathode items.
APRIORI_BINS = {
    "pt_at_metal": ([0, 5, 15, 25, 35, 45, 55, 65, 75, 85, 95, 100], [0, 100]),
    "co_at_metal": ([0, 5, 15, 25, 35, 45, 55, 65, 75, 85, 95, 100], [0]),
    "metal_wt": ([0, 5, 15, 25, 35, 45, 55, 65, 75, 100], [100]),
    "carbon_wt": ([0, 5, 15, 25, 35, 45, 55, 65, 75, 85, 95, 100], [0]),
    "particle_nm": ([1, 2, 3, 4, 6, 10, inf], []),
    "support_bet": ([0, 150, 250, 450, 700, inf], []),
    "wet_red_T": ([0, 25, 100, 140, 160, 180, 200, inf], []),
    "wet_red_time": ([0, 2, 5, 15, 30, 60, 120, 240, 480, 720, inf], [0]),
    "anneal_T": ([25, 100, 300, 500, 700, inf], [25]),
    "ecsa": ([0, 50, 70, 90, inf], []),
    "mass_activity": ([0, 100, 200, 300, 500, 800, inf], []),
    "ic_ratio": ([0, 0.25, 0.4, 0.5, 0.7, 1, inf], []),
    "active_area": ([0, 1, 4, 5, 10, 25, inf], []),
    "cathode_pt_loading": ([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.8, inf], []),
    "anode_pt_loading": ([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.8, inf], []),
    "anode_pt_wt": ([0, 20, 40, 60, inf], []),
    "membrane_um": ([0, 25, 51, 75, 100, 127, 175], []),   # Nafion 112 / 115 join the 50 / 125 um classes
    "hp_T": ([0, 120, 130, 140, inf], []),
    "hp_time": ([0, 2, 3, 4, 5, inf], []),
    "hp_pressure": ([0, 4, 5, 6, 8, 10, inf], []),
    "humidity": ([0, 20, 60, 80, 90, 100], [0]),
    "cell_T": ([20, 40, 60, 70, 80, 100], []),
    "anode_flow": ([0, 150, 200, 300, 400, 600, inf], []),
    "cathode_flow": ([0, 150, 200, 300, 400, 600, inf], []),
    "back_pressure": ([0, 0.1, 0.15, 0.2, inf], [0]),
}

# ---------------------------------------------------------------- Module III: regression zoo
REGRESSORS = [  # 34 algorithms compared on maximum power density
    "TSR", "POLY", "RANSAC", "PAR", "GP", "HUBER", "LSVR", "SGD", "ARD", "LARS", "OMP", "LASSO",
    "LASSOLARS", "ENET", "LR", "RIDGE", "BRIDGE", "DT", "BAG", "ET", "NUSVR", "SVR", "ADA", "DBN",
    "KNN", "KR", "RF", "GB", "XGB", "CAT", "LGBM", "ANN", "VOTING", "STACKING",
]
ENSEMBLE_MEMBERS = ["XGB", "RF", "ADA", "KNN", "KR", "GB", "CAT", "LGBM"]   # VOTING / STACKING
STACKING_FINAL = {"name": "RidgeCV", "params": {}}                         # final estimator of STACKING
SCORING = {"r2": "r2", "mse": "neg_mean_squared_error", "rmse": "neg_root_mean_squared_error",
           "mae": "neg_mean_absolute_error"}
REFIT_METRIC = "r2"
RANDOM_SEARCH_ITERS = {"ANN": 100, "DBN": 50}      # full profile: random draws from the grid

_LR = [0.01, 0.02, 0.05, 0.1, 0.2, 1]
_DROP = [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
_ACT = ["relu", "tanh", "softsign", "sigmoid"]
REGRESSOR_GRIDS = {  # search spaces of the study (inputs and target standardized)
    "TSR": {"max_subpopulation": [1000, 5000, 10000, 20000, 50000, 100000],
            "max_iter": [150, 300, 500, 1000, 3000, 5000]},
    "POLY": {"degree": [2, 3, 4, 5]},
    "RANSAC": {"stop_probability": [0.9, 0.99, 0.999, 0.9999], "max_trials": [100, 500, 1000, 2000]},
    "PAR": {"eta0": [0.1, 1, 10], "max_iter": [500, 1000, 1500, 2000], "tol": [0.0001, 0.001, 0.01, 0.1],
            "epsilon": [0.001, 0.01, 0.1]},                       # eta0 = aggressiveness C
    "GP": {"alpha": [1e-10]},
    "HUBER": {"alpha": [0.00001, 0.0001, 0.001, 0.01, 0.1], "max_iter": [100, 400, 800, 1600, 3200]},
    "LSVR": {"max_iter": list(range(100, 900, 100)) + list(range(1000, 2100, 100)),
             "tol": [0.0001, 0.001, 0.01, 0.1], "epsilon": [0, 0.001, 0.01, 0.1, 0.3, 0.5, 0.7, 1]},
    "SGD": {"loss": ["squared_error", "huber", "epsilon_insensitive", "squared_epsilon_insensitive"],
            "penalty": ["l2", "elasticnet"], "fit_intercept": [True, False], "max_iter": [500, 1000, 2000],
            "epsilon": [0.001, 0.01, 0.1, 1], "learning_rate": ["invscaling", "constant", "optimal", "adaptive"]},
    "ARD": {"max_iter": [150, 300, 600, 1200, 2400], "alpha_1": [1e-7, 1e-6, 1e-5], "alpha_2": [1e-7, 1e-6, 1e-5],
            "lambda_1": [1e-7, 1e-6, 1e-5], "lambda_2": [1e-7, 1e-6, 1e-5]},
    "LARS": {"max_iter": [500, 1000, 2000, 4000, 8000, 16000], "max_n_alphas": [500, 1000, 2000]},
    "OMP": {"max_iter": [5, 10, 20]},
    "LASSO": {"eps": [0.0001, 0.001, 0.01, 0.1], "max_iter": [50, 100, 200, 400, 800, 1600],
              "alphas": [100, 200, 400, 800, 1600]},
    "LASSOLARS": {"max_iter": [500, 1000, 2000, 4000, 8000, 16000], "max_n_alphas": [500, 1000, 2000]},
    "ENET": {"eps": [0.0001, 0.001, 0.01, 0.1], "max_iter": [50, 100, 200, 400, 800, 1600],
             "alphas": [100, 200, 400, 800, 1600]},
    "LR": {"fit_intercept": [True]},
    "RIDGE": {"alpha": [0.1, 0.2, 0.4, 0.8, 1, 1.6, 2, 4, 8], "solver": ["saga", "auto"]},
    "BRIDGE": {"max_iter": [50, 100, 200, 400, 800]},
    "DT": {"criterion": ["squared_error", "absolute_error", "friedman_mse"], "max_depth": list(range(5, 15)),
           "splitter": ["random", "best"], "min_samples_split": list(range(2, 10)),
           "max_features": [1.0, "sqrt", "log2"]},
    "BAG": {"n_estimators": [10, 50, 100, 200, 400], "max_samples": [5, 10, 50, 100],
            "max_features": [5, 10, 15, 20, 27]},
    "ET": {"criterion": ["squared_error", "friedman_mse", "absolute_error"], "splitter": ["best", "random"],
           "max_depth": list(range(5, 15)), "min_samples_split": [2, 4, 6, 8], "min_samples_leaf": [1, 2, 4, 8]},
    "NUSVR": {"kernel": ["linear", "poly", "rbf"], "degree": [2, 3, 4], "gamma": ["scale", "auto"],
              "coef0": [0, 10, 100, 200, 400, 800, 1600]},
    "SVR": {"kernel": ["linear", "poly", "rbf"], "max_iter": list(range(100, 900, 100)) + list(range(1000, 1600, 100)),
            "degree": [2, 3, 4], "gamma": ["scale", "auto"], "epsilon": [0.001, 0.01, 0.1, 0.3, 0.5, 0.7, 1],
            "coef0": list(range(100, 900, 100)) + list(range(1000, 1600, 100))},
    "ADA": {"n_estimators": [300, 500, 700, 1000], "learning_rate": [0.01, 0.1, 1, 2], "loss": ["square"]},
    "DBN": {"neurons": list(range(25, 400, 25)), "lr_rbm": [0.01, 0.1], "lr": [0.01, 0.1],
            "epochs_rbm": list(range(2, 16, 2)), "epochs": list(range(64, 640, 64)),
            "batch_size": list(range(12, 72, 12)), "activation": ["relu"]},
    "KNN": {"n_neighbors": list(range(1, 10)), "weights": ["uniform", "distance"],
            "algorithm": ["auto", "ball_tree", "kd_tree", "brute"], "leaf_size": [2, 10, 20, 30, 40, 50, 100],
            "p": list(range(1, 10))},
    "KR": {"alpha": [1, 1.5, 2], "kernel": ["rbf", "linear"], "gamma": [0.1, 0.5, 1, 2], "degree": [2, 3, 4],
           "coef0": [0.01, 0.1, 0.5, 1, 10, 50, 100, 200, 500, 1000]},
    "RF": {"n_estimators": [200, 400, 800], "max_depth": [5, 10, 15], "min_samples_split": [2, 4, 6, 8],
           "min_samples_leaf": [2, 4, 8], "max_features": [1.0, "sqrt", "log2"]},
    "GB": {"n_estimators": [200, 400, 800], "max_depth": [5, 10, 15], "min_samples_split": [2, 4, 6, 8],
           "max_features": [1.0, "sqrt", "log2"], "loss": ["squared_error", "absolute_error", "huber", "quantile"],
           "learning_rate": [0.01, 0.1, 0.2], "criterion": ["friedman_mse"], "subsample": [0.6, 0.8, 1]},
    "XGB": {"learning_rate": _LR, "n_estimators": [100, 200, 400, 1000, 2000, 4000, 8000],
            "max_depth": [5, 7, 9, 11], "subsample": [0.5, 0.6, 0.7, 0.8, 0.9],
            "reg_lambda": [0.1, 0.01], "reg_alpha": [0.1, 0.01]},
    "CAT": {"learning_rate": [0.01, 0.02, 0.1, 0.2], "n_estimators": [100, 200, 400, 800],
            "max_depth": [3, 5, 7, 9, 11], "subsample": [0.5, 0.7, 0.9]},
    "LGBM": {"learning_rate": [0.01, 0.1, 1], "n_estimators": [100, 200, 400, 1000, 2000, 4000, 8000],
             "max_depth": [5, 7, 9, 11], "subsample": [0.5, 0.6, 0.7, 0.8, 0.9],
             "reg_lambda": [0.1, 0.01], "reg_alpha": [0.1, 0.01]},
    "ANN": {"neurons": list(range(20, 220, 20)), "n_layers": [2], "l2": [0.001, 0.01, 0.02], "dropout": _DROP,
            "epochs": list(range(150, 1500, 20)), "lr": [0.0005, 0.001, 0.002, 0.01, 0.02], "activation": _ACT},
    "VOTING": {},
    "STACKING": {},
}

TUNED = {  # hyper-parameters selected in the study for maximum power density (SI Table S2); profile "paper"
    "TSR": {"max_iter": 3000, "max_subpopulation": 10000},
    "POLY": {"degree": 5},
    "RANSAC": {"max_trials": 2000, "stop_probability": 0.9999},
    "PAR": {"eta0": 0.1, "epsilon": 0.001, "max_iter": 2000, "tol": 0.001},
    "GP": {"alpha": 1e-10, "optimizer": "fmin_l_bfgs_b"},
    "HUBER": {"alpha": 0.1, "max_iter": 100},
    "LSVR": {"epsilon": 0.5, "max_iter": 1800, "tol": 0.1},
    "SGD": {"epsilon": 0.1, "fit_intercept": False, "learning_rate": "invscaling",
            "loss": "squared_epsilon_insensitive", "max_iter": 2000, "penalty": "elasticnet"},
    "ARD": {"alpha_1": 1e-5, "alpha_2": 1e-7, "lambda_1": 1e-7, "lambda_2": 1e-5, "max_iter": 150},
    "LARS": {"max_iter": 500, "max_n_alphas": 500},
    "OMP": {},
    "LASSO": {"eps": 0.0001, "max_iter": 50, "alphas": 200},
    "LASSOLARS": {"max_iter": 500, "max_n_alphas": 500},
    "ENET": {"eps": 0.001, "max_iter": 50, "alphas": 100},
    "LR": {},
    "RIDGE": {"alpha": 8, "solver": "auto"},
    "BRIDGE": {"max_iter": 50},
    "DT": {"criterion": "absolute_error", "max_depth": 10, "max_features": 1.0, "min_samples_split": 6,
           "splitter": "best"},
    "BAG": {"max_features": 20, "max_samples": 100, "n_estimators": 400},
    "ET": {"criterion": "squared_error", "max_depth": 14, "min_samples_leaf": 1, "min_samples_split": 8,
           "splitter": "random"},
    "NUSVR": {"coef0": 0, "degree": 2, "gamma": "auto", "kernel": "rbf"},
    "SVR": {"coef0": 100, "degree": 2, "epsilon": 0.3, "gamma": "auto", "kernel": "rbf", "max_iter": 600},
    "ADA": {"learning_rate": 1, "loss": "square", "n_estimators": 1000},
    "DBN": {"neurons": 225, "n_layers": 1, "activation": "relu", "lr_rbm": 0.01, "lr": 0.01, "epochs_rbm": 8,
            "epochs": 512, "batch_size": 48},
    "KNN": {"algorithm": "ball_tree", "leaf_size": 2, "n_neighbors": 8, "p": 1, "weights": "distance"},
    "KR": {"alpha": 1, "coef0": 0.01, "degree": 2, "gamma": 0.1, "kernel": "rbf"},
    "RF": {"max_depth": 15, "max_features": 1.0, "min_samples_leaf": 2, "min_samples_split": 2, "n_estimators": 400},
    "GB": {"criterion": "friedman_mse", "learning_rate": 0.1, "loss": "huber", "max_depth": 10, "max_features": 1.0,
           "min_samples_split": 8, "n_estimators": 200, "subsample": 0.6},
    "XGB": {"learning_rate": 0.05, "max_depth": 7, "n_estimators": 1000, "reg_alpha": 0.01, "reg_lambda": 0.1,
            "subsample": 0.7},
    "CAT": {"learning_rate": 0.1, "max_depth": 5, "n_estimators": 800, "subsample": 0.5},
    "LGBM": {"reg_alpha": 0.1, "reg_lambda": 0.1, "learning_rate": 0.01, "max_depth": 5, "n_estimators": 4000,
             "subsample": 0.5},
    "ANN": {"neurons": 80, "n_layers": 2, "activation": "relu", "dropout": 0.35, "l2": 0.001, "lr": 0.0005,
            "epochs": 890, "batch_size": 32},   # two hidden layers of 80 units, each followed by dropout
    "VOTING": {},
    "STACKING": {},
}

QUICK_GRIDS = {  # one or two settings per model for interactive use
    "TSR": {"max_subpopulation": [1000]}, "POLY": {"degree": [2]}, "RANSAC": {"max_trials": [500]},
    "PAR": {"eta0": [0.1]}, "GP": {"alpha": [1e-10]}, "HUBER": {"alpha": [0.1]}, "LSVR": {"epsilon": [0.5]},
    "SGD": {"penalty": ["elasticnet"]}, "ARD": {"max_iter": [300]}, "LARS": {"max_n_alphas": [500]},
    "OMP": {"max_iter": [10, 20]}, "LASSO": {"alphas": [100]}, "LASSOLARS": {"max_n_alphas": [500]},
    "ENET": {"alphas": [100]}, "LR": {"fit_intercept": [True]}, "RIDGE": {"alpha": [1, 8]},
    "BRIDGE": {"max_iter": [300]}, "DT": {"max_depth": [8, 12]}, "BAG": {"n_estimators": [100]},
    "ET": {"max_depth": [10, 14]}, "NUSVR": {"kernel": ["rbf"]}, "SVR": {"kernel": ["rbf"], "epsilon": [0.1, 0.3]},
    "ADA": {"n_estimators": [300]}, "KNN": {"n_neighbors": [5, 8], "weights": ["distance"], "p": [1]},
    "KR": {"alpha": [1], "kernel": ["rbf"], "gamma": [0.1]}, "RF": {"n_estimators": [300]},
    "GB": {"n_estimators": [200], "max_depth": [5], "subsample": [0.6]},
    "XGB": {"n_estimators": [500], "learning_rate": [0.05], "max_depth": [7], "subsample": [0.7]},
    "CAT": {"n_estimators": [500], "learning_rate": [0.1], "max_depth": [5]},
    "LGBM": {"n_estimators": [1000], "learning_rate": [0.02], "max_depth": [5], "subsample": [0.5]},
    "DBN": {"neurons": [225], "epochs_rbm": [4], "epochs": [128]},
    "ANN": {"neurons": [80], "epochs": [300]},
    "VOTING": {}, "STACKING": {},
}

# ---------------------------------------------------------------- Module III: polarization curves
CURVE_TARGETS = ["ocv"] + [f"v_{j}" for j in CURRENTS]   # 31 outputs: OCV and V at 100..3000 mA cm-2
CURVE_ANN = {"neurons": 1800, "n_layers": 3, "activation": "softsign", "dropout": 0.8, "l2": 1e-6, "lr": 0.001,
             "epochs": 1000, "batch_size": 120}       # curve network of the study; profiles "full" and "paper"
CURVE_ANN_QUICK = {"neurons": 256, "n_layers": 2, "activation": "relu", "dropout": 0.5, "l2": 1e-5, "lr": 0.001,
                   "epochs": 150, "batch_size": 128}
CURVE_ANN_GRID = {"neurons": list(range(1600, 2000, 50)), "n_layers": [2, 3],
                  "l2": [1e-6, 5e-6, 1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3, 0.1],
                  "dropout": [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8], "epochs": list(range(600, 1500, 100)),
                  "lr": [0.001, 0.005, 0.01, 0.05], "batch_size": [120, 130, 140], "activation": _ACT}
CURVE_ANN_QUICK_GRID = {"neurons": [128, 256], "dropout": [0.3, 0.5]}   # quick profile: grid around CURVE_ANN_QUICK
CURVE_DBN = dict(TUNED["DBN"])                     # curve DBN, profiles "full" and "paper"
CURVE_DBN_QUICK = {**CURVE_DBN, "epochs": 128}
CURVE_DBN_GRID = {"neurons": list(range(1600, 2000, 50)), "n_layers": [2], "lr_rbm": [0.01, 0.02, 0.05],
                  "lr": [0.01, 0.02, 0.05], "epochs_rbm": list(range(3, 9)), "epochs": list(range(640, 1280, 64)),
                  "batch_size": [32, 48, 64], "activation": ["relu"]}
CURVE_DBN_QUICK_GRID = {"neurons": [225], "epochs_rbm": [4], "epochs": [128]}
CURVE_SEARCH_ITERS = 30                            # full profile: random draws from CURVE_ANN_GRID / CURVE_DBN_GRID

# ---------------------------------------------------------------- Module IV: online optimization
# Example user case of the study (SI Tables S3-S4): a PtCo/C cathode catalyst characterized in a half cell
# (ref. 38 of the paper), tested in H2-air. Features neither set here nor optimized take the training median.
CASE_PTCO = {
    "pt_at_metal": 95.45, "co_at_metal": 4.54, "metal_wt": 50.914, "carbon_wt": 49.014, "particle_nm": 3.5,
    "support_bet": 800, "wet_red_T": 175, "wet_red_time": 480, "anneal_T": 150, "ecsa": 68.1,
    "mass_activity": 306, "active_area": 1, "cathode_pt_loading": 0.4, "anode_pt_loading": 0.2,
    "anode_pt_wt": 20, "membrane_um": 25, "humidity": 90, "gde": 0, "cell_T": 80, "back_pressure": 0.05,
    "o2_fraction": 0.21,
}
SPACES = {  # variables and bounds (SI Table S3: small, Table S4: large); they override the case values
    "small": {"ic_ratio": (0.6, 1), "hp_T": (110, 140), "hp_time": (2, 5), "hp_pressure": (3, 8),
              "cathode_flow": (100, 2000), "anode_flow": (100, 2000)},
    "large": {"ic_ratio": (0.6, 1), "active_area": (1, 25), "anode_pt_wt": (20, 60), "membrane_um": (25, 50),
              "hp_T": (110, 140), "hp_time": (2, 5), "hp_pressure": (3, 8), "humidity": (80, 100),
              "gde": (0, 1), "cell_T": (70, 85), "cathode_flow": (100, 2000), "anode_flow": (100, 2000),
              "back_pressure": (0, 0.2)},
}
BINARY = ["gde"]                                   # rounded to 0/1 before prediction
OPTIMIZERS = {  # scikit-opt settings of the study (SI Table S2): same population and iterations
    "GA": {"size_pop": 100, "max_iter": 50, "prob_mut": 0.01, "precision": 1e-5},
    "PSO": {"pop": 100, "max_iter": 50, "w": 0.8, "c1": 0.5, "c2": 0.5},
    "DE": {"size_pop": 100, "max_iter": 50, "prob_mut": 0.01, "F": 0.5},
}
OPTIMIZERS_QUICK = {
    "GA": {**OPTIMIZERS["GA"], "size_pop": 40, "max_iter": 20},
    "PSO": {**OPTIMIZERS["PSO"], "pop": 40, "max_iter": 20},
    "DE": {**OPTIMIZERS["DE"], "size_pop": 40, "max_iter": 20},
}

# ---------------------------------------------------------------- models used in each module of the study
PAPER_MODELS = {
    "I": {"ranking": "XGB", "comparison": "RF", "importance": "F-score (split count)", "label": "qualified (doe)"},
    "II": {"tree": "DT", "rules": "Apriori", "standards": list(APRIORI_STANDARDS)},
    "III": {"mpd": "ANN", "curve": "ANN", "compared": REGRESSORS},
    "IV": {"objective": "ANN (Module III mpd model)", "optimizer": "PSO", "compared": ["GA", "PSO", "DE"],
           "spaces": {"GA/PSO/DE comparison": "small", "final search": "large"}},
}
