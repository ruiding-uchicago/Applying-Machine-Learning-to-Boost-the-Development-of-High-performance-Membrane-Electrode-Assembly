"""Command line: python -m mea_boost <command> [options]   (JSON / CSV on stdout)

  info                                                              data overview
  screen    --model --features --top --profile --groups             Module I: rank features (XGB/RF classifier)
  tree      --features --standard --profile --groups                Module II: decision tree rules
  rules     --standard --min-support --min-confidence --all         Module II: Apriori rules -> high MPD
  benchmark --models --features --profile --groups --out            Module III: regressor comparison on mpd
  fit       --model --features --search --profile --groups --out    Module III: train an mpd model on all records
  curve     --models --features --profile --search --groups --out   Module III: polarization-curve benchmark
  curve-fit --model --features --profile --search --groups --out    Module III: train a curve model on all records
  predict   --model --input                                         mpd or curve for new rows (CSV or JSON rows)
  optimize  --model --method --space --case --bounds --profile      Module IV: GA / PSO / DE (method all = compare)
  corr      --features --method                                     correlation matrix
  pt-usage  --by-year                                               cathode Pt use per record or per year

Every command accepts --data PATH: a CSV with the columns of data/mea_records.csv (CSV headers or
canonical names). Profiles: quick (small grids), full (search grids of the study), paper (published
hyper-parameters).
"""
from __future__ import annotations

import argparse
import json
import sys


def _json_arg(text):
    """Inline JSON (starts with { or [) or the path of a JSON file."""
    if text.lstrip().startswith(("{", "[")):
        return json.loads(text)
    with open(text) as f:
        return json.load(f)


def _rows(text):
    """New rows: inline JSON object / list of objects, or a CSV path (CSV headers or canonical names)."""
    import pandas as pd
    if text.lstrip().startswith(("{", "[")):
        obj = json.loads(text)
        return pd.DataFrame([obj] if isinstance(obj, dict) else obj)
    from .data import load
    return load(text)


def main(argv=None):
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", metavar="PATH", help="CSV with the same columns (default: bundled database)")
    p = argparse.ArgumentParser(prog="mea_boost", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    add = lambda name: sub.add_parser(name, parents=[common])  # noqa: E731
    prof = dict(default="quick", choices=["quick", "full", "paper"])
    feat = dict(default="selected", help="selected (27) | all (66)")
    grp = dict(metavar="COLUMN", help="rows sharing a value of COLUMN stay together (e.g. title)")
    add("info")

    s = add("screen")
    s.add_argument("--model", default="XGB", choices=["XGB", "RF"])
    s.add_argument("--features", default="all")
    s.add_argument("--top", type=int, default=None)
    s.add_argument("--profile", **prof)
    s.add_argument("--groups", **grp)

    t = add("tree")
    t.add_argument("--features", **feat)
    t.add_argument("--standard", default="doe", choices=["doe", "low", "high", "ultrahigh"])
    t.add_argument("--profile", **prof)
    t.add_argument("--groups", **grp)

    r = add("rules")
    r.add_argument("--standard", default="high", choices=["low", "high", "ultrahigh"])
    r.add_argument("--min-support", type=float, default=None)
    r.add_argument("--min-confidence", type=float, default=None)
    r.add_argument("--all", action="store_true", help="every rule, not only -> high MPD")

    b = add("benchmark")
    b.add_argument("--models", nargs="*", help="default: all 34 (config.REGRESSORS)")
    b.add_argument("--features", **feat)
    b.add_argument("--profile", **prof)
    b.add_argument("--groups", **grp)
    b.add_argument("--out", help="also write the table with best_params as CSV")

    f = add("fit")
    f.add_argument("--model", default="ANN")
    f.add_argument("--features", **feat)
    f.add_argument("--search", action="store_true", help="tune by CV before the final fit")
    f.add_argument("--profile", **prof)
    f.add_argument("--groups", **grp)
    f.add_argument("--out", default="mpd_model.pkl")

    c = add("curve")
    c.add_argument("--models", nargs="*", default=["ANN"])
    c.add_argument("--features", **feat)
    c.add_argument("--profile", **prof)
    c.add_argument("--search", action="store_true")
    c.add_argument("--groups", **grp)
    c.add_argument("--out", help="also write per-curve scores as CSV")

    cf = add("curve-fit")
    cf.add_argument("--model", default="ANN")
    cf.add_argument("--features", **feat)
    cf.add_argument("--profile", **prof)
    cf.add_argument("--search", action="store_true")
    cf.add_argument("--groups", **grp)
    cf.add_argument("--out", default="curve_model.pkl")

    pr = add("predict")
    pr.add_argument("--model", required=True)
    pr.add_argument("--input", required=True,
                    help="CSV path or inline JSON rows; missing feature columns take the training median")

    o = add("optimize")
    o.add_argument("--model", default="mpd_model.pkl")
    o.add_argument("--method", default="PSO", choices=["GA", "PSO", "DE", "all"])
    o.add_argument("--space", default="small", choices=["small", "large"])
    o.add_argument("--case", metavar="JSON", help="{feature: value}, inline or file (default config.CASE_PTCO)")
    o.add_argument("--bounds", metavar="JSON", help="{feature: [lo, hi]}, inline or file (default config.SPACES)")
    o.add_argument("--profile", **prof)

    k = add("corr")
    k.add_argument("--features", **feat)
    k.add_argument("--method", default="spearman", choices=["spearman", "pearson", "kendall"])

    u = add("pt-usage")
    u.add_argument("--by-year", action="store_true")
    a = p.parse_args(argv)
    dump = lambda obj: print(json.dumps(obj, indent=1, default=str))  # noqa: E731

    from .data import load
    df = load(a.data) if a.data else None

    if a.cmd == "info":
        from .data import summary
        dump(summary(df))
    elif a.cmd == "screen":
        from .screening import rank_features
        dump(rank_features(a.model, a.features, a.top, profile=a.profile, groups=a.groups, df=df))
    elif a.cmd == "tree":
        from .rules import decision_tree
        res = decision_tree(a.features, a.standard, a.profile, groups=a.groups, df=df)
        res.pop("pipeline")
        dump(res)
    elif a.cmd == "rules":
        from .rules import apriori_rules
        apriori_rules(a.standard, a.min_support, a.min_confidence, None if a.all else "high MPD", df=df) \
            .to_csv(sys.stdout, index=False, float_format="%.4f")
    elif a.cmd == "benchmark":
        from .regression import benchmark
        tab = benchmark(a.models, a.features, a.profile, groups=a.groups, df=df, verbose=False)
        if a.out:
            tab.to_csv(a.out, index=False)
        tab.drop(columns="best_params", errors="ignore").to_csv(sys.stdout, index=False)
    elif a.cmd == "fit":
        from .regression import fit, save
        pipe = fit(a.model, a.features, search=a.search, profile=a.profile, groups=a.groups, df=df)
        save(pipe, a.out)
        dump({"saved": a.out, "model": a.model, "params": pipe.mea_params_,
              "features": list(pipe.feature_names_in_)})
    elif a.cmd == "curve":
        from .curves import benchmark
        summ, per = benchmark(a.models, a.features, a.profile, a.search, groups=a.groups, df=df, verbose=False)
        if a.out:
            per.to_csv(a.out, index=False)
        summ.to_csv(sys.stdout, index=False)
    elif a.cmd == "curve-fit":
        from .curves import fit
        from .regression import save
        model = fit(a.model, a.features, a.profile, a.search, groups=a.groups, df=df)
        save(model, a.out)
        dump({"saved": a.out, "model": a.model, "features": model.mea_features_})
    elif a.cmd == "predict":
        from .regression import load_model
        model = load_model(a.model)
        X = _rows(a.input)
        if getattr(model, "mea_target_", "mpd") == "curve":
            from .curves import predict
            predict(model, X.reindex(columns=model.mea_features_)) \
                .to_csv(sys.stdout, index=False, float_format="%.4f")
        else:
            import pandas as pd
            pred = pd.Series(model.predict(X.reindex(columns=list(model.feature_names_in_))), index=X.index,
                             name="mpd_pred")
            pd.concat([X, pred], axis=1).to_csv(sys.stdout, index=False)
    elif a.cmd == "optimize":
        from .optimize import compare, optimize
        from .regression import load_model
        pipe = load_model(a.model)
        case = _json_arg(a.case) if a.case else None
        bounds = _json_arg(a.bounds) if a.bounds else None
        if a.method == "all":
            compare(pipe, a.space, case, bounds, profile=a.profile).to_csv(sys.stdout, index=False)
        else:
            dump(optimize(pipe, a.method, a.space, case, bounds, profile=a.profile))
    elif a.cmd == "corr":
        from .explore import correlation
        correlation(a.features, a.method, df=df).to_csv(sys.stdout, float_format="%.3f")
    elif a.cmd == "pt-usage":
        from .explore import pt_usage, pt_usage_by_year
        out = pt_usage_by_year(df) if a.by_year else pt_usage(df)
        out.to_csv(sys.stdout, index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
