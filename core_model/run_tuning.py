"""
run_tune.py
===========
Tunes the hyperparameters of a jurisdiction's best backtest combo(s) and
decides whether the tuned settings are worth adopting.

How it ensures the hyperparameters are worth adopting
-----------------------------------------------------
  1. TUNE only on data BEFORE the final hold-out window (the last n_test
     months, 24 by default). Each candidate is scored with the same
     walk-forward machinery as the backtest -- one-step-ahead refits over the
     last --inner-months (12) months of that earlier data -- on reconstructed
     dollar-level MAPE. trend_dev combos use a trend refit on each fold's
     training rows, so nothing from the hold-out leaks in through the trend.
  2. PICK conservatively. Keep the defaults unless they score worse than the
     best candidate by more than one standard error; only then take the
     simplest (most regularized) candidate that's statistically tied with the
     best. With ~60 training rows, near-ties are the norm, and the single top
     scorer is usually just the luckiest.
  3. CHECK on the hold-out, which tuning never saw: backtest default vs. tuned
     settings over the last 12 / 18 / 24 months. Tuned settings are marked
     "adopted" only if MAPE improves by at least --min-gain points in EVERY
     window. Otherwise run_forecast.py keeps using the defaults.

Which combo(s) get tuned (first match wins)
  --target-kind X --model Y   exactly that combo
  top-k == 1 (default)        best_combo pinned in config.py, else the top row of
                              the latest backtest results
  --top-k N                   the N lowest-MAPE rows of the latest backtest
                              results (tuning can reshuffle a close ranking)

Usage:
    python core/run_tuning.py la
    python core/run_tuning.py la --top-k 2 --n-jobs -1
    python core/run_tuning.py cook_county --target-kind mom_logdiff --model RandomForest
    python core/run_tuning.py nyc --n-iter 60 --inner-months 18

Output: <jurisdiction>/outputs/<prefix>_tuned_params.json (one entry per combo;
re-running replaces that combo's entry and keeps the others).
"""

import argparse
import datetime
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import ParameterGrid, ParameterSampler

from config import CONFIGS
from model_lib import (
    MODEL_NAMES, TARGET_KINDS, backtest, best_combo_from_results, combo_key,
    compare_params, prepare_full_dataset, save_tuned_entry, tuned_params_path,
)

# Deliberately small: with ~60-100 rows a big search mostly finds noise.
# Each space contains the corresponding default below, so the defaults are
# always among the candidates scored.
SEARCH_SPACES = {
    "Ridge": {
        "alpha": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 5.0, 10.0, 30.0, 100.0, 300.0, 1000.0],
    },
    "RandomForest": {
        "max_depth": [2, 3, 4, 5, 6, 8],
        "min_samples_leaf": [1, 2, 3, 5, 8],
        "max_features": [0.3, 0.5, 0.7, 1.0],
    },
    "GradientBoosting": {
        "n_estimators": [100, 200, 300, 500],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "max_depth": [1, 2, 3],
        "subsample": [0.6, 0.8, 1.0],
        "min_samples_leaf": [1, 3, 5],
    },
}

# What get_models() uses, expressed in the search-space parameters
# (n_estimators for RandomForest stays fixed at 400 and isn't searched).
DEFAULT_PARAMS = {
    "Ridge": {"alpha": 5.0},
    "RandomForest": {"max_depth": 5, "min_samples_leaf": 3, "max_features": 1.0},
    "GradientBoosting": {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 3,
                         "subsample": 1.0, "min_samples_leaf": 1},
}


def complexity(model_name, p):
    """Rough 'how flexible is this setting' score (lower = simpler). Only used
    to break near-ties between candidates the data can't tell apart."""
    if model_name == "Ridge":
        return -np.log(p["alpha"])
    if model_name == "RandomForest":
        return p["max_depth"] * p["max_features"] / p["min_samples_leaf"]
    if model_name == "GradientBoosting":
        return (p["max_depth"] * p["n_estimators"] * p["learning_rate"] * p["subsample"]
                / np.sqrt(p["min_samples_leaf"]))
    raise ValueError(model_name)


def score_candidate(df_pre, cfg, target_kind, model_name, params, inner_months):
    """Walk-forward MAPE (and its standard error) of one candidate on the pre-hold-out data."""
    metrics, det = backtest(df_pre, cfg, target_kind, model_name, n_test=inner_months,
                            refit_trend_per_fold=True, params=params)
    ape = (det["actual"] - det["predicted"]).abs() / det["actual"].abs() * 100
    se = ape.std(ddof=1) / np.sqrt(len(ape)) if len(ape) > 1 else 0.0
    return {"params": params, "mape": float(metrics["MAPE_%"]), "se": float(se),
            "n_months": int(metrics["n_months"])}


def combos_to_tune(args, cfg):
    if args.target_kind or args.model:
        if not (args.target_kind and args.model):
            sys.exit("Pass both --target-kind and --model (or neither).")
        return [(args.target_kind, args.model)], "command line"

    if args.top_k == 1 and cfg.best_combo is not None:
        source = "config.py"
        try:
            winner = best_combo_from_results(cfg)
            if winner != tuple(cfg.best_combo):
                print(f"NOTE: the latest backtest winner is {combo_key(*winner)}, but config.py pins "
                      f"{combo_key(*cfg.best_combo)}. Tuning the pinned one; use --top-k 2 or --target-kind/--model "
                      f"to tune others.")
        except FileNotFoundError:
            pass
        return [tuple(cfg.best_combo)], source

    path = cfg.output_path("delevel_results.csv")
    if not path.exists():
        sys.exit(f"No backtest results at {path}. Run `python core/run_backtest.py {cfg.name}` first, "
                 f"or pass --target-kind and --model.")
    results = pd.read_csv(path, index_col=0).sort_values("MAPE_%")
    combos = []
    for key in results.index[:args.top_k]:
        kind, model = [s.strip() for s in key.split("|")]
        combos.append((kind, model))
    return combos, f"top {args.top_k} of the latest backtest results"


def tune_one(df, df_pre, cfg, target_kind, model_name, args, n_test):
    space = SEARCH_SPACES[model_name]
    default = DEFAULT_PARAMS[model_name]

    n_iter = min(args.n_iter, len(ParameterGrid(space)))
    candidates = [dict(p) for p in ParameterSampler(space, n_iter=n_iter, random_state=args.seed)]
    if default not in candidates:
        candidates.append(dict(default))

    print(f"\n=== {cfg.name}: {combo_key(target_kind, model_name)} ===")
    print(f"Scoring {len(candidates)} candidates x {args.inner_months} walk-forward refits "
          f"on data before {df['date'].iloc[len(df) - n_test]:%Y-%m} ...")
    t0 = time.time()
    results = Parallel(n_jobs=args.n_jobs)(
        delayed(score_candidate)(df_pre, cfg, target_kind, model_name, p, args.inner_months)
        for p in candidates)
    print(f"  done in {time.time() - t0:.0f}s")

    results.sort(key=lambda r: r["mape"])
    best = results[0]
    band = [r for r in results if r["mape"] <= best["mape"] + best["se"]]
    default_res = next(r for r in results if r["params"] == default)
    defaults_tied = default_res["mape"] <= best["mape"] + best["se"]
    if defaults_tied:
        chosen = default_res            # nothing is detectably better than the defaults
    else:
        chosen = min(band, key=lambda r: (complexity(model_name, r["params"]), r["mape"]))

    print(f"Inner-window MAPE ({best['n_months']} months):  default {default_res['mape']:.2f}%   "
          f"best single candidate {best['mape']:.2f}% (+/- {best['se']:.2f})   "
          f"chosen {chosen['mape']:.2f}%")
    print(f"{len(band)} of {len(results)} candidates are within one standard error of the best.")
    if defaults_tied:
        print("The defaults are among them, so there's no evidence that any other setting is better.")
    else:
        print("The defaults are detectably worse than the best candidate; picked the simplest "
              "candidate that is statistically tied with the best.")
    print("Top candidates:")
    for r in results[:5]:
        print(f"  {r['mape']:6.2f}%  {r['params']}")
    print(f"Chosen settings: {chosen['params']}")

    # ---- hold-out check: months tuning never saw ----
    windows = sorted({w for w in (12, 18, 24) if w <= n_test} | {n_test})
    entry = {
        "params": chosen["params"],
        "adopted": False,
        "tuned_at": datetime.date.today().isoformat(),
        "data_end": f"{df['date'].iloc[-1]:%Y-%m}",
        "n_rows": int(len(df)),
        "holdout_months": int(n_test),
        "inner_months": int(args.inner_months),
        "n_candidates": len(candidates),
        "n_within_1se": len(band),
        "seed": args.seed,
        "min_gain": args.min_gain,
        "inner_mape_default": round(default_res["mape"], 4),
        "inner_mape_tuned": round(chosen["mape"], 4),
        "top5": [{"params": r["params"], "mape": round(r["mape"], 4)} for r in results[:5]],
    }

    if chosen["params"] == default:
        entry["note"] = "no candidate was distinguishably better than the defaults"
        print("\nNothing beat the defaults by more than noise -> keeping defaults.")
    else:
        check = compare_params(df, cfg, target_kind, model_name, chosen["params"], windows,
                               refit_trend_per_fold=args.refit_trend)
        entry["holdout_check"] = [
            {k: (round(float(v), 4) if k != "window" and k != "n_months" else int(v))
             for k, v in row.items()} for row in check.to_dict("records")]
        entry["adopted"] = bool((check["MAPE_gain"] >= args.min_gain).all())

        print(f"\nHold-out check (months tuning never saw), default vs. tuned:")
        print(check.round(3).to_string(index=False))
        if entry["adopted"]:
            print(f"\nVERDICT: ADOPT -- MAPE improves by >= {args.min_gain} points in every window.")
        else:
            print(f"\nVERDICT: keep defaults -- tuned settings did not improve MAPE by >= "
                  f"{args.min_gain} points in every window. (Saved anyway; "
                  f"run_forecast.py --use-tuned forces them.)")

    save_tuned_entry(cfg, target_kind, model_name, entry)
    return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("Which combo")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("jurisdiction", choices=sorted(CONFIGS))
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--target-kind", choices=TARGET_KINDS, default=None)
    parser.add_argument("--model", choices=MODEL_NAMES, default=None)
    parser.add_argument("--n-iter", type=int, default=40, help="candidates to score (default 40)")
    parser.add_argument("--inner-months", type=int, default=12,
                        help="walk-forward months used to score candidates (default 12)")
    parser.add_argument("--n-test", type=int, default=None,
                        help="final hold-out months excluded from tuning (default: n_test from config.py)")
    parser.add_argument("--min-gain", type=float, default=0.5,
                        help="MAPE points tuned must beat defaults by, in every window, to be adopted")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=1, help="parallel workers; -1 = all cores")
    parser.add_argument("--refit-trend", action="store_true",
                        help="leak-free trend_dev in the hold-out check (same flag as run_backtest.py)")
    args = parser.parse_args()

    cfg = CONFIGS[args.jurisdiction]
    n_test = args.n_test or cfg.n_test

    df = prepare_full_dataset(cfg)
    start = len(df) - n_test
    df_pre = df.iloc[:start].copy()      # tuning NEVER sees rows from `start` onward
    print(f"[{cfg.name}] {len(df)} months; tuning on the first {len(df_pre)} "
          f"(through {df_pre['date'].iloc[-1]:%Y-%m}); hold-out = last {n_test} months "
          f"({df['date'].iloc[start]:%Y-%m} to {df['date'].iloc[-1]:%Y-%m}).")

    combos, source = combos_to_tune(args, cfg)
    print(f"Combos to tune ({source}): {[combo_key(*c) for c in combos]}")

    for target_kind, model_name in combos:
        tune_one(df, df_pre, cfg, target_kind, model_name, args, n_test)

    print(f"\nSaved to {tuned_params_path(cfg)}")


if __name__ == "__main__":
    main()