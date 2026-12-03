"""
run_backtest.py
===============
Evaluates all (target-formulation x model) combinations for one jurisdiction
via rolling-origin backtest and saves the comparison tables. This is the
"does the de-leveling approach work, and which combo is best" script.

  1. Model de-leveled targets instead of the raw dollar level:
       trend_dev   : log(target) minus a fitted log-linear growth trend
       mom_logdiff : month-over-month log-change
       yoy_logdiff : year-over-year log-change
  2. Add calendar month dummies (Feb..Dec, Jan baseline) to every model.
  3. Reconstruct absolute-dollar revenue from each de-leveled prediction and
     evaluate ONLY on reconstructed levels (R^2, MAPE, RMSE, nRMSE).
  4. Walk-forward backtest over the last n_test months for Ridge,
     RandomForest and GradientBoosting.

Usage (from anywhere):
    python core_model/run_backtest.py la
    python core_model/run_backtest.py cook_county
    python core_model/run_backtest.py nyc --n-test 18
    python core_model/run_backtest.py la --refit-trend      leak-free trend_dev (see model_lib.backtest)
    python core/run_backtest.py la --use-tuned              also compare default vs. run_tune.py's settings

Outputs, written to <jurisdiction>/outputs/:
    <prefix>_delevel_results.csv            metrics for all 9 combos (sorted by MAPE)
    <prefix>_month_dummy_effects.csv        seasonal coefficients vs. January
    <prefix>_best_backtest_predictions.csv  actual vs. predicted for the winner
    <prefix>_tuned_vs_default.csv           only with --use-tuned
"""

import argparse
import sys

import pandas as pd

from config import CONFIGS
from model_lib import (
    MODEL_NAMES, TARGET_KINDS, backtest, month_effects_table, prepare_full_dataset,
    compare_params, describe_missing, load_tuned_file
)


def print_threshold_check(results_df, cfg):
    parts = [f"R2>{cfg.r2_threshold}", f"MAPE<{cfg.mape_threshold}%"]
    if cfg.rmse_threshold is not None:
        parts.append(f"RMSE<{cfg.rmse_threshold:,.0f}")
    print(f"\n--- vs. benchmark thresholds ({', '.join(parts)}) ---")
    for key, row in results_df.iterrows():
        ok = row["R2"] > cfg.r2_threshold and row["MAPE_%"] < cfg.mape_threshold
        if cfg.rmse_threshold is not None:
            ok = ok and row["RMSE"] < cfg.rmse_threshold
        print(f"{key:35s} {'PASS' if ok else 'fail'}")


def print_tuned_comparison(df, cfg, n_test, refit_trend):
    """Default vs. tuned hyperparameters for every combo run_tune.py has tuned."""
    tuned = load_tuned_file(cfg)
    if not tuned or not tuned.get("combos"):
        print(f"\n--use-tuned: no tuned parameters found. Run `python core/run_tune.py {cfg.name}` first.")
        return
    windows = sorted({w for w in (12, 18, 24) if w <= n_test} | {n_test})
    frames = []
    for key, entry in tuned["combos"].items():
        kind, model = [s.strip() for s in key.split("|")]
        comp = compare_params(df, cfg, kind, model, entry["params"], windows,
                              refit_trend_per_fold=refit_trend)
        comp.insert(0, "combo", key)
        comp.insert(1, "adopted", entry.get("adopted", False))
        frames.append(comp)
    out = pd.concat(frames, ignore_index=True)
    print("\n=== Default vs. tuned hyperparameters (MAPE_gain > 0 = tuned is better) ===\n")
    print(out.round(3).to_string(index=False))
    print("\nTuning only saw data before each entry's hold-out window, so the most recent months "
          "are the honest ones; months added since tuning are a fully fresh check.")
    out.to_csv(cfg.output_path("tuned_vs_default.csv"), index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("Usage")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("jurisdiction", choices=sorted(CONFIGS))
    parser.add_argument("--n-test", type=int, default=None,
                        help="months held out (default: n_test from config.py)")
    parser.add_argument("--refit-trend", action="store_true",
                        help="refit the trend inside each fold for trend_dev "
                             "(leak-free; changes trend_dev results vs. the original scripts)")
    parser.add_argument("--use-tuned", action="store_true",
                        help="after the normal backtest, compare default vs. the tuned "
                             "hyperparameters saved by run_tune.py")
    args = parser.parse_args()

    cfg = CONFIGS[args.jurisdiction]
    n_test = args.n_test or cfg.n_test

    df = prepare_full_dataset(cfg)
    print(f"[{cfg.name}] {len(df)} months, {df['date'].min():%Y-%m} to {df['date'].max():%Y-%m}; "
          f"macro predictors: {cfg.macro_cols}")
    missing_report = describe_missing(df, cfg)
    if missing_report:
        print("\nWARNING: blank values found (any row with a blank feature or target is "
              "dropped from training):\n" + missing_report + "\n")

    results, detail = {}, {}
    for target_kind in TARGET_KINDS:
        for model_name in MODEL_NAMES:
            key = f"{target_kind} | {model_name}"
            try:
                metrics, det = backtest(df, cfg, target_kind, model_name,
                                        n_test=n_test, refit_trend_per_fold=args.refit_trend)
                results[key] = metrics
                detail[key] = det
            except Exception as e:
                print(f"  ! {key} failed: {e}")

    if not results:
        sys.exit("All combos failed; nothing to report.")

    results_df = pd.DataFrame(results).T.sort_values("MAPE_%")
    results_df["n_months"] = results_df["n_months"].astype(int)
    print(f"\n=== Rolling-origin backtest (last {n_test} months), reconstructed levels ===\n")
    print(results_df.round(3).to_string())
    if (results_df["n_months"] < n_test).any():
        print(f"\nNOTE: n_months < {n_test} means some held-out months were skipped because an "
              f"input, the target, or the anchor month was blank (see the WARNING above, if any).")

    print_threshold_check(results_df, cfg)

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(cfg.output_path("delevel_results.csv"))

    month_table = month_effects_table(df, cfg)
    month_table.to_csv(cfg.output_path("month_dummy_effects.csv"))
    print("\n=== Month effects (relative to January baseline), "
          "from HAC-robust OLS on trend deviation ===\n")
    print(month_table.round(4).to_string())

    best_key = results_df.index[0]
    detail[best_key].to_csv(cfg.output_path("best_backtest_predictions.csv"), index=False)
    print(f"\nBest performing combo: {best_key}")
    print(f"Outputs written to {cfg.output_dir}")
    if args.use_tuned:
        print_tuned_comparison(df, cfg, n_test, args.refit_trend)
    if cfg.best_combo and best_key.replace(" ", "") != "|".join(cfg.best_combo):
        print(f"NOTE: config.py pins best_combo={cfg.best_combo}, which differs from this run's winner.")


if __name__ == "__main__":
    main()
