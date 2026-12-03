"""
run_forecast.py
===============
Predicts revenue for ONE additional month (the month right after the last row
of the jurisdiction's data) using the best combo from backtesting, WITHOUT
re-running the full backtest.

IMPORTANT -- read before using:
  The model predicts month t's revenue using month t's own macro inputs
  (unemployment, gas price, ridership, etc.), so it can only forecast a month
  for which you already know those macro values ("nowcasting" -- e.g.
  predicting last month's or this month's revenue before the tax data itself
  is published, using macro data that's already out).

  It CANNOT forecast several months ahead unless you also supply forecasted
  macro inputs for those future months, chaining forward month by month.
  Naively holding macro inputs flat is not recommended -- errors compound
  silently.

  For yoy_logdiff combos the prediction is anchored to the actual value from
  12 months earlier, so the data file must already contain that row (it does
  if the data ends the month before the one you're forecasting).

Which combo is used (first match wins):
  1. --target-kind / --model on the command line
  2. best_combo pinned in config.py
  3. the lowest-MAPE row of <jurisdiction>/outputs/<prefix>_delevel_results.csv
     (written by run_backtest.py)

Hyperparameters: if run_tune.py has been run and its tuned settings for the chosen
combo were ADOPTED (they beat the defaults on the hold-out), they're used
automatically. --use-tuned forces non-adopted tuned settings; --default-params
ignores tuned settings entirely.

Inputs: a JSON file with one value per macro column in config.py (and
optionally "month"). Default location: <jurisdiction>/next_month_features.json.

Usage:
    python core_model/run_forecast.py la
    python core_model/run_forecast.py la --features path/to/features.json
    python core_model/run_forecast.py nyc --target-kind yoy_logdiff --model Ridge
    python core/run_forecast.py la --default-params
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from config import CONFIGS
from model_lib import (
    MODEL_NAMES, TARGET_KINDS, best_combo_from_results, forecast_next_month,
    prepare_full_dataset, load_tuned_entry, load_tuned_file
)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("IMPORTANT")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("jurisdiction", choices=sorted(CONFIGS))
    parser.add_argument("--features", type=Path, default=None,
                        help="JSON file of next-month inputs "
                             "(default: <jurisdiction>/next_month_features.json)")
    parser.add_argument("--target-kind", choices=TARGET_KINDS, default=None)
    parser.add_argument("--model", choices=MODEL_NAMES, default=None)

    group = parser.add_mutually_exclusive_group()
    group.add_argument("--use-tuned", action="store_true",
                       help="use run_tune.py's settings even if they weren't adopted")
    group.add_argument("--default-params", action="store_true",
                       help="ignore tuned settings; use the defaults")
    args = parser.parse_args()

    cfg = CONFIGS[args.jurisdiction]

    features_path = args.features or (cfg.dir / "next_month_features.json")
    if not features_path.exists():
        template = Path(__file__).resolve().parent / "example_features" / f"{cfg.name}.json"
        sys.exit(f"Features file not found: {features_path}\n"
                 f"Copy the template {template} there (or pass --features) and fill in the "
                 f"values you know for the month you're forecasting.")
    with open(features_path) as f:
        features = json.load(f)

    extra = sorted(set(features) - set(cfg.macro_cols) - {"month"})
    if extra:
        print(f"Ignoring unrecognized keys in {features_path.name}: {extra}")

    df = prepare_full_dataset(cfg)

    # Resolve which (target_kind, model) to use.
    target_kind, model_name, source = args.target_kind, args.model, "command line"
    if target_kind is None or model_name is None:
        if cfg.best_combo is not None:
            default_kind, default_model = cfg.best_combo
            source = "config.py"
        else:
            default_kind, default_model = best_combo_from_results(cfg)
            source = "latest backtest results"
        target_kind = target_kind or default_kind
        model_name = model_name or default_model

    # Hyperparameters: tuned (if adopted or forced) or the defaults.
    params, hp_note = None, "default hyperparameters"
    entry = load_tuned_entry(cfg, target_kind, model_name)
    if args.default_params:
        hp_note = "default hyperparameters (--default-params)"
    elif entry is None:
        if load_tuned_file(cfg):
            hp_note = "default hyperparameters (no tuned settings saved for this combo)"
    elif entry.get("adopted") or args.use_tuned:
        params = entry["params"]
        hp_note = (f"tuned hyperparameters {params}" +
                   ("" if entry.get("adopted") else " (NOT adopted; forced by --use-tuned)"))
        if entry.get("data_end") != f"{df['date'].iloc[-1]:%Y-%m}":
            hp_note += (f"\n  note: tuned on data ending {entry.get('data_end')}; data now ends "
                        f"{df['date'].iloc[-1]:%Y-%m} -- consider rerunning run_tune.py")
    else:
        hp_note = ("default hyperparameters (tuned settings exist but weren't adopted: they didn't "
                   "beat the defaults on the hold-out; --use-tuned forces them)")

    pred = forecast_next_month(df, cfg, features, target_kind=target_kind, model_name=model_name)

    next_date = df["date"].iloc[-1] + pd.DateOffset(months=1)
    prior_year = df["target"].iloc[-12]
    print(f"[{cfg.name}] combo: {target_kind} | {model_name}  (from {source})")
    print(f"Hyperparameters: {hp_note}")
    print(f"Data ends {df['date'].iloc[-1]:%Y-%m}; forecasting {next_date:%B %Y}")
    print(f"Predicted {cfg.target_col} for {next_date:%Y-%m}: ${pred:,.0f}")
    print(f"  (same month last year: ${prior_year:,.0f}; implied YoY change: {pred / prior_year - 1:+.1%})")


if __name__ == "__main__":
    main()
