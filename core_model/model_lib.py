"""
model_lib.py
============
Jurisdiction-agnostic functions for sales-tax revenue modeling. Replaces
chmr_model_lib.py / la_model_lib.py / nyc_model_lib.py: everything that
differs between jurisdictions (file, column names, macro predictors,
backtest window) lives in a JurisdictionConfig (see config.py) that is
passed in explicitly.

This file has NO top-level execution -- importing it runs nothing. Use
run_backtest.py to evaluate all target/model combos, or run_forecast.py to
predict one future month with the best combo.

Modeling approach (unchanged from the per-jurisdiction versions):
  - Model de-leveled targets (trend deviation, MoM log-change, YoY
    log-change) instead of the raw dollar level, then reconstruct the
    level afterward.
  - Add calendar month dummies (Feb..Dec, January is the baseline) to
    capture seasonality explicitly.

Internal column names (set in load_data, so nothing downstream depends on
a jurisdiction's raw column names):
  date        month timestamp
  target      raw revenue
  log_target  log(target)
  t           0..n-1 time index (== row position)
  month       1..12
  m_2..m_12   month dummies
  <macro>, <macro>_chg1, <macro>_chg12   predictors and their changes
  mom_logdiff, yoy_logdiff, trend_dev    de-leveled targets
"""

from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")   # sklearn/statsmodels FutureWarning noise, as in the originals

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from config import JurisdictionConfig

RANDOM_STATE = 42
TARGET_KINDS = ["trend_dev", "mom_logdiff", "yoy_logdiff"]
MODEL_NAMES = ["Ridge", "RandomForest", "GradientBoosting"]

# Month dummies are built explicitly (not via get_dummies(drop_first=True)) so
# January is ALWAYS the baseline and the names never depend on what's in the data.
MONTH_DUMMY_COLS = [f"m_{m}" for m in range(2, 13)]


# ---------------------------------------------------------------------
# 1. Load & basic feature engineering
# ---------------------------------------------------------------------

def _to_numeric(series: pd.Series, label: str) -> pd.Series:
    """Pass numeric columns through; clean '%' / ',' strings (e.g. '5.2%') otherwise."""
    if pd.api.types.is_numeric_dtype(series):
        return series
    cleaned = (series.astype("string")
                     .str.replace("%", "", regex=False)
                     .str.replace(",", "", regex=False)
                     .str.strip())
    try:
        return pd.to_numeric(cleaned, errors="raise").astype(float)
    except (ValueError, TypeError) as e:
        raise ValueError(f"Column '{label}' is not numeric and could not be cleaned: {e}")

# TODO: change data_path to cfg.name/data/complete_data.csv, as it is now
# uniform across JurisdictionConfigs
def load_data(cfg: JurisdictionConfig) -> pd.DataFrame:
    path = cfg.data_path
    if not path.exists():
        raise FileNotFoundError(
            f"[{cfg.name}] data file not found: {path}\n"
            f"Put the CSV in {cfg.dir} or fix data_file in config.py.")

    df = pd.read_csv(path, thousands=",")
    df = df.rename(columns=cfg.column_map)

    needed = [cfg.date_col, cfg.target_col, *cfg.macro_cols]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(
            f"[{cfg.name}] columns missing from {path.name}: {missing}\n"
            f"Columns available: {list(df.columns)}")

    # Standardize to internal names. Drop any *other* pre-existing 'date' /
    # 'target' column first so the rename can't create duplicates (the Cook
    # County file may carry both 'date' and 'date_dt').
    if cfg.date_col != "date":
        df = df.drop(columns=["date"], errors="ignore")
    if cfg.target_col != "target":
        df = df.drop(columns=["target"], errors="ignore")
    df = df.rename(columns={cfg.date_col: "date", cfg.target_col: "target"})

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    df["target"] = _to_numeric(df["target"], cfg.target_col)
    for c in cfg.macro_cols:
        df[c] = _to_numeric(df[c], c)

    if (df["target"] <= 0).any():
        raise ValueError(f"[{cfg.name}] target '{cfg.target_col}' has zero/negative values; log transform undefined.")

    # The shift(12)/iloc[i-12] logic assumes exactly one row per consecutive month.
    month_idx = df["date"].dt.year * 12 + df["date"].dt.month
    if not (month_idx.diff().dropna() == 1).all():
        raise ValueError(
            f"[{cfg.name}] dates are not one-row-per-consecutive-month "
            f"(gaps or duplicates). The YoY/MoM reconstruction needs a complete monthly series.")

    df["t"] = np.arange(len(df))                 # linear time index for trend (== row position)
    df["month"] = df["date"].dt.month
    df["log_target"] = np.log(df["target"])
    return df


def add_month_dummies(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for m in range(2, 13):                       # January (1) is the baseline
        out[f"m_{m}"] = (out["month"] == m).astype(float)
    return out


def add_macro_changes(df: pd.DataFrame, cfg: JurisdictionConfig) -> pd.DataFrame:
    # macro predictors as both level and MoM/YoY change so the differenced
    # targets (MoM/YoY) have differenced predictors too
    new = {}
    for c in cfg.macro_cols:
        new[f"{c}_chg1"] = df[c].diff(1)
        new[f"{c}_chg12"] = df[c].diff(12)
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)


# ---------------------------------------------------------------------
# 2. Target construction
# ---------------------------------------------------------------------

def build_targets(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds:
      mom_logdiff : log(target_t) - log(target_{t-1})
      yoy_logdiff : log(target_t) - log(target_{t-12})
    (trend_dev is added in prepare_full_dataset via fit_trend.)
    """
    df = df.copy()
    df["mom_logdiff"] = df["log_target"].diff(1)
    df["yoy_logdiff"] = df["log_target"].diff(12)
    return df


def fit_trend(t_train, y_train_log):
    """OLS log(target) ~ t on the slice you pass in; returns predict(t) fn."""
    X = sm.add_constant(t_train)
    model = sm.OLS(y_train_log, X).fit()
    return lambda t_new: model.predict(sm.add_constant(t_new, has_constant="add"))


def prepare_full_dataset(cfg: JurisdictionConfig) -> pd.DataFrame:
    """Convenience wrapper: load + all feature/target engineering in one call."""
    df = load_data(cfg)
    df = add_month_dummies(df)
    df = add_macro_changes(df, cfg)
    df = build_targets(df)
    # NOTE: this trend_dev uses the FULL series' trend (see backtest()'s
    # refit_trend_per_fold flag for a leak-free alternative).
    full_trend_fn = fit_trend(df["t"].values, df["log_target"].values)
    df["trend_dev"] = df["log_target"] - full_trend_fn(df["t"].values)
    return df


# ---------------------------------------------------------------------
# 3. Models
# ---------------------------------------------------------------------

def get_models():
    return {
        "Ridge": Ridge(alpha=5.0, random_state=RANDOM_STATE),
        "RandomForest": RandomForestRegressor(
            n_estimators=400, max_depth=5, min_samples_leaf=3,
            random_state=RANDOM_STATE),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=300, max_depth=3, learning_rate=0.05,
            random_state=RANDOM_STATE),
    }


def _fit_predict(model_name, X_train, y_train, X_new) -> float:
    scaler = StandardScaler().fit(X_train)
    model = get_models()[model_name]
    model.fit(scaler.transform(X_train), y_train)
    return model.predict(scaler.transform(X_new))[0]


# ---------------------------------------------------------------------
# 4. Features, metrics, level reconstruction
# ---------------------------------------------------------------------

def feature_cols_for(cfg: JurisdictionConfig, target_kind: str):
    macro = list(cfg.macro_cols) + [f"{c}_chg1" for c in cfg.macro_cols]
    if target_kind == "yoy_logdiff":
        macro = macro + [f"{c}_chg12" for c in cfg.macro_cols]
    return macro + MONTH_DUMMY_COLS


def evaluate_levels(y_true, y_pred):
    err = y_true - y_pred
    rmse = np.sqrt(np.mean(err ** 2))
    mape = np.mean(np.abs(err) / np.abs(y_true)) * 100
    ss_res = np.sum(err ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - ss_res / ss_tot
    return {
        "R2": r2,
        "MAPE_%": mape,
        "RMSE": rmse,
        # RMSE as % of mean actual level -- comparable across jurisdictions,
        # unlike raw RMSE (NYC revenue is ~10-20x LA's).
        "nRMSE_%": rmse / np.mean(y_true) * 100,
    }


def _reconstruct_log_level(df, idx, target_kind, pred, trend_fn=None):
    """
    Turn a de-leveled prediction for the month at row position `idx` back
    into a log level. `idx` may be len(df) (a month not yet in df): MoM/YoY
    only need earlier rows, and t == row position, so the trend works too.
    """
    if target_kind == "trend_dev":
        return trend_fn(np.array([idx]))[0] + pred
    if target_kind == "mom_logdiff":
        return df["log_target"].iloc[idx - 1] + pred
    if target_kind == "yoy_logdiff":
        return df["log_target"].iloc[idx - 12] + pred
    raise ValueError(f"unknown target_kind: {target_kind}")


# ---------------------------------------------------------------------
# 5. Rolling-origin backtest for each (target-formulation x model)
# ---------------------------------------------------------------------

def backtest(df, cfg: JurisdictionConfig, target_kind, model_name,
             n_test=None, refit_trend_per_fold=False):
    """
    Walk-forward: for each held-out month i (last n_test months), fit on all
    data strictly before i, predict month i, reconstruct the absolute target
    level, then move to i+1 (expanding window).

    refit_trend_per_fold (trend_dev only):
      False (default) -- training targets use the trend fit on the FULL
        series (what the original scripts did; kept as the default so old
        results reproduce). The fold's training targets therefore "see" the
        held-out months through the trend line, and are inconsistent with the
        per-fold trend used to reconstruct the level.
      True -- training targets AND reconstruction both use a trend fit on the
        training slice only. Leak-free; expect trend_dev numbers to change.
    """
    n = len(df)
    n_test = n_test or cfg.n_test
    start = n - n_test
    if start < 13:
        raise ValueError(f"n_test={n_test} leaves only {start} rows before the first test month; "
                         f"need at least 13 so the 12-month lookbacks are valid.")

    feats = feature_cols_for(cfg, target_kind)
    preds_level, actual_level, dates = [], [], []

    for i in range(start, n):
        train = df.iloc[:i].dropna(subset=feats + [target_kind]).copy()
        test_row = df.iloc[[i]]

        X_train = train[feats].values
        y_train = train[target_kind].values

        trend_fn = None
        if target_kind == "trend_dev":
            trend_fn = fit_trend(train["t"].values, train["log_target"].values)
            if refit_trend_per_fold:
                y_train = train["log_target"].values - trend_fn(train["t"].values)

        pred_target = _fit_predict(model_name, X_train, y_train, test_row[feats].values)
        log_level_pred = _reconstruct_log_level(df, i, target_kind, pred_target, trend_fn)

        preds_level.append(np.exp(log_level_pred))
        actual_level.append(df["target"].iloc[i])
        dates.append(df["date"].iloc[i])

    metrics = evaluate_levels(np.array(actual_level), np.array(preds_level))
    return metrics, pd.DataFrame({
        "date": dates, "actual": actual_level, "predicted": preds_level
    })


def month_effects_table(df, cfg: JurisdictionConfig) -> pd.DataFrame:
    """Seasonal coefficients vs. January from a full-sample HAC-robust OLS on trend_dev."""
    feats = feature_cols_for(cfg, "trend_dev")
    fit_df = df.dropna(subset=feats + ["trend_dev"])
    X = sm.add_constant(fit_df[feats].astype(float))
    ols = sm.OLS(fit_df["trend_dev"].astype(float), X).fit(
        cov_type="HAC", cov_kwds={"maxlags": 3})
    table = pd.DataFrame({
        "coef_log_dev": ols.params[MONTH_DUMMY_COLS],
        "p_value": ols.pvalues[MONTH_DUMMY_COLS],
    })
    table["approx_pct_effect_vs_Jan"] = (np.exp(table["coef_log_dev"]) - 1) * 100
    return table


# ---------------------------------------------------------------------
# 6. Choosing the combo, and forecasting a single future month
#    (nowcasting: requires that month's macro inputs already be known)
# ---------------------------------------------------------------------

def best_combo_from_results(cfg: JurisdictionConfig):
    """(target_kind, model_name) with the lowest MAPE in the latest backtest results CSV."""
    path = cfg.output_path("delevel_results.csv")
    if not path.exists():
        raise FileNotFoundError(
            f"No backtest results at {path}. Run `python core_model/run_backtest.py {cfg.name}` first, "
            f"or set best_combo in config.py.")
    results = pd.read_csv(path, index_col=0)
    key = results.sort_values("MAPE_%").index[0]
    target_kind, model_name = [s.strip() for s in key.split("|")]
    return target_kind, model_name


def forecast_next_month(df, cfg: JurisdictionConfig, next_month_features: dict,
                        target_kind=None, model_name=None) -> float:
    """
    Refits <target_kind> | <model_name> on ALL available history, then
    predicts revenue for the month right after the last row of df.

    target_kind / model_name default to cfg.best_combo.

    next_month_features must contain a value for every column in
    cfg.macro_cols (optionally also 'month', 1-12, which must match the month
    following df's last row -- it is a guard against forecasting the wrong
    month). These must be values you already know for that month, NOT values
    you're also trying to forecast.

    For yoy_logdiff, df must already contain the same-month-last-year row
    (it does automatically if df's last row is the month before the one
    you're forecasting).

    Returns the predicted revenue level.
    """
    if target_kind is None or model_name is None:
        if cfg.best_combo is None:
            raise ValueError("Pass target_kind and model_name, or set best_combo in config.py.")
        default_kind, default_model = cfg.best_combo
        target_kind = target_kind or default_kind
        model_name = model_name or default_model

    missing = [c for c in cfg.macro_cols if c not in next_month_features]
    if missing:
        raise ValueError(f"[{cfg.name}] next_month_features is missing: {missing}\n"
                         f"Required: {cfg.macro_cols} (+ optional 'month')")

    n = len(df)
    last_date = df["date"].iloc[-1]
    expected_month = last_date.month % 12 + 1
    month = next_month_features.get("month", expected_month)
    if month != expected_month:
        raise ValueError(
            f"[{cfg.name}] data ends {last_date:%Y-%m}, so the next month is {expected_month}, "
            f"but features say month={month}. This code forecasts exactly one month past the "
            f"end of the data.")

    feats = feature_cols_for(cfg, target_kind)
    last_row = df.iloc[-1]
    new_row = {}
    for c in cfg.macro_cols:
        new_row[c] = next_month_features[c]
        new_row[f"{c}_chg1"] = next_month_features[c] - last_row[c]
        if target_kind == "yoy_logdiff":
            new_row[f"{c}_chg12"] = next_month_features[c] - df.iloc[-12][c]
    for m in range(2, 13):
        new_row[f"m_{m}"] = 1.0 if month == m else 0.0

    anchor = {"trend_dev": 0.0,
              "mom_logdiff": df["log_target"].iloc[-1],
              "yoy_logdiff": df["log_target"].iloc[-12]}[target_kind]
    if not np.isfinite(anchor):
        raise ValueError(f"[{cfg.name}] the row used to anchor the {target_kind} forecast has a missing target.")

    fit_df = df.dropna(subset=feats + [target_kind])
    trend_fn = None
    if target_kind == "trend_dev":
        trend_fn = fit_trend(df["t"].values, df["log_target"].values)

    X_new = pd.DataFrame([new_row])[feats].values
    pred_target = _fit_predict(model_name, fit_df[feats].values, fit_df[target_kind].values, X_new)
    log_level_pred = _reconstruct_log_level(df, n, target_kind, pred_target, trend_fn)
    return float(np.exp(log_level_pred))
