"""
config.py
=========
Per-jurisdiction settings for the sales-tax forecasting code. This is the
ONLY place that should know about a jurisdiction's column names, data file,
or which model combo won its backtest. Everything in model_lib.py,
run_backtest.py and run_forecast.py works off a JurisdictionConfig.

A jurisdiction's folder name is its key in CONFIGS. Its data file is looked
up inside that folder (data_file), and all outputs are written to
<folder>/outputs/.

To add a new jurisdiction: make a folder for it, drop its CSV in, and add
one JurisdictionConfig entry to CONFIGS below.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class JurisdictionConfig:
    name: str                     # registry key AND folder name, e.g. "la"
    prefix: str                   # output file prefix, e.g. "la" -> la_delevel_results.csv
    data_file: str                # CSV filename inside the jurisdiction folder
    date_col: str                 # column holding the month (parsed with pd.to_datetime)
    target_col: str               # revenue column to forecast
    macro_cols: List[str]         # predictor columns known for the month being forecast

    # Optional: rename raw CSV columns before anything else (raw -> new name).
    # Handy if you want a common schema, e.g. {"ridership": "transit_ridership"}.
    # date_col / target_col / macro_cols must use the NEW names.
    column_map: Dict[str, str] = field(default_factory=dict)

    n_test: int = 24              # months held out in the walk-forward backtest

    # (target_kind, model_name) used by run_forecast.py. Set to None to use
    # the top row (lowest MAPE) of the latest backtest results instead.
    best_combo: Optional[Tuple[str, str]] = None

    # Pass/fail benchmark thresholds printed by run_backtest.py.
    # rmse_threshold is in the target's own units, so it rarely transfers
    # between jurisdictions -- leave it None to skip the RMSE check.
    r2_threshold: float = 0.93
    mape_threshold: float = 3.5
    rmse_threshold: Optional[float] = None

    @property
    def dir(self) -> Path:
        return PROJECT_ROOT / self.name

    @property
    def data_path(self) -> Path:
        return self.dir / self.data_file

    @property
    def output_dir(self) -> Path:
        return self.dir / "outputs"

    def output_path(self, suffix: str) -> Path:
        """e.g. cfg.output_path('delevel_results.csv') -> <folder>/outputs/<prefix>_delevel_results.csv"""
        return self.output_dir / f"{self.prefix}_{suffix}"


CONFIGS: Dict[str, JurisdictionConfig] = {
    # Cook County Home Rule Municipal Retailers' sales tax (CHMR)
    "cook_county": JurisdictionConfig(
        name="cook_county",
        prefix="chmr",
        data_file="data/complete_data.csv",
        date_col="date_dt",
        target_col="CHMR",
        macro_cols=["unemp", "CPI_U", "GasPrice", "CDD", "CTA",
                    "osm_shop_count", "osm_net_new", "chicago_search_sentiment"],
        best_combo=("mom_logdiff", "RandomForest"),
        rmse_threshold=8_000_000,
    ),

    # LA County sales tax revenue
    "la": JurisdictionConfig(
        name="la",
        prefix="la",
        data_file="data/complete_data.csv",
        date_col="date",
        target_col="Sales Tax Revenue",
        macro_cols=["unemp", "GasPrice", "metro_ridership", "CPI_U",
                    "la_search_sentiment", "la_news_sentiment"],
        best_combo=("yoy_logdiff", "RandomForest"),
        rmse_threshold=8_000_000,
    ),

    # NYC sales tax revenue.
    "nyc": JurisdictionConfig(
        name="nyc",
        prefix="nyc",
        data_file="data/complete_data.csv",
        date_col="date",
        target_col="sales_tax",
        macro_cols=["unemp", "GasPrice", "ridership", "nyc_search"],
        best_combo=("yoy_logdiff", "RandomForest"),
        rmse_threshold=None,
    ),

    # King County sales tax revenue
    "king_county": JurisdictionConfig(
        name="king_county",
        prefix="king_county",
        data_file="data/complete_data.csv",
        date_col="date",
        target_col="total_sales_tax",
        macro_cols=["avg_gas_price", "unemployment_rate", "consumer_price_index"],
        best_combo=("yoy_logdiff", "Ridge"),
        rmse_threshold=None,
    ),

    # Austin, TX
    # October 2025 sales tax data missing, so data is for 2013-2024
    "austin_tx": JurisdictionConfig(
        name="texas/austin",
        prefix="austin",
        data_file="complete_data.csv",
        date_col="date",
        target_col="sales_tax_allocation",
        macro_cols=["unemployment_rate", "tx_consumer_price_index", "tx_gas_price"],
        best_combo=("trend_dev", "GradientBoosting"),
        rmse_threshold=None
    ),

    # Dallas, TX
    # October 2025 sales tax data missing, so data is for 2013-2024
    "dallas_tx": JurisdictionConfig(
        name="texas/dallas",
        prefix="dallas",
        data_file="complete_data.csv",
        date_col="date",
        target_col="sales_tax_allocation",
        macro_cols=["average_gas_price", "unemployment_rate", "tx_consumer_price_index"],
        best_combo=("trend_dev", "Ridge"),
        rmse_threshold=None
    ),

    # Fort Worth, TX
    # October 2025 sales tax data missing, so data is for 2013-2024
    "fort_worth_tx": JurisdictionConfig(
        name="texas/fort_worth",
        prefix="fort_worth",
        data_file="complete_data.csv",
        date_col="date",
        target_col="sales_tax_allocation",
        macro_cols=["average_gas_price", "unemployment_rate", "tx_consumer_price_index"],
        best_combo=("trend_dev", "Ridge"),
        rmse_threshold=None
    ),

    # Houston, TX
    # October 2025 sales tax data missing, so data is for 2013-2024
    "houston_tx": JurisdictionConfig(
        name="texas/houston",
        prefix="houston",
        data_file="complete_data.csv",
        date_col="date",
        target_col="sales_tax_allocation",
        macro_cols=["average_gas_price", "unemployment_rate", "tx_consumer_price_index"],
        best_combo=("yoy_logdiff", "GradientBoosting"),
        rmse_threshold=None
    ),

    # San Antonio, TX
    # October 2025 sales tax data missing, so data is for 2013-2024
        "san_antonio_tx": JurisdictionConfig(
        name="texas/san_antonio",
        prefix="san_antonio",
        data_file="complete_data.csv",
        date_col="date",
        target_col="sales_tax_allocation",
        macro_cols=["unemployment_rate", "tx_consumer_price_index", "tx_gas_price"],
        best_combo=("trend_dev", "GradientBoosting"),
        rmse_threshold=None
    ),
}
