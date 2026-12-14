import pandas as pd
import numpy as np
from pathlib import Path

TEXAS_DIR = Path("texas")

TEXAS_COLUMN_NAMES = {
    "Consumer Price Index TX": "tx_consumer_price_index", 
    "Unemployment TX": "tx_unemployment", 
    "Retail Gasoline Price TX": "tx_gas_price"
}

SALES_TAX_FILENAME = "monthly_total_sales_tax_allocation.csv"
TEXAS_CITY_FILES = {
    "austin": ["austin/unemployment.csv"],
    "dallas": ["dallas/gas_prices.csv", "dallas/unemployment.csv"],
    # this data from the FRED is for both Dallas and Fort Worth, so it is only
    # stored in the texas/dallas folder
    "fort_worth": ["dallas/gas_prices.csv", "dallas/unemployment.csv"],
    "houston": ["houston/gas_prices.csv", "houston/unemployment.csv"],
    "san_antonio": ["san_antonio/unemployment.csv"]
}

def clean_texas_cpi_and_gas_data():
    """Clean the Texas Economic Indicators data to ready it for merging with
    city data."""

    state_df = pd.read_csv(TEXAS_DIR/"state_data/texas_economic_indicators.csv")

    # build a date column from the existing columns
    state_df["date"] = pd.to_datetime(
    {"year": state_df["Year"], "month": state_df["Month"], "day": 1}
    )
    
    state_df = state_df[["date", 
                         "Consumer Price Index TX", 
                         "Unemployment TX", 
                         "Retail Gasoline Price TX"]].rename(
                             columns=TEXAS_COLUMN_NAMES
                         )

    state_df = state_df.replace([""], np.nan)
    state_df = state_df.dropna(axis=0)

    return state_df


def merge_city_data(city_code: str, city_files: list, texas_indicators: pd.DataFrame):
    """Merge the complete dataset for a city."""

    city_df = pd.read_csv(TEXAS_DIR/city_code/SALES_TAX_FILENAME)

    has_city_gas = any("gas_prices" in file for file in city_files)
    columns = ["date", "tx_consumer_price_index"]
    if not has_city_gas:
        columns.append("tx_gas_price")

    needed_texas_indicators = texas_indicators[columns]

    for filename in city_files:
        file_df = pd.read_csv(TEXAS_DIR/filename)
        city_df = city_df.merge(file_df, left_on="date", right_on="observation_date", how="left")

        # remove extra date column
        city_df = city_df.drop(columns="observation_date", errors="ignore")

    # ensure the columns are of the same type
    city_df["date"] = pd.to_datetime(city_df["date"])
    needed_texas_indicators["date"] = pd.to_datetime(needed_texas_indicators["date"])

    city_df = city_df.merge(needed_texas_indicators, on="date", how="left")

    city_df = city_df.replace([""], np.nan)
    city_df = city_df.dropna(axis=0)
    city_df.to_csv(TEXAS_DIR/city_code/"complete_data.csv", index=False)

if __name__ == "__main__":
    texas_indicators_df = clean_texas_cpi_and_gas_data()
    texas_indicators_df.to_csv(TEXAS_DIR/"state_data/tx_cpi_gas_unemp.csv", index=False)

    for city, files in TEXAS_CITY_FILES.items():
        merge_city_data(
            city_code=city,
            city_files=files,
            texas_indicators=texas_indicators_df
        )
