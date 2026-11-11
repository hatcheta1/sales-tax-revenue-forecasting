import pandas as pd
# from pathlib import Path

from clean_data import DATA_DIR

CONSUMER_PRICE_INDEX_DF = pd.read_csv(DATA_DIR/"western_us_consumer_price_index.csv")
GAS_PRICES_DF = pd.read_csv(DATA_DIR/"average_gas_prices.csv")
MONTHLY_SALES_TAX_DF = pd.read_csv(DATA_DIR/"monthly_total_sales_tax.csv")
UNEMPLOYMENT_DF = pd.read_csv(DATA_DIR/"unemployment.csv")

DATE = "date"
OBSERVATION_DATE = "observation_date"
LEFT = "left"

def merge_all_data():
    """Merge all of the King County data into one CSV file."""

    sales_tax_and_gas = pd.merge(
        MONTHLY_SALES_TAX_DF,
        GAS_PRICES_DF.rename(columns={"APUS49D7471A": "avg_gas_price"}),
        left_on=DATE,
        right_on=OBSERVATION_DATE,
        how=LEFT
    )

    sales_tax_gas_and_unemployment = pd.merge(
        sales_tax_and_gas,
        UNEMPLOYMENT_DF.rename(columns={"WAKING5URN": "unemployment_rate"}),
        left_on=DATE,
        right_on=OBSERVATION_DATE,
        how=LEFT
    )

    all_features = pd.merge(
        sales_tax_gas_and_unemployment,
        CONSUMER_PRICE_INDEX_DF.rename(columns={"CUUR0400SA0": "consumer_price_index"}),
        left_on=DATE,
        right_on=OBSERVATION_DATE,
        how=LEFT
    )

    # drop all of the observation_date columns
    all_features = all_features.drop(columns=all_features.filter(regex='^observation'))

    return all_features


if __name__ == "__main__":
    all_data_combined = merge_all_data()
    all_data_combined.to_csv(DATA_DIR/"king_county_features.csv", index=False)