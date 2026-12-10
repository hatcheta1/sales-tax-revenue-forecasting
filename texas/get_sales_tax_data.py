import pandas as pd
from pathlib import Path

TEXAS_DIR = Path("texas")

def extract_city_data(city):
    """From the full Texas data, create a CSV that only includes data from 
    given city."""

    full_state_df = pd.read_csv(TEXAS_DIR/"state_data/texas_sales_tax_allocation_by_city.csv")
    city_df = full_state_df[full_state_df["City"] == city]

    return city_df

def calculate_monthly_totals(city_df: pd.DataFrame):
    """Calculate monthly totals for the given city."""

    # convert strings into numbers for Net Payment This Period column
    city_df["Net Payment This Period"] = (
        city_df["Net Payment This Period"]
            .str.replace("$", "", regex=False)
            .str.replace(",", "", regex=False)
            .astype(float)
        )

    # calculate the total for each month
    monthly = (
    city_df.groupby(["Report Year", "Report Month"], as_index=False)["Net Payment This Period"]
        .sum()
        .rename(columns={"Net Payment This Period": "sales_tax_allocation"})
    )

    # build a date column from the existing columns
    monthly["date"] = pd.to_datetime(
    {"year": monthly["Report Year"], "month": monthly["Report Month"], "day": 1}
    )

    monthly = monthly[["date", "sales_tax_allocation"]].sort_values("date")

    return monthly


if __name__ == "__main__":
    cities = ["Austin", "Dallas", "Fort Worth", "Houston", "San Antonio"]

    for city in cities:
        city_df = extract_city_data(city)
        monthly_df = calculate_monthly_totals(city_df)

        city_code = city.lower().replace(" ", "_")
        monthly_df.to_csv(TEXAS_DIR/city_code/"monthly_total_sales_tax_allocation.csv", index=False)
