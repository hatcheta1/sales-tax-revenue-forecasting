import pandas as pd
from pathlib import Path

DATA_DIR = Path("travis_county/data")

# San Leanna is a part of Travis County, but does not appear in the data, as
# they do not receive a municipal sales tax allocation from the state of Texas
TRAVIS_COUNTY_CITIES_AND_VILLAGES = ["Austin", "Pflugerville", "Manor", "Lakeway", 
                                     "Lago Vista", "Bee Cave", "West Lake Hills", 
                                     "Jonestown", "Briarcliff", "Village of The Hills", 
                                     "Rollingwood", "Point Venture", "Mustang Ridge", 
                                     "Sunset Valley", "Webberville", "Volente", 
                                     "Creedmoor"]


def extract_travis_county_cities():
    """From the full Texas data, create a CSV that only includes data from 
    Travis County."""

    full_state_df = pd.read_csv("texas_sales_tax_allocation_by_city.csv")
    travis_df = full_state_df[full_state_df["City"].isin(TRAVIS_COUNTY_CITIES_AND_VILLAGES)]

    return travis_df

def calculate_monthly_totals(travis_df: pd.DataFrame):
    """Cobine the city data to create monthly totals for Travis County."""

    # convert strings into numbers for Net Payment This Period column
    travis_df["Net Payment This Period"] = (
        travis_df["Net Payment This Period"]
            .str.replace("$", "", regex=False)
            .str.replace(",", "", regex=False)
            .astype(float)
        )

    # calculate the total for each month
    monthly = (
    travis_df.groupby(["Report Year", "Report Month"], as_index=False)["Net Payment This Period"]
        .sum()
        .rename(columns={"Net Payment This Period": "sales_tax_allocation"})
    )

    # build a date column from the existing columns
    monthly["date"] = pd.to_datetime(
    {"year": monthly["Report Year"], "month": monthly["Report Month"], "day": 1}
    )

    monthly = monthly[["date", "sales_tax_allocation"]].sort_values("date")
    monthly.to_csv(DATA_DIR/"monthly_total_sales_tax_allocation.csv", index=False)


if __name__ == "__main__":
    travis_df = extract_travis_county_cities()
    travis_df.to_csv(DATA_DIR/"sales_tax_allocation_by_city.csv", index=False)

    calculate_monthly_totals(travis_df)
