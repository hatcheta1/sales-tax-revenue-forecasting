import pandas as pd
from pathlib import Path

DATA_DIR = Path("bexar_county/data")

# St. Hedwig not included in the dataset
BEXAR_COUNTY_CITIES_AND_VILLAGES = ["San Antonio", "Converse", "Universal City",
                                     "Live Oak", "Fair Oaks Ranch", "Selma", 
                                     "Leon Valley", "Helotes", "Kirby", 
                                     "Alamo Heights", "Sandy Oaks", "Windcrest",
                                     "Terrell Hills", "Castle Hills", 
                                     "Shavano Park", "Elmendorf", "Hollywood Park", 
                                     "Balcones Heights", "Olmos Park", "Somerset", 
                                     "Von Ormy", "China Grove", "Hill Country Village", 
                                     "Grey Forest"]


def extract_bexar_county_cities():
    """From the full Texas data, create a CSV that only includes data from 
    Travis County."""

    full_state_df = pd.read_csv("texas_sales_tax_allocation_by_city.csv")
    bexar_df = full_state_df[full_state_df["City"].isin(BEXAR_COUNTY_CITIES_AND_VILLAGES)]

    return bexar_df

def calculate_monthly_totals(bexar_df: pd.DataFrame):
    """Cobine the city data to create monthly totals for Bexar County."""

    # convert strings into numbers for Net Payment This Period column
    bexar_df["Net Payment This Period"] = (
        bexar_df["Net Payment This Period"]
            .str.replace("$", "", regex=False)
            .str.replace(",", "", regex=False)
            .astype(float)
        )

    # calculate the total for each month
    monthly = (
    bexar_df.groupby(["Report Year", "Report Month"], as_index=False)["Net Payment This Period"]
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
    bexar_df = extract_bexar_county_cities()
    bexar_df.to_csv(DATA_DIR/"sales_tax_allocation_by_city.csv", index=False)

    calculate_monthly_totals(bexar_df)
