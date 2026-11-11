import pandas as pd
from pathlib import Path

DATA_DIR = Path("king_county/data")

def calculate_sales_tax_totals(df):
    """..."""

    # rename duplicate month columns
    df = df.rename(columns={"Month": "MonthNum", "Month.1": "MonthName"})

    # calculate the total for each month
    monthly = (
    df.groupby(["Year", "MonthNum"], as_index=False)["Distribution"]
      .sum()
      .rename(columns={"Distribution": "total_sales_tax"})
    )

    # build a date column from the existing columns
    monthly["date"] = pd.to_datetime(
    {"year": monthly["Year"], "month": monthly["MonthNum"], "day": 1}
    )

    monthly = monthly[["date", "total_sales_tax"]].sort_values("date")
    monthly.to_csv(DATA_DIR/"monthly_total_sales_tax.csv", index=False)

if __name__ == "__main__":
    sales_tax_df = pd.to_csv(DATA_DIR/"sales_tax.csv")
    calculate_sales_tax_totals(sales_tax_df)