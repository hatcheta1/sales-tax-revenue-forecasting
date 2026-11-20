import json
from pathlib import Path

import pandas as pd

INPUT_DIR = Path("cook_county/data/raw_foot_traffic_data")
OUTPUT_DIR = Path("cook_county/data/monthly_foot_traffic_data")

USECOLS = ["CITY", "DATE_RANGE_START", "VISIT_COUNTS", "VISITS_BY_DAY"]


def process_file(path: Path) -> pd.DataFrame:
    """Return daily Chicago visit totals for one weekly file."""
    df = pd.read_csv(path, usecols=USECOLS)

    # exact match only (case-insensitive): excludes "West Chicago", "Chicago Heights", etc.
    df = df[df["CITY"].astype(str).str.strip(" ,").str.lower() == "chicago"]

    week_start = pd.to_datetime(df["DATE_RANGE_START"].iloc[0]).normalize()

    # split the week into 7 days so weeks that straddle two months are
    # assigned to the correct month.
    daily = pd.DataFrame(df["VISITS_BY_DAY"].map(json.loads).tolist()).sum()
    dates = pd.date_range(week_start, periods=7, freq="D")
    return pd.DataFrame({"date": dates, "total_visits": daily.to_numpy()})


def main():
    seen_files = set()
    seen_weeks = set()
    daily_frames = []

    for path in sorted(INPUT_DIR.glob("*.csv")):
        if path.name in seen_files:
            continue
        seen_files.add(path.name)

        day_df = process_file(path)

        week_key = day_df["date"].iloc[0]
        if week_key in seen_weeks:
            print(f"WARNING: week {week_key.date()} already seen, skipping {path.name}")
            continue
        seen_weeks.add(week_key)

        daily_frames.append(day_df)

    daily = pd.concat(daily_frames, ignore_index=True)
    daily["month_start"] = daily["date"].dt.to_period("M").dt.to_timestamp()

    monthly = (
        daily.groupby("month_start", as_index=False)["total_visits"].sum()
        .rename(columns={"month_start": "date"})
    )

    monthly.to_csv(OUTPUT_DIR / "chicago_monthly_all.csv", index=False)

if __name__ == "__main__":
    # main()
    chicago_data_path = Path("cook_county/combined_CC_v7.csv")
    chicago_df = pd.read_csv(chicago_data_path)


    foot_traffic_df = pd.read_csv(OUTPUT_DIR/"chicago_monthly_all.csv")
    df = pd.merge(
        chicago_df,
        foot_traffic_df,
        left_on="date_dt",
        right_on="date",
        how="right"
    )

    df = df.drop(columns="date")

    df.to_csv("cook_county/complete_data_with_foot_traffic.csv", index=False)