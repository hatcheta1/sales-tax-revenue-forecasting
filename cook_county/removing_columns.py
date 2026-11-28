import pandas as pd

df = pd.read_csv("cook_county/data/complete_data.csv")

df = df[["date_dt", "CHMR", "unemp", "GasPrice", "CTA", "CPI_U"]]
df.to_csv("cook_county/data/less_features.csv", index=False)