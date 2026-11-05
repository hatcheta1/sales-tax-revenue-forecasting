import pandas as pd
from pathlib import Path

PARENT_DIR = Path()

foot_traffic_data_2017_01_02 = pd.read_csv(PARENT_DIR/"dewey-downloads/chicago-foot-traffic-data/2017-01-02--data_01c7ef55-020c-6f99-0042-fa070b04d416_104_6_0.csv.gz")
print(foot_traffic_data_2017_01_02.value_counts())

