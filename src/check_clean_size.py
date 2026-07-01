# src/check_clean_size.py

import pandas as pd

df = pd.read_csv(
    "data/processed/train_bilstm.csv"
)

print(
    df["clean_text"]
    .astype(str)
    .str.len()
    .describe()
)