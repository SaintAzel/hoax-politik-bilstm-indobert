# src/check_text_size.py

import pandas as pd

df = pd.read_csv(
    "data/processed/train.csv"
)

print(df["text"].astype(str).str.len().describe())