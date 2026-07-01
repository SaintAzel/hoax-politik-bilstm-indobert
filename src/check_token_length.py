# src/check_token_length.py

import pandas as pd

df = pd.read_csv(
    "data/processed/train_bilstm.csv"
)

token_lengths = (
    df["clean_text"]
    .astype(str)
    .apply(lambda x: len(x.split()))
)

print(token_lengths.describe())