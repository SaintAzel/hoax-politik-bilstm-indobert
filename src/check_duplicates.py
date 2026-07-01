# src/check_duplicates.py

import pandas as pd

df = pd.read_csv(
    "data/processed/political_hoax_dataset.csv"
)

print("Total Data:")
print(len(df))

print("\nDuplicate Text:")
print(df["text"].duplicated().sum())

print("\nDuplicate Title:")
print(df["Title"].duplicated().sum())

print("\nDuplicate FullText:")
print(df["FullText"].duplicated().sum())