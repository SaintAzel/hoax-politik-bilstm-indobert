# src/check_narrative_extraction.py

import pandas as pd

df = pd.read_excel(
    "data/cleaned/dataset_turnbackhoax_narrative.xlsx"
)

empty = (
    df["Narasi"]
    .fillna("")
    .str.strip()
    .eq("")
)

print("Total Data:", len(df))
print("Narasi Kosong:", empty.sum())

sample = df[empty].head(20)

for _, row in sample.iterrows():

    print("\n" + "="*80)

    print("TITLE:")
    print(row["Title"])

    print("\nFULLTEXT:")
    print(str(row["FullText"])[:1500])