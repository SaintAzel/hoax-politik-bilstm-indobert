# src/check_turnback_text.py

import pandas as pd

df = pd.read_excel(
    "data/cleaned/dataset_turnbackhoax_10k_cleaned.xlsx"
)

df = df[df["politik"] == 1]

for i in range(5):

    print("\n" + "="*80)

    print("TITLE:")
    print(df.iloc[i]["Title"])

    print("\nFULLTEXT:")
    print(str(df.iloc[i]["FullText"])[:1500])

    print("\nNARASI:")
    print(str(df.iloc[i]["Narasi"])[:1500])

    print("\nCLEAN NARASI:")
    print(str(df.iloc[i]["Clean Narasi"])[:1500])