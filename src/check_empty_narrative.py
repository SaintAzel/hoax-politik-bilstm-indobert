import pandas as pd

df = pd.read_excel(
    "data/cleaned/dataset_turnbackhoax_narrative.xlsx"
)

empty = df[
    df["narrative"].fillna("").str.strip() == ""
]

print("Total Empty:", len(empty))

for _, row in empty.head(20).iterrows():

    print("\n" + "="*80)

    print("TITLE:")
    print(row["Title"])

    print("\nFULLTEXT:")
    print(str(row["FullText"])[:3000])