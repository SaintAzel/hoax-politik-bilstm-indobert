import pandas as pd

df = pd.read_csv(
    "data/processed/political_hoax_dataset_clean.csv"
)

print(df.head(10)[["Title", "label"]])