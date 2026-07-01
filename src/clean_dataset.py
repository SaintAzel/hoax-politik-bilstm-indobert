import pandas as pd
import re

df = pd.read_csv(
    "data/processed/political_hoax_dataset.csv"
)

def clean_title(title):

    title = str(title)

    patterns = [
        r"\[SALAH\]",
        r"\[BENAR\]",
        r"\[HOAKS\]",
        r"\[FAKTA\]",
        r"\[BERITA\]"
    ]

    for pattern in patterns:
        title = re.sub(
            pattern,
            "",
            title,
            flags=re.IGNORECASE
        )

    return title.strip()

df["Title"] = df["Title"].apply(
    clean_title
)

df["text"] = (
    df["Title"].fillna("")
    + " "
    + df["FullText"].fillna("")
)

df.to_csv(
    "data/processed/political_hoax_dataset_clean.csv",
    index=False
)

print("Dataset cleaned successfully!")
print(df.shape)