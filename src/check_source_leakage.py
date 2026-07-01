# src/check_source_leakage.py

import pandas as pd

print("Loading dataset...")

df = pd.read_csv(
    "data/processed/political_dataset_final.csv"
)

source_words = [

    "cnn",
    "kompas",
    "tempo",

    "facebook",
    "twitter",
    "youtube",
    "whatsapp",
    "tiktok",
    "instagram",

    "cnnindonesia",
    "kompascom",
    "tempoco"
]

print("\n===== SOURCE LEAKAGE CHECK =====\n")

for word in source_words:

    count = (
        df["text"]
        .astype(str)
        .str.lower()
        .str.contains(word, regex=False)
        .sum()
    )

    print(
        f"{word:<15}: {count}"
    )