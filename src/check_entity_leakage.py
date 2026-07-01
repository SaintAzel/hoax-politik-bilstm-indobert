# src/check_entity_leakage.py

import pandas as pd

print("Loading dataset...")

df = pd.read_csv(
    "data/processed/political_dataset_final.csv"
)

entities = [

    "jokowi",
    "prabowo",
    "anies",
    "ganjar",
    "gibran",
    "megawati",
    "puan",
    "ahy",
    "sby"
]

print("\n===== ENTITY DISTRIBUTION =====\n")

for name in entities:

    hoax_count = (
        df[df["label"] == 1]["text"]
        .astype(str)
        .str.lower()
        .str.contains(name)
        .sum()
    )

    fact_count = (
        df[df["label"] == 0]["text"]
        .astype(str)
        .str.lower()
        .str.contains(name)
        .sum()
    )

    print(
        f"{name:<10} | Hoax: {hoax_count:<5} | Fact: {fact_count}"
    )