# src/check_explanation_leakage.py

import pandas as pd

df = pd.read_csv(
    "data/processed/train_bilstm.csv"
)

words = [
    "penjelasan",
    "faktanya",
    "ditelusuri",
    "thumbnail",
    "referensi",
    "artikel",
    "hasil periksa",
    "hasil penelusuran"
]

for word in words:

    count = df["clean_text"].str.contains(
        word,
        case=False,
        na=False
    ).sum()

    print(word, ":", count)