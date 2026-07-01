import pandas as pd

df = pd.read_csv(
    "data/processed/political_hoax.csv"
)

keywords = [
    "jokowi",
    "prabowo",
    "anies",
    "ganjar",
    "gibran",
    "megawati",
    "puan",
    "sby",
    "ahy",
    "presiden",
    "partai",
    "pemilu",
    "pilpres",
    "dpr",
    "kpu",
    "bawaslu"
]

print("\n===== KEYWORD DISTRIBUTION =====\n")

for keyword in keywords:

    count = df["text"].str.lower().str.contains(
        keyword,
        na=False
    ).sum()

    print(
        f"{keyword:15s}: {count}"
    )