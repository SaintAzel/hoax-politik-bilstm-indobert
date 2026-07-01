import pandas as pd

df = pd.read_csv(
    "data/processed/political_dataset_clean.csv"
)

words = [

    "cnn",
    "kompas",
    "tempo",

    "facebook",
    "twitter",
    "youtube",
    "whatsapp",

    "narasi",
    "sumber",
    "akun",

    "lihat",
    "baca",
    "jakarta"
]

print("\n===== CLEAN AUDIT =====\n")

for word in words:

    count = (
        df["text"]
        .astype(str)
        .str.lower()
        .str.contains(word, regex=False)
        .sum()
    )

    print(
        f"{word:<12}: {count}"
    )