import pandas as pd

train_df = pd.read_csv(
    "data/processed/train_bilstm.csv"
)

text = " ".join(
    train_df["clean_text"]
    .astype(str)
    .tolist()
)

keywords = [

    "hoaks",
    "hoax",

    "faktanya",
    "fakta",

    "penjelasan",

    "referensi",

    "hasil",
    "periksa",

    "thumbnail",

    "artikel",

    "misinformasi",

    "disinformasi",

    "konten",

    "menyesatkan",

    "manipulasi",

    "cek"
]

print("\n===== LEAKAGE AUDIT =====\n")

for word in keywords:

    count = text.count(word)

    print(
        f"{word:<15}: {count}"
    )