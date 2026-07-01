import pandas as pd

# =====================================================
# LOAD
# =====================================================

df = pd.read_csv(
    "data/processed/political_facts.csv"
)

print("\n===== DATASET =====")
print(df.shape)

# =====================================================
# KEYWORD CHECK
# =====================================================

keywords = [

    "jokowi",
    "prabowo",
    "anies",
    "ganjar",
    "gibran",

    "megawati",
    "puan",
    "ahy",
    "sby",

    "pemilu",
    "pilpres",
    "pilkada",

    "partai",
    "dpr",
    "kpu",
    "bawaslu"
]

text = df["text"].fillna("").str.lower()

print("\n===== KEYWORD DISTRIBUTION =====\n")

for keyword in keywords:

    count = text.str.contains(
        keyword,
        regex=False
    ).sum()

    print(
        f"{keyword:<15}: {count}"
    )