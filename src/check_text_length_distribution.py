# src/check_text_length_distribution.py

import pandas as pd

# =====================================================
# LOAD DATASET
# =====================================================

print("Loading dataset...")

df = pd.read_csv(
    "data/processed/political_dataset_clean.csv"
)

print("Shape :", df.shape)

# =====================================================
# TEXT LENGTH
# =====================================================

df["char_length"] = df["text"].astype(str).apply(
    lambda x: len(x)
)

df["word_length"] = df["text"].astype(str).apply(
    lambda x: len(x.split())
)

# =====================================================
# FACT
# =====================================================

fact = df[
    df["label"] == 0
]

# =====================================================
# HOAX
# =====================================================

hoax = df[
    df["label"] == 1
]

# =====================================================
# REPORT
# =====================================================

print("\n===== FACT =====")

print(
    f"Total Data      : {len(fact)}"
)

print(
    f"Avg Words       : {fact['word_length'].mean():.2f}"
)

print(
    f"Median Words    : {fact['word_length'].median():.2f}"
)

print(
    f"Max Words       : {fact['word_length'].max()}"
)

print(
    f"Min Words       : {fact['word_length'].min()}"
)

print(
    f"Avg Characters  : {fact['char_length'].mean():.2f}"
)

# =====================================================

print("\n===== HOAX =====")

print(
    f"Total Data      : {len(hoax)}"
)

print(
    f"Avg Words       : {hoax['word_length'].mean():.2f}"
)

print(
    f"Median Words    : {hoax['word_length'].median():.2f}"
)

print(
    f"Max Words       : {hoax['word_length'].max()}"
)

print(
    f"Min Words       : {hoax['word_length'].min()}"
)

print(
    f"Avg Characters  : {hoax['char_length'].mean():.2f}"
)

# =====================================================
# COMPARE
# =====================================================

print("\n===== COMPARISON =====")

ratio = (
    fact["word_length"].mean()
    /
    hoax["word_length"].mean()
)

print(
    f"Fact/Hoax Length Ratio : {ratio:.2f}x"
)

# =====================================================
# SAVE
# =====================================================

summary = pd.DataFrame({

    "class": [
        "fact",
        "hoax"
    ],

    "avg_words": [
        fact["word_length"].mean(),
        hoax["word_length"].mean()
    ],

    "median_words": [
        fact["word_length"].median(),
        hoax["word_length"].median()
    ],

    "avg_chars": [
        fact["char_length"].mean(),
        hoax["char_length"].mean()
    ]

})

summary.to_csv(
    "results/text_length_distribution.csv",
    index=False
)

print("\nSaved:")
print(
    "results/text_length_distribution.csv"
)