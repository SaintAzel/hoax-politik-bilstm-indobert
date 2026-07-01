import pandas as pd
import re

print("Loading dataset...")

df = pd.read_csv(
    "data/processed/political_dataset_final.csv"
)

print("Shape :", df.shape)

# =====================================================
# LEAKAGE WORDS
# =====================================================

LEAK_WORDS = [

    # media fakta
    "cnn",
    "cnnindonesia",
    "kompas",
    "tempo",
    "tempoco",

    # media hoax
    "facebook",
    "twitter",
    "youtube",
    "whatsapp",
    "tiktok",
    "instagram",

    # metadata turnbackhoax
    "narasi",
    "sumber",
    "referensi",
    "arsip",
    "akun",

    # urls
    "http",
    "https",
    "www",

    # fact checking terms
    "hoax",
    "hoaks",
    "fakta",
    "faktanya",
    "penjelasan",
    "hasil",
    "periksa",
    "thumbnail"
]

# =====================================================
# CLEAN FUNCTION
# =====================================================

def remove_leakage(text):

    text = str(text).lower()

    for word in LEAK_WORDS:

        pattern = r"\b" + re.escape(word) + r"\b"

        text = re.sub(
            pattern,
            " ",
            text
        )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()

# =====================================================
# APPLY
# =====================================================

print("\nRemoving leakage words...")

df["text"] = df["text"].astype(str).apply(
    remove_leakage
)

# =====================================================
# REMOVE EMPTY
# =====================================================

before = len(df)

df = df[
    df["text"].str.strip() != ""
]

after = len(df)

print(
    f"Removed Empty Rows : {before - after}"
)

# =====================================================
# SAVE
# =====================================================

save_path = (
    "data/processed/political_dataset_clean.csv"
)

df.to_csv(
    save_path,
    index=False
)

print("\nSaved:")
print(save_path)

print("\nFinal Shape:")
print(df.shape)

print("\nSample:\n")
print(df.iloc[0]["text"][:500])