import pandas as pd

from sklearn.model_selection import (
    train_test_split
)

# =====================================================
# LOAD DATASET
# =====================================================

print("Loading Clean Dataset...")

df = pd.read_csv(
    "data/processed/political_dataset_clean.csv"
)

print("Shape :", df.shape)

# =====================================================
# SPLIT
# =====================================================

train_df, test_df = train_test_split(

    df,

    test_size=0.2,

    stratify=df["label"],

    random_state=42

)

# =====================================================
# SAVE
# =====================================================

train_df.to_csv(
    "data/processed/train.csv",
    index=False
)

test_df.to_csv(
    "data/processed/test.csv",
    index=False
)

# =====================================================
# REPORT
# =====================================================

print("\n===== TRAIN =====")
print(train_df.shape)

print(
    train_df["label"].value_counts()
)

print("\n===== TEST =====")
print(test_df.shape)

print(
    test_df["label"].value_counts()
)

print("\nSaved:")
print("data/processed/train.csv")
print("data/processed/test.csv")  