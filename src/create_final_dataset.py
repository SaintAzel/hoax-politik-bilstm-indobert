import pandas as pd
from sklearn.utils import shuffle

# =====================================================
# LOAD
# =====================================================

print("Loading Dataset...")

facts = pd.read_csv(
    "data/processed/political_facts.csv"
)

hoax = pd.read_csv(
    "data/processed/political_hoax.csv"
)

print("Facts :", len(facts))
print("Hoax  :", len(hoax))

# =====================================================
# BALANCING
# =====================================================

facts = facts.sample(
    n=len(hoax),
    random_state=42
)

print("\nBalanced Facts :", len(facts))

# =====================================================
# MERGE
# =====================================================

dataset = pd.concat(
    [facts, hoax],
    ignore_index=True
)

# =====================================================
# SHUFFLE
# =====================================================

dataset = shuffle(
    dataset,
    random_state=42
)

dataset = dataset.reset_index(
    drop=True
)

# =====================================================
# KEEP COLUMN
# =====================================================

# Hoax dataset biasanya punya kolom narrative
# Facts dataset punya kolom text

if "narrative" in dataset.columns:

    dataset["text"] = dataset["text"].fillna(
        dataset["narrative"]
    )

dataset = dataset[
    ["text", "label"]
]

# =====================================================
# REMOVE NULL
# =====================================================

dataset = dataset.dropna()

# =====================================================
# REMOVE DUPLICATE
# =====================================================

before = len(dataset)

dataset = dataset.drop_duplicates(
    subset=["text"]
)

after = len(dataset)

# =====================================================
# SAVE
# =====================================================

dataset.to_csv(
    "data/processed/political_dataset_final.csv",
    index=False
)

# =====================================================
# REPORT
# =====================================================

print("\n===== FINAL DATASET =====")

print(
    "Total Data:",
    len(dataset)
)

print(
    "Duplicates Removed:",
    before - after
)

print("\nLabel Distribution:")

print(
    dataset["label"].value_counts()
)

print("\nSaved:")
print(
    "data/processed/political_dataset_final.csv"
)