import pandas as pd

print("Loading dataset...")

train_df = pd.read_csv(
    "data/processed/train.csv"
)

test_df = pd.read_csv(
    "data/processed/test.csv"
)

train_text = set(
    train_df["text"].astype(str)
)

test_text = set(
    test_df["text"].astype(str)
)

duplicates = train_text.intersection(
    test_text
)

print("\n===== LEAKAGE CHECK =====")
print(
    "Duplicate Train-Test:",
    len(duplicates)
)

if len(duplicates) > 0:

    print("\nSample Duplicate:\n")

    for i, text in enumerate(
        list(duplicates)[:5]
    ):

        print("=" * 80)
        print(text[:500])

else:

    print(
        "\nNo Train-Test Leakage Found ✓"
    )