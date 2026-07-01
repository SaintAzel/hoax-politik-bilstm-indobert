import pandas as pd

train = pd.read_csv(
    "data/processed/train.csv"
)

test = pd.read_csv(
    "data/processed/test.csv"
)

for name, df in [
    ("TRAIN", train),
    ("TEST", test)
]:

    print("\n" + "="*40)
    print(name)
    print("="*40)

    for label in [0, 1]:

        subset = df[
            df["label"] == label
        ]

        lengths = subset["text"].astype(str).str.split().str.len()

        print(
            f"\nLabel {label}"
        )

        print(
            f"Avg   : {lengths.mean():.2f}"
        )

        print(
            f"Median: {lengths.median():.2f}"
        )

        print(
            f"Max   : {lengths.max()}"
        )