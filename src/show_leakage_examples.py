import pandas as pd

# =====================================================
# LOAD DATA
# =====================================================

print("Loading dataset...")

df = pd.read_csv(
    "data/processed/train_bilstm.csv"
)

print("Shape :", df.shape)

# =====================================================
# KEYWORDS TO CHECK
# =====================================================

keywords = [
    "hasil",
    "periksa",
    "cek",
    "referensi",
    "fakta",
    "hoax",
    "hoaks",
    "penjelasan",
    "konten",
    "manipulasi"
]

# =====================================================
# SHOW EXAMPLES
# =====================================================

for keyword in keywords:

    print("\n" + "=" * 80)
    print(f"KEYWORD: {keyword}")
    print("=" * 80)

    subset = df[
        df["clean_text"]
        .str.contains(
            keyword,
            case=False,
            na=False
        )
    ]

    print(
        f"Found: {len(subset)}"
    )

    if len(subset) == 0:
        continue

    examples = subset.head(10)

    for i, row in enumerate(
        examples.itertuples(),
        start=1
    ):

        print("\n" + "-" * 50)

        print(
            f"Example {i}"
        )

        print(
            f"Label : {row.label}"
        )

        print(
            row.clean_text[:600]
        )