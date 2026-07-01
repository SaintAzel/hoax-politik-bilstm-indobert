import pandas as pd

from transformers import AutoTokenizer

# =====================================================
# LOAD DATASET
# =====================================================

print("Loading dataset...")

df = pd.read_csv(
    "data/processed/political_dataset_clean.csv"
)

print("Shape :", df.shape)

# =====================================================
# LOAD TOKENIZER
# =====================================================

print("\nLoading IndoBERT tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    "indobenchmark/indobert-base-p1"
)

MAX_LEN = 256

# =====================================================
# TOKEN LENGTH
# =====================================================

print("\nCalculating token lengths...")

token_lengths = []

for text in df["text"].astype(str):

    length = len(
        tokenizer.encode(
            text,
            add_special_tokens=True
        )
    )

    token_lengths.append(length)

df["token_length"] = token_lengths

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
# REPORT FUNCTION
# =====================================================

def report(name, data):

    total = len(data)

    truncated = (
        data["token_length"] > MAX_LEN
    ).sum()

    print("\n==============================")
    print(name)
    print("==============================")

    print("Total Data :", total)

    print(
        "Average Token Length :",
        round(data["token_length"].mean(), 2)
    )

    print(
        "Median Token Length :",
        round(data["token_length"].median(), 2)
    )

    print(
        "Max Token Length :",
        data["token_length"].max()
    )

    print(
        "Truncated (>256) :",
        truncated
    )

    print(
        "Truncated Percent :",
        round(
            truncated / total * 100,
            2
        ),
        "%"
    )

# =====================================================
# SHOW REPORT
# =====================================================

report(
    "FACT",
    fact
)

report(
    "HOAX",
    hoax
)

# =====================================================
# SAVE
# =====================================================

df[
    [
        "label",
        "token_length"
    ]
].to_csv(
    "results/indobert_length_analysis.csv",
    index=False
)

print("\nSaved:")
print(
    "results/indobert_length_analysis.csv"
)