import pandas as pd
from collections import Counter

train_df = pd.read_csv(
    "data/processed/train_bilstm.csv"
)

fakta = train_df[
    train_df["label"] == 0
]

hoaks = train_df[
    train_df["label"] == 1
]

fakta_counter = Counter(
    " ".join(
        fakta["clean_text"].astype(str)
    ).split()
)

hoaks_counter = Counter(
    " ".join(
        hoaks["clean_text"].astype(str)
    ).split()
)

all_words = set(
    fakta_counter.keys()
).union(
    hoaks_counter.keys()
)

rows = []

for word in all_words:

    f = fakta_counter[word]
    h = hoaks_counter[word]

    if (f + h) < 20:
        continue

    ratio = (h + 1) / (f + 1)

    rows.append([
        word,
        f,
        h,
        ratio
    ])

result = pd.DataFrame(
    rows,
    columns=[
        "word",
        "fakta_count",
        "hoaks_count",
        "ratio"
    ]
)

result = result.sort_values(
    by="ratio",
    ascending=False
)

print(
    result.head(50)
)