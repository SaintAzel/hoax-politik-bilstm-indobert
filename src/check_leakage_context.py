import pandas as pd

train_df = pd.read_csv(
    "data/processed/train_bilstm.csv"
)

keywords = [
    "hasil",
    "periksa",
    "cek"
]

for keyword in keywords:

    print("\n" + "=" * 80)
    print("KEYWORD:", keyword)
    print("=" * 80)

    samples = train_df[
        train_df["clean_text"]
        .str.contains(keyword, na=False)
    ]["clean_text"].head(10)

    for text in samples:
        print("\n", text[:300])