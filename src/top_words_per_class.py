# src/top_words_per_class.py

import pandas as pd

from sklearn.feature_extraction.text import CountVectorizer

print("Loading dataset...")

df = pd.read_csv(
    "data/processed/political_dataset_final.csv"
)

# ============================
# HOAX
# ============================

hoax_text = " ".join(
    df[df["label"] == 1]["text"]
    .astype(str)
)

vectorizer = CountVectorizer(
    max_features=100
)

X = vectorizer.fit_transform(
    [hoax_text]
)

freq = X.toarray()[0]

words = vectorizer.get_feature_names_out()

hoax_df = pd.DataFrame({
    "word": words,
    "freq": freq
})

hoax_df = hoax_df.sort_values(
    "freq",
    ascending=False
)

print("\n===== TOP 50 HOAX WORDS =====\n")

print(
    hoax_df.head(50)
)

# ============================
# FACT
# ============================

fact_text = " ".join(
    df[df["label"] == 0]["text"]
    .astype(str)
)

vectorizer = CountVectorizer(
    max_features=100
)

X = vectorizer.fit_transform(
    [fact_text]
)

freq = X.toarray()[0]

words = vectorizer.get_feature_names_out()

fact_df = pd.DataFrame({
    "word": words,
    "freq": freq
})

fact_df = fact_df.sort_values(
    "freq",
    ascending=False
)

print("\n===== TOP 50 FACT WORDS =====\n")

print(
    fact_df.head(50)
)