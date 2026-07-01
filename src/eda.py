import pandas as pd

df = pd.read_csv(
    "data/processed/political_hoax_dataset.csv"
)

print("=" * 50)
print("DATASET INFO")
print("=" * 50)

print(df.info())

print("\n")

print("=" * 50)
print("SHAPE")
print("=" * 50)

print(df.shape)

print("\n")

print("=" * 50)
print("LABEL DISTRIBUTION")
print("=" * 50)

print(df["label"].value_counts())

print("\n")

print("=" * 50)
print("MISSING VALUES")
print("=" * 50)

print(df.isnull().sum())

print("\n")

print("=" * 50)
print("SAMPLE DATA")
print("=" * 50)

print(df.head())

df["text_length"] = df["text"].astype(str).apply(len)

print("\n")
print("=" * 50)
print("TEXT LENGTH")
print("=" * 50)

print(df["text_length"].describe())