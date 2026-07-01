import pandas as pd

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

print("Loading dataset...")

df = pd.read_csv(
    "data/processed/train_bilstm.csv"
)

X = df["clean_text"].astype(str)
y = df["label"]

print("Dataset Loaded")

tokenizer = Tokenizer(
    num_words=10000,
    oov_token="<OOV>"
)

print("Fitting tokenizer...")
tokenizer.fit_on_texts(X)

print("Converting to sequence...")
X_seq = tokenizer.texts_to_sequences(X)

print("Padding...")
X_pad = pad_sequences(
    X_seq,
    maxlen=100,
    padding="post",
    truncating="post"
)

print("\n===== INFO =====")

print("X_pad Type:")
print(type(X_pad))

print("\nX_pad Dtype:")
print(X_pad.dtype)

print("\nX_pad Shape:")
print(X_pad.shape)

print("\nMin Value:")
print(X_pad.min())

print("\nMax Value:")
print(X_pad.max())

print("\ny Type:")
print(type(y))

print("\ny Dtype:")
print(y.dtype)

print("\nSample X:")
print(X_pad[:2])

print("\nSample y:")
print(y.head())