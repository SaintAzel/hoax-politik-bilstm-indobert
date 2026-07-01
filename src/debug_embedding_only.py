import pandas as pd

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from tensorflow.keras import Sequential
from tensorflow.keras import Input

from tensorflow.keras.layers import (
    Embedding,
    GlobalAveragePooling1D,
    Dense
)

df = pd.read_csv(
    "data/processed/train_bilstm.csv"
).head(100)

X = df["clean_text"].astype(str)
y = df["label"]

tokenizer = Tokenizer(
    num_words=10000,
    oov_token="<OOV>"
)

tokenizer.fit_on_texts(X)

X_seq = tokenizer.texts_to_sequences(X)

X_pad = pad_sequences(
    X_seq,
    maxlen=100,
    padding="post",
    truncating="post"
)

model = Sequential([
    Input(shape=(100,)),
    Embedding(10000, 32),
    GlobalAveragePooling1D(),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("Starting Training...")

model.fit(
    X_pad,
    y,
    epochs=1,
    batch_size=16,
    verbose=1
)

print("Finished")