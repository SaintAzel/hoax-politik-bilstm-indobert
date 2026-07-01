import time
import pandas as pd

from tensorflow.keras import Sequential
from tensorflow.keras import Input

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from tensorflow.keras.layers import (
    Embedding,
    Bidirectional,
    LSTM,
    Dense
)

print("Loading dataset...")

train_df = pd.read_csv(
    "data/processed/train_bilstm.csv"
)

X = train_df["clean_text"].astype(str)
y = train_df["label"]

print("Jumlah Data:", len(X))

MAX_WORDS = 10000
MAX_LEN = 200

tokenizer = Tokenizer(
    num_words=MAX_WORDS,
    oov_token="<OOV>"
)

tokenizer.fit_on_texts(X)

X_seq = tokenizer.texts_to_sequences(X)

X_pad = pad_sequences(
    X_seq,
    maxlen=MAX_LEN,
    padding="post",
    truncating="post"
)

print("Shape:", X_pad.shape)

model = Sequential([
    Input(shape=(MAX_LEN,)),
    Embedding(MAX_WORDS, 128),
    Bidirectional(LSTM(64)),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\nStarting Training Full Dataset...")

start = time.time()

model.fit(
    X_pad,
    y,
    epochs=1,
    batch_size=32,
    verbose=1
)

end = time.time()

print("\nFinished")
print("Training Time:", round(end-start, 2), "seconds")