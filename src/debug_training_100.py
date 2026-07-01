import time
import pandas as pd

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from tensorflow.keras import Sequential
from tensorflow.keras import Input

from tensorflow.keras.layers import (
    Embedding,
    Bidirectional,
    LSTM,
    Dense
)

print("Loading dataset...")

df = pd.read_csv(
    "data/processed/train_bilstm.csv"
)

# HANYA 100 DATA
df = df.head(100)

X = df["clean_text"].astype(str)
y = df["label"]

print("Jumlah Data:", len(df))

# ==========================================
# TOKENIZER
# ==========================================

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

print("Shape:", X_pad.shape)

# ==========================================
# MODEL
# ==========================================

model = Sequential([
    Input(shape=(100,)),

    Embedding(
        input_dim=10000,
        output_dim=32
    ),

    Bidirectional(
        LSTM(16)
    ),

    Dense(
        1,
        activation="sigmoid"
    )
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\nModel Ready")

# ==========================================
# TRAIN
# ==========================================

print("\nStarting Training...")

start = time.time()

history = model.fit(
    X_pad,
    y,
    epochs=1,
    batch_size=16,
    verbose=1
)

end = time.time()

print("\nFinished")

print(
    f"\nTraining Time: {end-start:.2f} seconds"
)