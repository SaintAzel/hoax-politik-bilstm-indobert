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

# ==================================================
# LOAD DATA
# ==================================================

print("Loading dataset...")

train_df = pd.read_csv(
    "data/processed/train_bilstm.csv"
)

X = train_df["clean_text"].astype(str)
y = train_df["label"]

print(f"Jumlah data: {len(X)}")

# ==================================================
# TOKENIZER
# ==================================================

print("\nTokenizing...")

tokenizer = Tokenizer(
    num_words=10000,
    oov_token="<OOV>"
)

tokenizer.fit_on_texts(X)

X_seq = tokenizer.texts_to_sequences(X)

# ==================================================
# PADDING
# ==================================================

print("Padding sequences...")

X_pad = pad_sequences(
    X_seq,
    maxlen=100,
    padding="post",
    truncating="post"
)

print("Shape:", X_pad.shape)

# ==================================================
# MODEL
# ==================================================

print("\nBuilding model...")

model = Sequential([
    Input(shape=(100,)),

    Embedding(
        input_dim=10000,
        output_dim=64
    ),

    Bidirectional(
        LSTM(32)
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

print("\nModel Summary:")
model.summary()

# ==================================================
# TRAIN 1 EPOCH
# ==================================================

print("\nStarting training...\n")

start_time = time.time()

history = model.fit(
    X_pad,
    y,
    epochs=1,
    batch_size=64,
    verbose=1
)

end_time = time.time()

print("\nTraining Finished!")

print(
    f"\nTotal Training Time: {end_time - start_time:.2f} seconds"
)