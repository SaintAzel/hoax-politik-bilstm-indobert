# src/debug_lstm_speed.py

import numpy as np
import time

from tensorflow.keras import Sequential
from tensorflow.keras import Input

from tensorflow.keras.layers import (
    Embedding,
    LSTM,
    Dense
)

X = np.random.randint(
    0,
    10000,
    (1000, 100)
)

y = np.random.randint(
    0,
    2,
    1000
)

model = Sequential([
    Input(shape=(100,)),
    Embedding(10000, 64),
    LSTM(64),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

start = time.time()

model.fit(
    X,
    y,
    epochs=1,
    batch_size=64,
    verbose=1
)

end = time.time()

print("\nTraining Time:")
print(end - start)