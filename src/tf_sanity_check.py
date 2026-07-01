# src/tf_sanity_check.py

import numpy as np
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense

X = np.random.rand(1000, 10)
y = np.random.randint(0, 2, 1000)

model = Sequential([
    Dense(16, activation="relu", input_shape=(10,)),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("Mulai training...")

model.fit(
    X,
    y,
    epochs=1,
    batch_size=32,
    verbose=1
)

print("Selesai.")