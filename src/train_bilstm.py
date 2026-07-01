import pandas as pd
import numpy as np
import random
import pickle
import time
import tensorflow as tf

from tensorflow.keras import Sequential
from tensorflow.keras import Input

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from tensorflow.keras.layers import (
    Embedding,
    Bidirectional,
    LSTM,
    Dense,
    Dropout
)

from tensorflow.keras.callbacks import (
    EarlyStopping
)

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# =====================================================
# RANDOM SEED
# =====================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# =====================================================
# LOAD DATA
# =====================================================

print("Loading dataset...")

train_df = pd.read_csv(
    "data/processed/train_bilstm.csv"
)

test_df = pd.read_csv(
    "data/processed/test_bilstm.csv"
)

print("Train Shape :", train_df.shape)
print("Test Shape  :", test_df.shape)

# =====================================================
# FEATURE & LABEL
# =====================================================

X_train = train_df["clean_text"].astype(str)
X_test = test_df["clean_text"].astype(str)

y_train = train_df["label"]
y_test = test_df["label"]

# =====================================================
# TOKENIZER
# =====================================================

MAX_WORDS = 20000
MAX_LEN = 200

print("\nTokenizing text...")

tokenizer = Tokenizer(
    num_words=MAX_WORDS,
    oov_token="<OOV>"
)

tokenizer.fit_on_texts(X_train)

X_train_seq = tokenizer.texts_to_sequences(
    X_train
)

X_test_seq = tokenizer.texts_to_sequences(
    X_test
)

# =====================================================
# PADDING
# =====================================================

print("Padding sequences...")

X_train_pad = pad_sequences(
    X_train_seq,
    maxlen=MAX_LEN,
    padding="post",
    truncating="post"
)

X_test_pad = pad_sequences(
    X_test_seq,
    maxlen=MAX_LEN,
    padding="post",
    truncating="post"
)

print("Train Tensor:", X_train_pad.shape)
print("Test Tensor :", X_test_pad.shape)

# =====================================================
# VALIDATION SPLIT
# =====================================================

X_train_pad, X_val_pad, y_train, y_val = train_test_split(
    X_train_pad,
    y_train,
    test_size=0.1,
    stratify=y_train,
    random_state=SEED
)

print("\nTraining Set :", X_train_pad.shape)
print("Validation Set :", X_val_pad.shape)

# =====================================================
# MODEL
# =====================================================

print("\nBuilding BiLSTM Model...")

model = Sequential([

    Input(shape=(MAX_LEN,)),

    Embedding(
        input_dim=MAX_WORDS,
        output_dim=128,
        mask_zero=True
    ),

    Bidirectional(
        LSTM(
            64,
            dropout=0.2,
            recurrent_dropout=0.2
        )
    ),

    Dropout(
        0.5
    ),

    Dense(
        64,
        activation="relu"
    ),

    Dense(
        1,
        activation="sigmoid"
    )

])

# =====================================================
# COMPILE
# =====================================================

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\nModel Summary")
model.summary()

# =====================================================
# CALLBACK
# =====================================================

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True,
    verbose=1
)

# =====================================================
# TRAINING
# =====================================================

print("\nStarting Training...")

start_time = time.time()

history = model.fit(
    X_train_pad,
    y_train,
    validation_data=(
        X_val_pad,
        y_val
    ),
    epochs=20,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)

end_time = time.time()

training_time = end_time - start_time

print("\nTraining Finished!")
print(
    f"Training Time: {training_time:.2f} seconds"
)

# =====================================================
# SAVE HISTORY
# =====================================================

history_df = pd.DataFrame(
    history.history
)

history_df.to_csv(
    "results/bilstm_history.csv",
    index=False
)

# =====================================================
# PREDICTION
# =====================================================

print("\nEvaluating Model...")

y_pred_prob = model.predict(
    X_test_pad
)

y_pred = (
    y_pred_prob > 0.5
).astype(int).flatten()

# =====================================================
# METRICS
# =====================================================

acc = accuracy_score(
    y_test,
    y_pred
)

prec = precision_score(
    y_test,
    y_pred
)

rec = recall_score(
    y_test,
    y_pred
)

f1 = f1_score(
    y_test,
    y_pred
)

auc = roc_auc_score(
    y_test,
    y_pred_prob
)

print("\n==============================")
print("BILSTM RESULT")
print("==============================")

print(f"Accuracy  : {acc:.4f}")
print(f"Precision : {prec:.4f}")
print(f"Recall    : {rec:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"AUC Score : {auc:.4f}")

# =====================================================
# SAVE METRICS
# =====================================================

metrics_df = pd.DataFrame({

    "Accuracy": [acc],
    "Precision": [prec],
    "Recall": [rec],
    "F1 Score": [f1],
    "AUC": [auc],
    "Training Time (s)": [training_time]

})

metrics_df.to_csv(
    "results/bilstm_metrics.csv",
    index=False
)

# =====================================================
# CONFUSION MATRIX
# =====================================================

cm = confusion_matrix(
    y_test,
    y_pred
)

print("\n==============================")
print("CONFUSION MATRIX")
print("==============================")

print(cm)

cm_df = pd.DataFrame(
    cm,
    columns=[
        "Pred_Fakta",
        "Pred_Hoaks"
    ],
    index=[
        "Actual_Fakta",
        "Actual_Hoaks"
    ]
)

cm_df.to_csv(
    "results/bilstm_confusion_matrix.csv"
)

# =====================================================
# CLASSIFICATION REPORT
# =====================================================

print("\n==============================")
print("CLASSIFICATION REPORT")
print("==============================")

report = classification_report(
    y_test,
    y_pred
)

print(report)

with open(
    "results/bilstm_classification_report.txt",
    "w"
) as f:
    f.write(report)

# =====================================================
# SAVE MODEL
# =====================================================

model.save(
    "models/bilstm_model.keras"
)

# =====================================================
# SAVE TOKENIZER
# =====================================================

with open(
    "models/tokenizer.pkl",
    "wb"
) as f:
    pickle.dump(
        tokenizer,
        f
    )

# =====================================================
# FINISHED
# =====================================================

print("\n==============================")
print("FILES SAVED")
print("==============================")

print("✓ models/bilstm_model.keras")
print("✓ models/tokenizer.pkl")
print("✓ results/bilstm_history.csv")
print("✓ results/bilstm_metrics.csv")
print("✓ results/bilstm_confusion_matrix.csv")
print("✓ results/bilstm_classification_report.txt")