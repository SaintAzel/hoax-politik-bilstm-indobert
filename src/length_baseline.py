import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("Loading dataset...")

train_df = pd.read_csv(
    "data/processed/train.csv"
)

test_df = pd.read_csv(
    "data/processed/test.csv"
)

# ====================================
# WORD COUNT
# ====================================

train_df["length"] = train_df["text"].apply(
    lambda x: len(str(x).split())
)

test_df["length"] = test_df["text"].apply(
    lambda x: len(str(x).split())
)

# ====================================
# FIND THRESHOLD
# ====================================

best_acc = 0
best_threshold = 0

for threshold in range(10, 500):

    pred = (
        train_df["length"] > threshold
    ).astype(int)

    pred = 1 - pred

    acc = accuracy_score(
        train_df["label"],
        pred
    )

    if acc > best_acc:

        best_acc = acc

        best_threshold = threshold

print("\nBest Threshold :", best_threshold)
print("Train Accuracy :", best_acc)

# ====================================
# TEST
# ====================================

test_pred = (
    test_df["length"] > best_threshold
).astype(int)

test_pred = 1 - test_pred

acc = accuracy_score(
    test_df["label"],
    test_pred
)

print("\n====================")
print("TEST RESULT")
print("====================")

print("Accuracy :", acc)

print("\nConfusion Matrix")
print(
    confusion_matrix(
        test_df["label"],
        test_pred
    )
)

print("\nClassification Report")

print(
    classification_report(
        test_df["label"],
        test_pred
    )
)