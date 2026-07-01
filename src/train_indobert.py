import os
import time
import random
import pickle
import numpy as np
import pandas as pd
import torch

from datasets import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

# =====================================================
# SEED
# =====================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# =====================================================
# DEVICE
# =====================================================

if torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

print("Torch :", torch.__version__)
print("Device :", device)

# =====================================================
# LOAD DATA
# =====================================================

print("\nLoading dataset...")

train_df = pd.read_csv(
    "data/processed/train.csv"
)

test_df = pd.read_csv(
    "data/processed/test.csv"
)

print("Train :", train_df.shape)
print("Test  :", test_df.shape)

# =====================================================
# DATASET
# =====================================================

train_dataset = Dataset.from_pandas(
    train_df
)

test_dataset = Dataset.from_pandas(
    test_df
)

# =====================================================
# TOKENIZER
# =====================================================

MODEL_NAME = "indobenchmark/indobert-base-p1"

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

MAX_LEN = 256

# =====================================================
# TOKENIZATION
# =====================================================

def tokenize(batch):

    return tokenizer(

        batch["text"],

        truncation=True,

        padding="max_length",

        max_length=MAX_LEN

    )

print("\nTokenizing train...")

train_dataset = train_dataset.map(
    tokenize,
    batched=True
)

print("Tokenizing test...")

test_dataset = test_dataset.map(
    tokenize,
    batched=True
)

# =====================================================
# LABEL FORMAT
# =====================================================

train_dataset = train_dataset.rename_column(
    "label",
    "labels"
)

test_dataset = test_dataset.rename_column(
    "label",
    "labels"
)

columns = [
    "input_ids",
    "attention_mask",
    "labels"
]

train_dataset.set_format(
    type="torch",
    columns=columns
)

test_dataset.set_format(
    type="torch",
    columns=columns
)

# =====================================================
# MODEL
# =====================================================

print("\nLoading IndoBERT model...")

model = AutoModelForSequenceClassification.from_pretrained(

    MODEL_NAME,

    num_labels=2

)

# =====================================================
# METRICS
# =====================================================

def compute_metrics(eval_pred):

    logits, labels = eval_pred

    preds = np.argmax(
        logits,
        axis=1
    )

    acc = accuracy_score(
        labels,
        preds
    )

    precision = precision_score(
        labels,
        preds
    )

    recall = recall_score(
        labels,
        preds
    )

    f1 = f1_score(
        labels,
        preds
    )

    return {

        "accuracy": acc,

        "precision": precision,

        "recall": recall,

        "f1": f1
    }

# =====================================================
# TRAINING ARGUMENTS
# =====================================================

training_args = TrainingArguments(

    output_dir="models/indobert_output",

    do_train=True,

    do_eval=True,

    num_train_epochs=3,

    per_device_train_batch_size=8,

    per_device_eval_batch_size=8,

    learning_rate=2e-5,

    weight_decay=0.01,

    eval_strategy="epoch",

    save_strategy="epoch",

    load_best_model_at_end=True,

    metric_for_best_model="f1",

    logging_steps=50,

    report_to="none",

    seed=SEED
)

# =====================================================
# TRAINER
# =====================================================

trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=train_dataset,

    eval_dataset=test_dataset,

    compute_metrics=compute_metrics
)

# =====================================================
# TRAINING
# =====================================================

print("\nStarting IndoBERT Training...")

start_time = time.time()

trainer.train()

training_time = (
    time.time() - start_time
)

print(
    f"\nTraining Time: {training_time:.2f} sec"
)

# =====================================================
# PREDICTION
# =====================================================

print("\nEvaluating...")

pred_output = trainer.predict(
    test_dataset
)

logits = pred_output.predictions

y_pred = np.argmax(
    logits,
    axis=1
)

y_true = test_df["label"].values

y_prob = torch.softmax(
    torch.tensor(logits),
    dim=1
).numpy()[:,1]

# =====================================================
# METRICS
# =====================================================

acc = accuracy_score(
    y_true,
    y_pred
)

prec = precision_score(
    y_true,
    y_pred
)

rec = recall_score(
    y_true,
    y_pred
)

f1 = f1_score(
    y_true,
    y_pred
)

auc = roc_auc_score(
    y_true,
    y_prob
)

print("\n==========================")
print("INDOBERT RESULT")
print("==========================")

print(f"Accuracy  : {acc:.4f}")
print(f"Precision : {prec:.4f}")
print(f"Recall    : {rec:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"AUC Score : {auc:.4f}")

# =====================================================
# SAVE METRICS
# =====================================================

metrics_df = pd.DataFrame({

    "Accuracy":[acc],

    "Precision":[prec],

    "Recall":[rec],

    "F1":[f1],

    "AUC":[auc],

    "Training_Time":[training_time]
})

metrics_df.to_csv(

    "results/indobert_metrics.csv",

    index=False
)

# =====================================================
# CONFUSION MATRIX
# =====================================================

cm = confusion_matrix(
    y_true,
    y_pred
)

print("\nConfusion Matrix")
print(cm)

pd.DataFrame(cm).to_csv(

    "results/indobert_confusion_matrix.csv",

    index=False
)

# =====================================================
# CLASSIFICATION REPORT
# =====================================================

report = classification_report(

    y_true,

    y_pred
)

print("\n")
print(report)

with open(

    "results/indobert_classification_report.txt",

    "w"

) as f:

    f.write(report)

# =====================================================
# SAVE MODEL
# =====================================================

trainer.save_model(
    "models/indobert_model"
)

tokenizer.save_pretrained(
    "models/indobert_model"
)

print("\n==========================")
print("FILES SAVED")
print("==========================")

print("✓ models/indobert_model/")
print("✓ results/indobert_metrics.csv")
print("✓ results/indobert_confusion_matrix.csv")
print("✓ results/indobert_classification_report.txt")