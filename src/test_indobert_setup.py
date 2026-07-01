from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

import torch

MODEL = "indobenchmark/indobert-base-p1"

print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL
)

print("Loading model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL,
    num_labels=2
)

texts = [

    "Jokowi menghadiri acara politik nasional",

    "Anies Baswedan menjadi calon presiden"

]

inputs = tokenizer(
    texts,
    padding=True,
    truncation=True,
    max_length=256,
    return_tensors="pt"
)

with torch.no_grad():

    outputs = model(
        **inputs
    )

print()

print("Logits shape:")
print(outputs.logits.shape)

print()

print("SUCCESS")