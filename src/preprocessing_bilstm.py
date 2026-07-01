import pandas as pd
import re
import string

from tqdm import tqdm

import nltk
from nltk.corpus import stopwords

from Sastrawi.Stemmer.StemmerFactory import (
    StemmerFactory
)

# =====================================================
# NLTK
# =====================================================

nltk.download("stopwords")

# =====================================================
# LOAD DATA
# =====================================================

print("Loading dataset...")

train_df = pd.read_csv(
    "data/processed/train.csv"
)

test_df = pd.read_csv(
    "data/processed/test.csv"
)

print(
    "Train Shape :",
    train_df.shape
)

print(
    "Test Shape  :",
    test_df.shape
)

# =====================================================
# STOPWORDS
# =====================================================

stop_words = set(
    stopwords.words("indonesian")
)

# =====================================================
# STEMMER
# =====================================================

factory = StemmerFactory()

stemmer = factory.create_stemmer()

# =====================================================
# LEAKAGE WORDS
# =====================================================

LEAKAGE_WORDS = {

    "hoaks",
    "hoax",

    "faktanya",
    "fakta",

    "penjelasan",
    "referensi",

    "hasil",
    "periksa",

    "thumbnail",

    "artikel",

    "misinformasi",
    "disinformasi",

    "konten",

    "menyesatkan",

    "manipulasi",

    "turnbackhoax",

    "cek"
}

# =====================================================
# CLEANING FUNCTION
# =====================================================

def clean_text(text):

    text = str(text)

    # lowercase
    text = text.lower()

    # remove url
    text = re.sub(
        r"http\S+|www\S+",
        " ",
        text
    )

    # remove number
    text = re.sub(
        r"\d+",
        " ",
        text
    )

    # remove punctuation
    text = text.translate(

        str.maketrans(
            "",
            "",
            string.punctuation
        )

    )

    # remove extra spaces
    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    # tokenize
    tokens = text.split()

    # stopword
    tokens = [

        word

        for word in tokens

        if word not in stop_words

    ]

    # leakage words
    tokens = [

        word

        for word in tokens

        if word not in LEAKAGE_WORDS

    ]

    # stemming
    tokens = [

        stemmer.stem(word)

        for word in tokens

    ]

    return " ".join(tokens)

# =====================================================
# PROCESS TRAIN
# =====================================================

tqdm.pandas()

print("\nProcessing Train...")

train_df["clean_text"] = (

    train_df["text"]
    .astype(str)
    .progress_apply(clean_text)

)

# =====================================================
# PROCESS TEST
# =====================================================

print("\nProcessing Test...")

test_df["clean_text"] = (

    test_df["text"]
    .astype(str)
    .progress_apply(clean_text)

)

# =====================================================
# SAVE
# =====================================================

train_df.to_csv(
    "data/processed/train_bilstm.csv",
    index=False
)

test_df.to_csv(
    "data/processed/test_bilstm.csv",
    index=False
)

# =====================================================
# REPORT
# =====================================================

print("\n===== FINISHED =====")

print(
    "Train:",
    train_df.shape
)

print(
    "Test :",
    test_df.shape
)

print("\nSaved:")

print(
    "data/processed/train_bilstm.csv"
)

print(
    "data/processed/test_bilstm.csv"
)

print("\nSample:\n")

print(
    train_df["clean_text"].iloc[0][:500]
)