import pandas as pd
from sklearn.utils import shuffle

# =====================================================
# LOAD RAW
# =====================================================

cnn = pd.read_excel("data/raw/dataset_cnn_10k.xlsx")
kompas = pd.read_excel("data/raw/dataset_kompas_4k.xlsx")
tempo = pd.read_excel("data/raw/dataset_tempo_6k.xlsx")

# =====================================================
# LOAD CLEANED TURNBACK
# =====================================================

turnback = pd.read_excel(
    "data/cleaned/dataset_turnbackhoax_10k_cleaned.xlsx"
)

# =====================================================
# FILTER POLITIK FAKTA
# =====================================================

political_keywords = [
    "politik",
    "pemilu",
    "pilpres",
    "pilkada",
    "capres",
    "cawapres",
    "partai",
    "dpr",
    "kpu",
    "bawaslu"
]

def filter_political(df):

    mask = df["Tags"].fillna("").str.lower().apply(
        lambda x: any(
            keyword in x
            for keyword in political_keywords
        )
    )

    return df[mask].copy()

cnn_pol = filter_political(cnn)
kompas_pol = filter_political(kompas)
tempo_pol = filter_political(tempo)

# =====================================================
# GABUNG FAKTA
# =====================================================

fakta = pd.concat(
    [cnn_pol, kompas_pol, tempo_pol],
    ignore_index=True
)

fakta["label"] = 0

# =====================================================
# HOAKS POLITIK
# =====================================================

hoaks = turnback[
    turnback["politik"] == 1
].copy()

hoaks["label"] = 1

# =====================================================
# AMBIL KOLOM YANG DIPAKAI
# =====================================================

fakta = fakta[
    ["Title", "FullText", "label"]
]

hoaks = hoaks[
    ["Title", "FullText", "label"]
]

# =====================================================
# BALANCING
# =====================================================

fakta = fakta.sample(
    n=len(hoaks),
    random_state=42
)

# =====================================================
# GABUNG
# =====================================================

dataset = pd.concat(
    [fakta, hoaks],
    ignore_index=True
)

dataset = shuffle(
    dataset,
    random_state=42
)

# =====================================================
# BUAT FITUR TEKS
# =====================================================

dataset["text"] = (
    dataset["Title"].fillna("")
    + " "
    + dataset["FullText"].fillna("")
)

# =====================================================
# SIMPAN
# =====================================================

dataset.to_csv(
    "data/processed/political_hoax_dataset.csv",
    index=False
)

print("\nDataset berhasil dibuat!")
print(dataset.shape)

print("\nDistribusi Label")
print(dataset["label"].value_counts())