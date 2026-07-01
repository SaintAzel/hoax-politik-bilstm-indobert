import pandas as pd

# =====================================================
# LOAD DATA
# =====================================================

print("Loading News Dataset...")

cnn = pd.read_excel(
    "data/raw/dataset_cnn_10k.xlsx"
)

kompas = pd.read_excel(
    "data/raw/dataset_kompas_4k.xlsx"
)

tempo = pd.read_excel(
    "data/raw/dataset_tempo_6k.xlsx"
)

print("CNN    :", cnn.shape)
print("Kompas :", kompas.shape)
print("Tempo  :", tempo.shape)

# =====================================================
# POLITICAL KEYWORDS
# =====================================================

political_keywords = [

    "politik",
    "pemilu",
    "pilpres",
    "pilkada",

    "presiden",
    "wakil presiden",

    "jokowi",
    "prabowo",
    "anies",
    "ganjar",
    "gibran",

    "megawati",
    "puan",
    "ahy",
    "sby",

    "partai",
    "demokrat",
    "pdip",
    "golkar",
    "nasdem",
    "gerindra",
    "pks",
    "pkb",
    "ppp",
    "pan",

    "dpr",
    "dprd",
    "mpr",

    "kpu",
    "bawaslu",

    "caleg",
    "capres",
    "cawapres",

    "menteri",
    "kabinet",

    "kampanye",
    "koalisi",

    "pemungutan suara"
]

# =====================================================
# FILTER FUNCTION
# =====================================================

def filter_political(df):

    tags = df["Tags"].fillna("").astype(str).str.lower()

    mask = tags.apply(

        lambda x: any(
            keyword in x
            for keyword in political_keywords
        )

    )

    return df[mask].copy()

# =====================================================
# FILTER
# =====================================================

print("\nFiltering Political News...")

cnn_pol = filter_political(cnn)
kompas_pol = filter_political(kompas)
tempo_pol = filter_political(tempo)

print("CNN Political    :", len(cnn_pol))
print("Kompas Political :", len(kompas_pol))
print("Tempo Political  :", len(tempo_pol))

# =====================================================
# MERGE
# =====================================================

facts = pd.concat(

    [
        cnn_pol,
        kompas_pol,
        tempo_pol
    ],

    ignore_index=True

)

# =====================================================
# REMOVE DUPLICATE
# =====================================================

before = len(facts)

facts = facts.drop_duplicates(
    subset=["Title"]
)

after = len(facts)

# =====================================================
# LABEL
# =====================================================

facts["label"] = 0

# =====================================================
# TEXT FEATURE
# =====================================================

facts["text"] = (

    facts["Title"].fillna("")
    + " "
    + facts["FullText"].fillna("")

)

# =====================================================
# KEEP COLUMN
# =====================================================

facts = facts[
    [
        "Title",
        "FullText",
        "text",
        "label"
    ]
]

# =====================================================
# SAVE
# =====================================================

facts.to_csv(
    "data/processed/political_facts.csv",
    index=False
)

# =====================================================
# REPORT
# =====================================================

print("\n===== RESULT =====")

print("Political News :", len(facts))
print("Duplicates Removed :", before - after)

print("\nSaved:")
print("data/processed/political_facts.csv")

print("\n===== SAMPLE =====")

for i in range(
    min(5, len(facts))
):

    print("\n" + "=" * 80)

    print(
        facts.iloc[i]["Title"]
    )