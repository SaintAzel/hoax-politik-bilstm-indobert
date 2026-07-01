# =====================================================
# FILTER POLITICAL HOAX
# =====================================================

import pandas as pd

# =====================================================
# LOAD DATA
# =====================================================

print("Loading TurnBackHoax Dataset...")

df = pd.read_excel(
    "data/cleaned/dataset_turnbackhoax_narrative.xlsx"
)

print("Original Shape:", df.shape)

# =====================================================
# POLITICAL KEYWORDS
# =====================================================

political_keywords = [

    # Tokoh Politik

    "jokowi",
    "joko widodo",
    "prabowo",
    "ganjar",
    "anies",
    "gibran",
    "mahfud",
    "megawati",
    "puan",
    "sby",
    "susilo bambang",
    "ahy",

    # Pemilu

    "pemilu",
    "pilpres",
    "pilkada",
    "capres",
    "cawapres",

    # Lembaga

    "kpu",
    "bawaslu",
    "dpr",
    "mpr",
    "dpd",

    # Partai

    "partai",
    "pdip",
    "pdi perjuangan",
    "gerindra",
    "nasdem",
    "golkar",
    "demokrat",
    "pks",
    "pan",
    "ppp",
    "perindo",
    "psi",
    "hanura",

    # Istilah Politik

    "presiden",
    "wakil presiden",
    "menteri",
    "gubernur",
    "bupati",
    "walikota",
    "kampanye",
    "politik",
    "koalisi",
    "oposisi",
    "caleg",
    "legislatif"
]

# =====================================================
# COMBINE TEXT
# =====================================================

df["Title"] = df["Title"].fillna("")
df["narrative"] = df["narrative"].fillna("")

df["combined_text"] = (
    df["Title"].astype(str)
    + " "
    + df["narrative"].astype(str)
)

# =====================================================
# FILTER FUNCTION
# =====================================================

def is_political(text):

    text = str(text).lower()

    return any(
        keyword in text
        for keyword in political_keywords
    )

# =====================================================
# FILTER DATA
# =====================================================

print("\nFiltering Political Hoax...")

political_df = df[
    df["combined_text"].apply(is_political)
].copy()

# =====================================================
# LABEL
# =====================================================

political_df["label"] = 1

# =====================================================
# KEEP COLUMNS
# =====================================================

political_df = political_df[
    [
        "Title",
        "narrative",
        "combined_text",
        "label"
    ]
]

political_df = political_df.rename(
    columns={
        "combined_text": "text"
    }
)

# =====================================================
# REMOVE DUPLICATES
# =====================================================

before = len(political_df)

political_df = political_df.drop_duplicates(
    subset=["text"]
)

after = len(political_df)

# =====================================================
# SAVE
# =====================================================

output_path = (
    "data/processed/political_hoax.csv"
)

political_df.to_csv(
    output_path,
    index=False
)

# =====================================================
# SUMMARY
# =====================================================

print("\n===== RESULT =====")

print(
    "Original Data :",
    len(df)
)

print(
    "Political Hoax:",
    len(political_df)
)

print(
    "Duplicates Removed:",
    before - after
)

print(
    "\nSaved:"
)

print(output_path)

# =====================================================
# SAMPLE
# =====================================================

print("\n===== SAMPLE =====")

for i in range(
    min(5, len(political_df))
):

    print("\n" + "=" * 80)

    print(
        political_df.iloc[i]["Title"]
    )

    print("\nNARRATIVE:")

    print(
        str(
            political_df.iloc[i]["narrative"]
        )[:500]
    )