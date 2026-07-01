import pandas as pd
import re

# =====================================================
# LOAD DATA
# =====================================================

print("Loading TurnBackHoax Dataset...")

df = pd.read_excel(
    "data/cleaned/dataset_turnbackhoax_10k_cleaned.xlsx"
)

print("Shape:", df.shape)

# =====================================================
# EXTRACT NARRATIVE
# =====================================================

def extract_narrative(text):

    if pd.isna(text):
        return ""

    text = str(text)

    patterns = [

        # [NARASI]:
        r"\[NARASI[\]\}]\s*:?\s*(.*?)\s*(?:\[PENJELASAN|\bPENJELASAN\b)",

        # Narasi(Diterjemahkan ke Bahasa Indonesia):
        r"Narasi\s*\(.*?\)\s*:?\s*(.*?)\s*(?:Penjelasan\b)",

        # Narasi:
        r"Narasi\s*:?\s*(.*?)\s*(?:Penjelasan\b)",

        # NARAS:
        r"NARAS\s*:?\s*(.*?)\s*(?:PENJELASAN\b)",

        # English format
        r"NARRATIVE\s*\(.*?\)\s*:?\s*(.*?)\s*(?:EXPLANATION\b)",

        r"NARRATIVE\s*:?\s*(.*?)\s*(?:EXPLANATION\b)"
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            text,
            flags=re.IGNORECASE | re.DOTALL
        )

        if match:

            result = match.group(1)

            # hapus separator
            result = re.sub(
                r"=+",
                " ",
                result
            )

            result = re.sub(
                r"-{2,}",
                " ",
                result
            )

            # rapikan whitespace
            result = re.sub(
                r"\s+",
                " ",
                result
            )

            return result.strip()

    return ""

# =====================================================
# APPLY EXTRACTION
# =====================================================

print("\nExtracting Narrative...")

df["narrative"] = df["FullText"].apply(
    extract_narrative
)

# =====================================================
# STATISTICS
# =====================================================

total_data = len(df)

empty_count = (
    df["narrative"]
    .fillna("")
    .str.strip()
    .eq("")
    .sum()
)

found_count = total_data - empty_count

print("\n===== EXTRACTION RESULT =====")
print("Total Data      :", total_data)
print("Narrative Found :", found_count)
print("Narrative Empty :", empty_count)

# =====================================================
# SAMPLE RESULT
# =====================================================

print("\n===== SAMPLE =====")

sample = df[
    df["narrative"].fillna("").str.len() > 20
].head(5)

for _, row in sample.iterrows():

    print("\n" + "=" * 80)

    print("TITLE:")
    print(row["Title"])

    print("\nNARRATIVE:")
    print(row["narrative"][:500])

# =====================================================
# SAVE
# =====================================================

output_file = (
    "data/cleaned/dataset_turnbackhoax_narrative.xlsx"
)

df.to_excel(
    output_file,
    index=False
)

print("\nSaved:")
print(output_file)