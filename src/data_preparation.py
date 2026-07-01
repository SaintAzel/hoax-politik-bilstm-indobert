import pandas as pd

# =====================================================
# LOAD RAW DATASET
# =====================================================

cnn = pd.read_excel("data/raw/dataset_cnn_10k.xlsx")
kompas = pd.read_excel("data/raw/dataset_kompas_4k.xlsx")
tempo = pd.read_excel("data/raw/dataset_tempo_6k.xlsx")
turnback = pd.read_excel("data/raw/dataset_turnbackhoax_10k.xlsx")

# =====================================================
# LOAD CLEANED DATASET
# =====================================================

cnn_clean = pd.read_excel(
    "data/cleaned/dataset_cnn_10k_cleaned.xlsx"
)

kompas_clean = pd.read_excel(
    "data/cleaned/dataset_kompas_4k_cleaned.xlsx"
)

tempo_clean = pd.read_excel(
    "data/cleaned/dataset_tempo_6k_cleaned.xlsx"
)

turnback_clean = pd.read_excel(
    "data/cleaned/dataset_turnbackhoax_10k_cleaned.xlsx"
)

# =====================================================
# SHAPE DATASET
# =====================================================

print("\n" + "="*50)
print("DATASET SHAPE")
print("="*50)

print(f"\nCNN RAW       : {cnn.shape}")
print(f"KOMPAS RAW    : {kompas.shape}")
print(f"TEMPO RAW     : {tempo.shape}")
print(f"TURNBACK RAW  : {turnback.shape}")

print(f"\nCNN CLEAN     : {cnn_clean.shape}")
print(f"KOMPAS CLEAN  : {kompas_clean.shape}")
print(f"TEMPO CLEAN   : {tempo_clean.shape}")
print(f"TURNBACK CLEAN: {turnback_clean.shape}")

# =====================================================
# COLUMN CHECK
# =====================================================

print("\n" + "="*50)
print("RAW COLUMNS")
print("="*50)

print("\nCNN")
print(cnn.columns.tolist())

print("\nKOMPAS")
print(kompas.columns.tolist())

print("\nTEMPO")
print(tempo.columns.tolist())

print("\nTURNBACK")
print(turnback.columns.tolist())

print("\n" + "="*50)
print("CLEANED COLUMNS")
print("="*50)

print("\nCNN CLEAN")
print(cnn_clean.columns.tolist())

print("\nKOMPAS CLEAN")
print(kompas_clean.columns.tolist())

print("\nTEMPO CLEAN")
print(tempo_clean.columns.tolist())

print("\nTURNBACK CLEAN")
print(turnback_clean.columns.tolist())

# =====================================================
# SAMPLE DATA
# =====================================================

print("\n" + "="*50)
print("TURNBACK CLEAN SAMPLE")
print("="*50)

print(turnback_clean.head())

# =====================================================
# DISTRIBUSI POLITIK
# =====================================================

if "politik" in turnback_clean.columns:

    print("\n" + "="*50)
    print("DISTRIBUSI POLITIK")
    print("="*50)

    print(
        turnback_clean["politik"]
        .value_counts(dropna=False)
    )

else:
    print("\nKolom 'politik' tidak ditemukan.")

# =====================================================
# DISTRIBUSI HOAX
# =====================================================

if "hoax" in turnback_clean.columns:

    print("\n" + "="*50)
    print("DISTRIBUSI HOAX")
    print("="*50)

    print(
        turnback_clean["hoax"]
        .value_counts(dropna=False)
    )

else:
    print("\nKolom 'hoax' tidak ditemukan.")

# =====================================================
# INFO DATASET
# =====================================================

print("\n" + "="*50)
print("TURNBACK CLEAN INFO")
print("="*50)

turnback_clean.info()