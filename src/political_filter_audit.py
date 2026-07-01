import pandas as pd

cnn = pd.read_excel("data/raw/dataset_cnn_10k.xlsx")
kompas = pd.read_excel("data/raw/dataset_kompas_4k.xlsx")
tempo = pd.read_excel("data/raw/dataset_tempo_6k.xlsx")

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

    return df[mask]

cnn_pol = filter_political(cnn)
kompas_pol = filter_political(kompas)
tempo_pol = filter_political(tempo)

print("\nCNN Politik")
print(cnn_pol.shape)

print("\nKompas Politik")
print(kompas_pol.shape)

print("\nTempo Politik")
print(tempo_pol.shape)

print("\nTotal Politik Fakta")
print(
    len(cnn_pol)
    + len(kompas_pol)
    + len(tempo_pol)
)

print("\n===== SAMPLE CNN POLITIK =====")
print(cnn_pol[["Title", "Tags"]].head(20))

print("\n===== SAMPLE KOMPAS POLITIK =====")
print(kompas_pol[["Title", "Tags"]].head(20))

print("\n===== SAMPLE TEMPO POLITIK =====")
print(tempo_pol[["Title", "Tags"]].head(20))