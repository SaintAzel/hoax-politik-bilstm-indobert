import pandas as pd

df = pd.read_csv(
    "data/processed/train_bilstm.csv"
)

for i in range(5):

    print("=" * 80)

    print("\nORIGINAL:\n")
    print(df.iloc[i]["text"][:500])

    print("\nCLEAN:\n")
    print(df.iloc[i]["clean_text"][:500])

    print("\nLABEL:")
    print(df.iloc[i]["label"])