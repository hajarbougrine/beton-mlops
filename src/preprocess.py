import pandas as pd

RAW_PATH = "data/raw/concrete_data.csv"
OUT_PATH = "data/processed/concrete_processed.csv"

df = pd.read_csv(RAW_PATH)

# Nettoyage simple (si besoin)
df = df.drop_duplicates()

# Valeurs manquantes : (dataset béton généralement clean)
df = df.dropna()

df.to_csv(OUT_PATH, index=False)
print("✅ Dataset processed sauvegardé:", OUT_PATH)
print("Shape:", df.shape)
print("Target:", df.columns[-1])
