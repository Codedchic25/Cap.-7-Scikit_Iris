"""
Sesiunea 32 (Proiect Practic): Regresie Avansată cu Gradient Boosting
-------------------------------------------------------------------
Obiectiv: Rezolvarea exercițiilor complexe pentru estimarea prețurilor imobiliare.
Modificări arhitecturale implementate conform cerințelor:
  - Adăugarea unei noi caracteristici geometrice: 'numar_camere'.
  - Schimbarea variabilei țintă (Target) din 'pret' în 'pret_mp'.
  - Integrarea și evaluarea algoritmului avansat GradientBoostingRegressor.

Autor: Cursant Pro
Data: Iulie 2026
"""

import os
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import r2_score, root_mean_squared_error

# 1. ÎNCĂRCAREA DATELOR ȘI CORECTAREA LOR PRIN ADĂUGARE DE CARACTERISTICI NOI
csv_path = os.path.join("data", "housing_data.csv")

if not os.path.exists(csv_path):
    raise FileNotFoundError(
        "Fișierul local data/housing_data.csv nu a fost găsit. Rulează mai întâi scriptul principal al sesiunii 32!"
    )

df = pd.read_csv(csv_path)

# EXERCIȚIUL 2: Adăugăm o nouă coloană numită 'numar_camere' în dataset
# Generăm un număr realist de camere corelat parțial cu suprafața casei
np.random.seed(42)
df["numar_camere"] = np.clip(
    (df["suprafata"] / 25).fillna(2).astype(int) + np.random.randint(-1, 2, len(df)),
    1,
    5,
)

# EXERCIȚIUL 3: Construim un nou model care prezice pret/mp în loc de pret total
# Calculăm noua variabilă țintă, având grijă să completăm temporar NaN-urile din suprafață pentru calcul
suprafata_temporara = df["suprafata"].fillna(df["suprafata"].mean())
df["pret_mp"] = df["pret"] / suprafata_temporara

print("\n=== Dataset Modificat (Exerciții Sesiunea 32) ===")
print(df[["suprafata", "numar_camere", "pret", "pret_mp"]].head(3))

# 2. SEPARAREA CARACTERISTICILOR ȘI SPLIT-UL DATELOR
# Eliminăm ambele variabile de cost din X pentru a evita scurgerea de etichete (target leakage)
X = df.drop(["pret", "pret_mp"], axis=1)
y = df["pret_mp"]  # Noul nostru target experimentat

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. CONSTRUIREA ARHITECTURII NOI DE PREPROCESARE
# Am inclus 'numar_camere' în lista caracteristicilor numerice
num_features = ["suprafata", "etaj", "an_constructie", "numar_camere"]
cat_features = ["zona", "balcon", "parcare"]

num_transformer = Pipeline(
    [("imputer", SimpleImputer(strategy="mean")), ("scaler", StandardScaler())]
)

cat_transformer = Pipeline(
    [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
)

preprocessor = ColumnTransformer(
    [("num", num_transformer, num_features), ("cat", cat_transformer, cat_features)]
)

# 4. EXERCIȚIUL 1: Integrarea modelului GradientBoostingRegressor într-un Pipeline
gbr_pipeline = Pipeline(
    [
        ("preprocesare", preprocessor),
        (
            "model",
            GradientBoostingRegressor(
                n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42
            ),
        ),
    ]
)

# Antrenarea modelului
gbr_pipeline.fit(X_train, y_train)

# 5. PREDICȚIE ȘI EVALUARE REALĂ
y_pred = gbr_pipeline.predict(X_test)

print("\n=== Performanță Model Gradient Boosting ===")
print(
    f"R2 Score (Acuratețea estimării prețului per mp): {r2_score(y_test, y_pred):.4f}"
)
print(
    f"RMSE (Eroarea medie în Euro/mp): {root_mean_squared_error(y_test, y_pred):.2f} Euro/mp"
)
print("\n[OK] Exercițiile de regresie avansată au fost mapate într-un proiect complet!")
