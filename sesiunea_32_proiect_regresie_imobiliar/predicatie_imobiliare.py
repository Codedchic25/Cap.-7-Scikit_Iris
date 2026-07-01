"""
Sesiunea 32: Proiect Avansat de Regresie cu Scikit-learn
-------------------------------------------------------
Obiectiv: Predicția prețurilor locuințelor folosind un set complex de date.

Arhitectură: Salvează graficele de reziduuri direct în folderul centralizat 'assets/'.
Autor: Cursant Pro
Data: Iulie 2026
"""

import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# PASUL 0: GENERAREA AUTOMATĂ A DATELOR
csv_path = os.path.join("data", "housing_data.csv")

if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
    np.random.seed(42)
    n_samples = 200
    suprafata = np.random.randint(40, 120, n_samples)
    etaj = np.random.randint(0, 10, n_samples)
    an_constructie = np.random.randint(1980, 2024, n_samples)
    zone = ["Central", "Nord", "Sud", "Vest"]
    zona = np.random.choice(zone, n_samples)
    balcon = np.random.choice(["Da", "Nu"], n_samples)
    parcare = np.random.choice(["Da", "Nu"], n_samples)

    pret = (
        suprafata * 1200
        + (2024 - an_constructie) * -300
        + etaj * 500
        + np.where(zona == "Central", 20000, 0)
        + np.where(balcon == "Da", 5000, 0)
        + np.where(parcare == "Da", 7000, 0)
        + np.random.normal(0, 5000, n_samples)
    )

    df_mock = pd.DataFrame(
        {
            "suprafata": suprafata,
            "etaj": etaj,
            "an_constructie": an_constructie,
            "zona": zona,
            "balcon": balcon,
            "parcare": parcare,
            "pret": pret,
        }
    )
    df_mock.loc[df_mock.sample(frac=0.05).index, "suprafata"] = np.nan
    df_mock.loc[df_mock.sample(frac=0.05).index, "zona"] = np.nan
    df_mock.to_csv(csv_path, index=False)

# PASUL 1: ÎNCĂRCAREA DATELOR
df = pd.read_csv(csv_path)
X = df.drop("pret", axis=1)
y = df["pret"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# PASUL 2: CONSTRUIREA ARHITECTURII DE PREPROCESARE
num_features = ["suprafata", "etaj", "an_constructie"]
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

# PASUL 3: ANTRENAREA MODELELOR
lin_pipeline = Pipeline([("preprocesare", preprocessor), ("model", LinearRegression())])
lin_pipeline.fit(X_train, y_train)

ridge_pipeline = Pipeline([("preprocesare", preprocessor), ("model", Ridge())])
gs = GridSearchCV(ridge_pipeline, {"model__alpha": [0.1, 1, 10]}, cv=5)
gs.fit(X_train, y_train)

rf_pipeline = Pipeline(
    [
        ("preprocesare", preprocessor),
        ("model", RandomForestRegressor(n_estimators=100, random_state=42)),
    ]
)
rf_pipeline.fit(X_train, y_train)
y_pred_rf = rf_pipeline.predict(X_test)

# PASUL 4: MUTAT ÎN ASSETS - SALVAREA REZULTATELOR VIZUALE
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.scatter(y_test, y_pred_rf, alpha=0.7, color="teal")
plt.plot([y.min(), y.max()], [y.min(), y.max()], "r--")
plt.xlabel("Valori Reale (Euro)")
plt.ylabel("Predicții (Euro)")
plt.title("Real vs Prezis (Random Forest)")

plt.subplot(1, 2, 2)
residuals = y_test - y_pred_rf
plt.hist(residuals, bins=15, edgecolor="black", color="skyblue")
plt.title("Distribuția Erorilor (Reziduuri)")

plt.tight_layout()
# Mutat în folderul assets
plt.savefig("assets/analiza_regresie.png")
print("[OK] Graficul imobiliar a fost salvat în assets/analiza_regresie.png")
