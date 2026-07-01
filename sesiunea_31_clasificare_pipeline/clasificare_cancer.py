"""
Sesiunea 31: Scikit-learn Avansat - Clasificare, Pipeline-uri și Tuning
---------------------------------------------------------------------
Obiectiv: Clasificarea tumorilor (maligne/benigne) folosind dataset-ul Breast Cancer.

Arhitectură: Salvează matricea de confuzie direct în folderul centralizat 'assets/'.
Autor: Cursant Pro
Data: Iulie 2026
"""

# 1. IMPORTURI DE BAZĂ ȘI METRICI
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    ConfusionMatrixDisplay,
)

# IMPORTURI MODELE
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

# 2. ÎNCĂRCAREA ȘI EXPLORAREA DATELOR
cancer = load_breast_cancer()
X = pd.DataFrame(cancer.data, columns=cancer.feature_names)
y = pd.Series(cancer.target)  # 0 = Malign, 1 = Benign

print("\n=== Structura Datelor ===")
print(f"Dimensiune dataset (Rânduri, Coloane): {X.shape}")

# 3. ÎMPĂRȚIREA ÎN TRAIN / TEST
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. COMPARAREA MODELELOR PE DATE SCALATE
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = {
    "SVM": SVC(),
    "RandomForest": RandomForestClassifier(random_state=42),
    "KNN": KNeighborsClassifier(),
}

print("\n=== Performanță Inițială Modele ===")
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    acc = (y_pred == y_test).mean()
    print(f"{name} Acuratețe pe Test: {acc:.4f}")

# 5. CREAREA UNUI PIPELINE
pipeline = Pipeline(
    [
        ("scaler", StandardScaler()),  # Pasul 1: Normalizare
        ("classifier", SVC()),  # Pasul 2: Algoritmul propriu-zis
    ]
)
pipeline.fit(X_train, y_train)

# 6. VALIDARE ÎNCRUCIȘATĂ (CROSS-VALIDATION)
scores = cross_val_score(SVC(), X_train_scaled, y_train, cv=5)
print("\n=== Validare Încrucișată (SVM) ===")
print(f"Acuratețe medie CV: {scores.mean():.4f}")

# 7. OPTIMIZARE PARAMETRI CU GRIDSEARCHCV
param_grid = {
    "C": [0.1, 1, 10],
    "kernel": ["linear", "rbf"],
    "gamma": [0.001, 0.01, 0.1],
}

print("\nRulare GridSearchCV (Poate dura câteva secunde)...")
grid = GridSearchCV(SVC(), param_grid, cv=5)
grid.fit(X_train_scaled, y_train)

# 8. EVALUAREA FINALĂ ȘI SALVAREA MATRICEI ÎN ASSETS
best_model = grid.best_estimator_
y_pred_best = best_model.predict(X_test_scaled)

print("\n=== Raport de Clasificare Final (Best SVM) ===")
print(classification_report(y_test, y_pred_best))

# MUTAT ÎN ASSETS: Salvăm matricea de confuzie în folderul centralizat assets
ConfusionMatrixDisplay.from_estimator(best_model, X_test_scaled, y_test)
plt.title("Matricea de Confuzie - Breast Cancer")
plt.savefig("assets/matrice_confuzie.png")
print("[OK] Matricea de confuzie a fost salvată în assets/matrice_confuzie.png")
