"""
Sesiunea 33: Clasificare pe setul de date Iris
----------------------------------------------
Obiectiv: Construirea unui model care clasifică automat speciile de flori Iris.

Arhitectură: Salvează matricea Greens direct în folderul centralizat 'assets/'.
Autor: Cursant Pro
Data: Iulie 2026
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

# Încărcare date
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Antrenare
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)

# Predicție
y_pred = model.predict(X_test)
print("\n=== Raport de Clasificare Iris ===")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# MUTAT ÎN ASSETS: Salvare matrice de confuzie în assets
ConfusionMatrixDisplay.from_estimator(
    model, X_test, y_test, display_labels=iris.target_names, cmap="Greens"
)
plt.title("Matricea de Confuzie - Clasificare Iris")
plt.savefig("assets/matrice_iris.png")
print("[OK] Matricea Iris a fost salvată în assets/matrice_iris.png")
