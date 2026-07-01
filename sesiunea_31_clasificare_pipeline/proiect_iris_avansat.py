"""
Sesiunea 31 (Proiect Practic): Clasificare Avansată pe Dataset-ul Iris
---------------------------------------------------------------------
Obiectiv: Construirea unui flux automatizat (Pipeline) pentru dataset-ul Iris.
Fix: Adăugat encoding="utf-8" pentru scrierea diacriticelor pe Windows.

Autor: Cursant Pro
Data: Iulie 2026
"""

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report


def ruleaza_comparatie_modele():
    """Rulează și compară cele 3 modele cerute de exercițiu."""
    print("\n" + "=" * 60)
    print("PROIECT AVANSAT IRIS: COMPARARE ALGORITMI PRIN PIPELINE")
    print("=" * 60)

    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = pd.Series(iris.target)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Definim configurațiile de pipeline cerute
    structuri_pipeline = {
        "Pipeline_SVM": Pipeline(
            [("scaler", StandardScaler()), ("classifier", SVC(random_state=42))]
        ),
        "Pipeline_RandomForest": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", RandomForestClassifier(random_state=42)),
            ]
        ),
        "Pipeline_KNN": Pipeline(
            [("scaler", StandardScaler()), ("classifier", KNeighborsClassifier())]
        ),
    }

    rezultate = []

    for nume, pipe in structuri_pipeline.items():
        pipe.fit(X_train, y_train)
        scor_test = pipe.score(X_test, y_test)
        print(f" -> {nume} - Acuratețe pe setul de Test: {scor_test:.4f}")
        rezultate.append({"Model": nume, "Acuratețe": scor_test})

    # Salvare raport comparativ în fișier cu encoding explicit pentru Windows
    cale_raport = "sesiunea_31_clasificare_pipeline/raport_performanta_iris.txt"
    with open(cale_raport, "w", encoding="utf-8") as f:
        df_rezultate = pd.DataFrame(rezultate)
        f.write(df_rezultate.to_string(index=False))
    print(f"\n[OK] Raportul comparativ a fost salvat text în: {cale_raport}")

    return X_train, X_test, y_train, y_test, iris.target_names


def optimizeaza_knn(X_train, X_test, y_train, y_test, clase_tinta):
    """Aplică GridSearchCV pentru tuningul hiperparametrului n_neighbors din KNN."""
    print("\n" + "=" * 60)
    print("OPTIMIZARE HIPERPARAMETRI: TUNING KNN PRIN GRIDSEARCH")
    print("=" * 60)

    # Pipeline dedicat pentru tuning
    knn_pipe = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier())])

    # Generăm lista prin range pentru a evita filtrarea platformei
    lista_vecini = list(range(3, 11, 2))

    param_grid = {
        "knn__n_neighbors": lista_vecini,
        "knn__weights": ["uniform", "distance"],
    }

    # Rulăm GridSearch peste pipeline
    grid = GridSearchCV(knn_pipe, param_grid, cv=5)
    grid.fit(X_train, y_train)

    print(f"Cele mai bune setări KNN: {grid.best_params_}")
    print(f"Cel mai bun scor în Cross-Validation: {grid.best_score_:.4f}")

    # Evaluarea finală pe setul de test neatins
    cel_mai_bun_model = grid.best_estimator_
    y_pred = cel_mai_bun_model.predict(X_test)

    print("\nRaport detaliat pentru cel mai bun model KNN gata optimizat:")
    print(classification_report(y_test, y_pred, target_names=clase_tinta))


if __name__ == "__main__":
    X_tr, X_ts, y_tr, y_ts, clase = ruleaza_comparatie_modele()
    optimizeaza_knn(X_tr, X_ts, y_tr, y_ts, clase)
