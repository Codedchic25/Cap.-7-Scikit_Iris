"""
Sesiunea 30 (Exercițiu): Proiect de Regresie Liniară pe Dataset-ul Diabet
------------------------------------------------------------------------
Obiectiv: Prezicerea progresiei bolii folosind date clinice reale de la pacienți.
Experiment: Analiza impactului mărimii setului de test (test_size) asupra metricii R2.

Autor: Cursant Pro
Data: Iulie 2026
"""

from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


def evalueaza_model_diabet(test_size_val):
    """Încarcă datele, antrenează modelul și returnează scorul R2 și RMSE pentru un test_size specific."""
    diabetes = load_diabetes()
    X = diabetes.data
    y = diabetes.target

    # Împărțirea datelor conform parametrului primit
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size_val, random_state=42
    )

    # Instanțierea și antrenarea modelului
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Predicții și evaluare
    y_pred = model.predict(X_test)
    rmse = root_mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    return rmse, r2


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("PROIECT EXPERIMENTAL: ANALIZA HIPERPARAMETRULUI TEST_SIZE (DIABET)")
    print("=" * 60)

    # Testăm 3 scenarii diferite de împărțire a datelor, exact cum cere exercițiul
    scenarii_test_size = [0.15, 0.25, 0.35]

    for ts in scenarii_test_size:
        eroare_rmse, scor_r2 = evalueaza_model_diabet(ts)
        print(f"\n[Scenariu] Test Size: {ts * 100}%")
        print(f" -> RMSE (Eroarea Medie): {eroare_rmse:.2f}")
        print(f" -> R2 Score (Acuratețea Varianței): {scor_r2:.4f}")

    print("\n" + "=" * 60)
    print("[OK] Proiectul independent pentru Sesiunea 30 a fost finalizat!")
