"""
Sesiunea 30: Introducere în Scikit-learn (sklearn)
--------------------------------------------------
Obiectiv: Înțelegerea fluxului de lucru standard în Machine Learning.
Aplicație: Predicția prețului unei case pe baza suprafeței (Regresie Liniară).

Note interviu: Dacă setul de test are mai puțin de 2 eșantioane,
scorul R2 va returna 'nan' din cauza lipsei de varianță.
"""

# 1. IMPORTURI DE BAZĂ (Corectat - Fără Pandas)
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error, r2_score


# 2. DEFINIREA DATELOR EXEMPLU
# X (Features) = Matrice 2D. y (Target) = Vector 1D.
X = np.array([[100], [120], [150], [180], [200], [220], [250], [300]])  # mp
y = np.array([150000, 175000, 200000, 230000, 250000, 265000, 280000, 310000])  # euro

# 3. ÎMPĂRȚIREA DATELOR ÎN TRAIN ȘI TEST
# Cu 8 eșantioane totale, 20% înseamnă ~2 eșantioane în test, destul pentru calculul R2.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. INSTANȚIEREA ȘI ANTRENAREA MODELULUI
model = LinearRegression()
model.fit(X_train, y_train)

# Afișare parametri linie matematică: y = a*X + b
print("\n=== Coeficienții Modelului ===")
print(f"Coeficient (Panta 'a' - preț per mp estimat): {model.coef_[0]:.2f}")
print(f"Bias (Intersecția 'b' - preț de pornire de bază): {model.intercept_:.2f}\n")

# 5. GENERAREA DE PREDICȚII
y_pred = model.predict(X_test)

# 6. EVALUAREA PERFORMANȚEI
rmse = root_mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("=== Metricile de Evaluare ===")
print(f"RMSE (Eroarea medie în Euro): {rmse:.2f}")
print(f"R2 Score (Proporția de varianță explicată): {r2:.4f}\n")
