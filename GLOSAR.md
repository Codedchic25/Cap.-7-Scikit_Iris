# 📖 Glosar de Termeni Esențiali - Machine Learning & NLP

Acest document reunește conceptele cheie analizate pe parcursul Capitolului 7. Fixarea acestor termeni este esențială pentru interviurile tehnice.

---

## 🤖 Machine Learning (Concepte Generale & Regresie)

### 1. Features (Caracteristici / Variabile independente) - `X`
- **Ce sunt:** Proprietățile sau atributele folosite de model pentru a învăța (ex: suprafața unei case, lungimea petalei).
- **Format:** În Scikit-learn, `X` trebuie să fie întotdeauna o matrice bidimensională (2D).

### 2. Target (Ținta / Variabila dependentă) - `y`
- **Ce este:** Valoarea pe care modelul încearcă să o prezică (ex: prețul unei case, specia de floare).
- **Format:** În Scikit-learn, `y` este un vector unidimensional (1D).

### 3. Overfitting (Supra-antrenare)
- **Ce este:** Situația în care modelul învață "pe de rost" datele de antrenare, inclusiv zgomotul/erorile din ele.
- **Efect:** Modelul are performanțe excelente pe datele de antrenare (Train), dar eșuează complet pe date noi (Test).

### 4. Root Mean Squared Error (RMSE)
- **Ce este:** O metrică de evaluare pentru regresie care calculează eroarea medie generală a predicțiilor.
- **Notă interviu:** Exprimă eroarea în aceeași unitate de măsură ca și variabila țintă (ex: euro), fiind foarte ușor de interpretat de către business.

### 5. R² Score (Scorul de determinare)
- **Ce este:** O metrică ce indică proporția din varianța datelor care este explicată de model.
- **Valori:** Variază de la `-infinit` la `1.0`. Un scor de `0.97` înseamnă că modelul explică 97% din variația datelor. Dacă setul de test are mai puțin de 2 eșantioane, returnează `nan`.

---

## 🛡️ Tehnici Avansate de Pipeline & Validare

### 6. Data Leakage (Scurgerea de date)
- **Ce este:** O greșeală gravă în care informații din setul de test "ajung" în setul de antrenare în timpul preprocesării (ex: calcularea mediei pe tot setul înainte de split).
- **Soluție:** Folosirea unui `Pipeline` din Scikit-learn care izolează strict operațiunile de `fit` și `transform`.

### 7. Cross-Validation (Validare încrucișată - CV)
- **Ce este:** Tehnica de a împărți setul de antrenare în `k` părți (pliuri). Modelul se antrenează pe `k-1` părți și se testează pe partea rămasă, repetând procesul de `k` ori.
- **Scop:** Oferă o evaluare mult mai stabilă și realistă a modelului, eliminând norocul sau ghinionul unui singur split.

### 8. GridSearchCV
- **Ce este:** O metodă care caută prin "forță brută" (brute-force) o listă predefinită de hiperparametri (setări ale modelului), testându-le pe toate prin Cross-Validation pentru a găsi combinația optimă.

---

## 🔠 Natural Language Processing (NLP)

### 9. Tokenization (Tokenizare)
- **Ce este:** Procesul de spargere a unui text brut în unități mai mici numite "tokens" (de regulă, cuvinte individuale sau semne de punctuație).

### 10. Stopwords (Cuvinte de legătură)
- **Ce sunt:** Cuvinte extrem de frecvente într-o limbă care nu aduc valoare semantică (ex: "și", "o", "este", "the", "a"). Ele sunt eliminate în faza de curățare a textului.

### 11. Lemmatization (Lematizare) vs. Stemming
- **Stemming (ex: PorterStemmer):** Taie brutal finalul cuvintelor pentru a ajunge la o rădăcină comună (ex: "arguing" -> "argu"). Este rapid, dar poate genera cuvinte care nu există în dicționar.
- **Lemmatization (ex: SpaCy):** Reduce cuvântul la forma sa oficială din dicționar (lema), ținând cont de partea de vorbire (ex: "propoziții" -> "propoziție", "băut" -> "bea"). Este mai lent, dar mult mai precis.

### 12. TF-IDF (Term Frequency-Inverse Document Frequency)
- **Ce este:** O tehnică de vectorizare care transformă textul în numere. Ea oferă o pondere mare cuvintelor care apar des într-un document specific, dar penalizează cuvintele care apar foarte des în *toate* documentele din setul de date.

---

## 🔄 Fluxul de Lucru Standard în Machine Learning (Workflow-ul tău de studiu)

Pentru a stăpâni acest capitol, repetă proiectul urmărind acești 6 pași logici. Fiecare script din folderele tale respectă cu strictețe această ordine:

```text
 1. Înțelegerea Datelor ──> 2. Preprocesare ──> 3. Split (Train/Test)
                                                      │
 6. Predicții & Deploy <── 5. Evaluare <── 4. Antrenare Model (Fit)
```

### Pasul 1: Înțelegerea și Încărcarea Datelor (Data Ingestion & EDA)
- **Ce faci:** Încarci datele din fișiere CSV sau seturi native (`load_iris`, `load_breast_cancer`) în tabele Pandas.
- **La ce te uiți:** Verifici dimensiunea setului (`df.shape`) și dacă ai valori lipsă (`df.isnull().sum()`).
- **Glosar rapid:** `X` (matricea de caracteristici), `y` (vectorul țintă).

### Pasul 2: Preprocesarea și Curățarea Datelor (Data Preprocessing)
- **Pentru date numerice:** Tratezi valorile lipsă prin imputare (înlocuire cu media) și aduci numerele la aceeași scară (`StandardScaler`).
- **Pentru date categorice (text/etichete):** Transformi cuvintele în numere prin `OneHotEncoder`.
- **Pentru text brut (NLP):** Cureți textul cu Regex, elimini stopwords și aplici Lematizare/Stemming pentru a reduce complexitatea.
- **Notă interviu:** Grupezi acești pași într-un `ColumnTransformer` și `Pipeline` pentru a evita **Data Leakage**.

### Pasul 3: Împărțirea Datelor (Train / Test Split)
- **Ce faci:** Separi datele în două seturi independente utilizând `train_test_split`.
- **Regulă de aur:** Setul de antrenare (Train - 80%) este folosit exclusiv pentru ca modelul să învețe. Setul de test (Test - 20%) este încuiat într-un „seif” și folosit doar la final pentru evaluare reală.

### Pasul 4: Alegerea și Antrenarea Modelului (Model Fitting)
- **Ce faci:** Instanțiezi algoritmul dorit (`LinearRegression`, `SVC`, `KNeighborsClassifier`, `RandomForestRegressor`) și apelezi funcția `.fit(X_train, y_train)`.
- **Tuning (Optimizare):** Dacă vrei performanță maximă, rulezi `GridSearchCV` în această etapă pentru a găsi cele mai bune setări (hiperparametri).

### Pasul 5: Evaluarea Performanței (Model Evaluation)
- **Ce faci:** Generat predicții pe datele de test pe care modelul nu le-a mai văzut: `y_pred = model.predict(X_test)`.
- **Cum măsori:**
  - Pentru **Regresie** (prețuri): Analizezi `RMSE` și `R2 Score`.
  - Pentru **Clasificare** (clase/etichete): Analizezi matricea de confuzie (`ConfusionMatrixDisplay`) și rapoartele de precizie (`classification_report`).

### Pasul 6: Predicția pe Date Noi (Inference / Deploy)
- **Ce faci:** Acesta este scopul final al business-ului. Introduci un rând complet nou de date (o casă nouă sau o floare nouă găsită în natură) și lași modelul antrenat să îți spună rezultatul.
- **Cod exemplu:** `model.predict([[5.1, 3.5, 1.4, 0.2]])`.
