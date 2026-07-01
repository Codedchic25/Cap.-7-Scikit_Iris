# Chapter 7: Scikit-learn & Iris Dataset (Comprehensive Review & Projects)

This repository contains a structured, production-ready curriculum review and a set of independent production-grade projects focused on Machine Learning fundamentals and Natural Language Processing (NLP) using **Scikit-learn** and **Python**.

Instead of simple theoretical exercises, every single session has been extended with an **independent practical application** to demonstrate architecture, clean code practices, and data pipeline design.

---

## 📁 Repository Structure (Tree View)

```text
Cap. 7 Scikit_Iris/
├── assets/                                  # Centralized repository for charts and visual analytics
│   ├── analiza_regresie.png
│   ├── matrice_confuzie.png
│   ├── matrice_iris.png
│   ├── status_nlp.png
│   └── wordcloud_articol.png
├── data/                                    # Datasets (Automated generation & storage)
│   ├── articol_stiri.txt
│   ├── housing_data.csv
│   └── spam.csv
├── sesiunea_30_intro_sklearn/               # Linear Regression fundamentals
│   ├── regresie_simpla.py                   # Core lesson code (Simulated housing prices)
│   └── exercitiu_diabet.py                  # [PROJECT] Test-size experimental analysis on real Diabetes dataset
├── sesiunea_31_clasificare_pipeline/        # Pipelines, GridSearch & Cross-Validation
│   ├── clasificare_cancer.py                # Core lesson code (Breast Cancer classification)
│   └── proiect_iris_avansat.py              # [PROJECT] Automated SVM vs. RF vs. KNN Pipeline with GridSearchCV
├── sesiunea_32_proiect_regresie_imobiliar/  # Advanced ColumnTransformers & Imputation
│   ├── predicatie_imobiliare.py             # Core lesson code (Housing pricing baseline)
│   └── proiect_gradient_boosting.py         # [PROJECT] Target transformation (price/sqm) & GradientBoostingRegressor
├── sesiunea_33_clasificare_iris/            # Multi-class Classification (KNN)
│   └── clasificare_iris.py                  # Core lesson code & inference for new flower instances
├── sesiunea_34_nlp_preprocesare/            # Romanian Text Preprocessing (NLTK, SpaCy)
│   ├── nlp_baze.py                          # Core lesson code (Cleaning, tokenization, lemmatization)
│   └── exercitiu_articol_wordcloud.py       # [PROJECT] Relative frequency analysis & WordCloud generation on news
├── sesiunea_35_clasificare_text_nlp/        # TF-IDF Vectorization & Text Classification
│   └── clasificare_text.py                  # Core lesson code (SMS Spam/Ham binarized classifier)
├── GLOSAR.md                                # Interview prep: Glossary of terms & ML Workflows
├── pyproject.toml                           # Modern project dependencies managed by uv
└── README.md                                # Main documentation hub
```

---

## 🛠️ Tech Stack & Key Concepts Covered

- **Environment & Dependency Management:** `uv` (Lightning-fast virtual environments, dependency resolution, and locking).
- **Code Quality & Linting:** `Ruff` (Enforcing strict imports cleanup, type check boundaries, and PEP 8 style rules).
- **Data Engineering & Preprocessing:** Data leakage prevention using Scikit-learn `Pipeline` and `ColumnTransformer`. Feature scaling (`StandardScaler`), category encoding (`OneHotEncoder`), and numeric/categorical missing value imputation (`SimpleImputer`).
- **Hyperparameter Optimization:** Automated grid validation with `GridSearchCV` and Cross-Validation (`cross_val_score`).
- **Algorithms Implemented:** `LinearRegression`, `Ridge`, `GradientBoostingRegressor`, `RandomForestClassifier/Regressor`, `SVC` (Support Vector Machines), `KNeighborsClassifier`, and `MultinomialNB` (Navy Bayes).
- **Natural Language Processing (NLP):** Regular expressions (Regex) text cleaning, Stopwords filtering, Tokenization, and Lemmatization (`NLTK`, `SpaCy` - `ro_core_news_sm`), text vectorization (`TfidfVectorizer`), and semantic density imaging (`WordCloud`).

---

## 📊 Visual Analytics & Plots

Here are some of the analytical visualizations generated dynamically by the production pipelines inside this repository, stored cleanly in the `assets/` directory:

### 1. Classification Matrices (Preventing False Negatives)
A visual comparison of classification alignments for both medical diagnosis and botanical categories.

| Breast Cancer Diagnosis (Optimized SVM) | Iris Species Classification (KNN) |
|:---:|:---:|
| <img src="assets/matrice_confuzie.png" width="400"> | <img src="assets/matrice_iris.png" width="400"> |

### 2. Regression Error & Residual Analysis (Housing Project)
The scatter plot helps visualize real values against model predictions, while the histogram analyzes error normalization (residuals).

<img src="assets/analiza_regresie.png" width="800">

### 3. Natural Language Processing (Semantic Density)
Visual representation of the relative frequencies of the most important keywords parsed from the local news article.

<img src="assets/wordcloud_articol.png" width="800">

---

## 🚀 How to Run the Projects

Make sure you have [uv](https://astral.sh) installed on your machine. All scripts are standalone and handles mock dataset generation natively upon their first execution.

### Run Core Lessons
```powershell
uv run sesiunea_30_intro_sklearn/regresie_simpla.py
uv run sesiunea_31_clasificare_pipeline/clasificare_cancer.py
uv run sesiunea_32_proiect_regresie_imobiliar/predicatie_imobiliare.py
uv run sesiunea_33_clasificare_iris/clasificare_iris.py
uv run sesiunea_34_nlp_preprocesare/nlp_baze.py
uv run sesiunea_35_clasificare_text_nlp/clasificare_text.py
```

### Run Independent Applied Projects
```powershell
# Sesiunea 30: Diabetes regression experimental split analysis
uv run sesiunea_30_intro_sklearn/exercitiu_diabet.py

# Sesiunea 31: Advanced multi-classifier testing & reporting on Iris
uv run sesiunea_31_clasificare_pipeline/proiect_iris_avansat.py

# Sesiunea 32: Advanced Gradient Boosting & Target alteration (Price per Sqm)
uv run sesiunea_32_proiect_regresie_imobiliar/proiect_gradient_boosting.py

# Sesiunea 34: Local news extraction, relative frequency parsing, and WordCloud generation
uv run sesiunea_34_nlp_preprocesare/exercitiu_articol_wordcloud.py
```
