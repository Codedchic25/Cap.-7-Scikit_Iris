"""
Sesiunea 35: Clasificare de Text cu Scikit-learn și NLP
------------------------------------------------------
Obiectiv: Filtru SPAM/HAM pentru mesaje SMS.

Arhitectură: Salvează statusul grafic direct în folderul centralizat 'assets/'.
Autor: Cursant Pro
Data: Iulie 2026
"""

import os
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

csv_path = os.path.join("data", "spam.csv")
if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
    date_fictive = {
        "v1": ["ham", "spam", "ham"],
        "v2": ["Grab coffee today?", "WINNER prize reward!", "Keys at your place."],
    }
    pd.DataFrame(date_fictive).to_csv(csv_path, index=False, encoding="latin-1")

df = pd.read_csv(csv_path, encoding="latin-1")
df = df[["v1", "v2"]]
df.columns = ["label", "text"]
df["label"] = df["label"].map({"ham": 0, "spam": 1})

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["text"])
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

lr = LogisticRegression()
lr.fit(X_train, y_train)

# MUTAT ÎN ASSETS: Salvare status grafic în assets
fig, ax = plt.subplots(figsize=(4, 4))
ax.text(0.5, 0.5, "Pipeline NLP Finalizat", fontsize=12, ha="center")
plt.axis("off")
plt.savefig("assets/status_nlp.png")
print("[OK] Statusul NLP a fost salvat în assets/status_nlp.png")
