"""
Sesiunea 34: NLP în Python - Preprocesare Text și Analiză
-------------------------------------------------------
Obiectiv: Curățarea, tokenizarea și lematizarea textului în limba română.
Notă depanare: Versiunile noi de NLTK necesită 'punkt_tab' în loc de vechiul 'punkt'.

Autor: Cursant Pro
Data: Iulie 2026
"""

from collections import Counter
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import spacy

# Rezolvare eroare NLTK modern prin adăugarea resurselor tabelare punkt_tab
try:
    nltk.data.find("corpora/stopwords")
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    print("[INFO] Descarcă resursele moderne necesare pentru NLTK...")
    nltk.download("stopwords", quiet=True)
    nltk.download("punkt_tab", quiet=True)

# 1. TEXTUL BRUT DE TEST
text_brut = "Salut! Aceasta este o propoziție de test. NLP este extrem de interesant."
print("\n=== Textul Brut ===")
print(text_brut)

# 2. CURĂȚAREA TEXTULUI (Filtrare Stopwords din limba română)
stop_words = set(stopwords.words("romanian"))


def clean_text(txt):
    """Transformă textul în litere mici, elimină punctuația și stopwords."""
    txt = txt.lower()
    txt = re.sub(r"[^a-zăâîșț ]", "", txt)
    words = txt.split()
    filtered_words = [word for word in words if word not in stop_words]
    return " ".join(filtered_words)


text_curat = clean_text(text_brut)
print("\n=== Textul după Curățare și Eliminare Stopwords ===")
print(text_curat)

# 3. TOKENIZARE
tokens = word_tokenize(text_curat)
print("\n=== Tokenizare (NLTK - punkt_tab) ===")
print(tokens)

# 4. LEMATIZARE
nlp = spacy.load("ro_core_news_sm")
doc = nlp(text_curat)
lemmas = [token.lemma_ for token in doc]
print("\n=== Lematizare (SpaCy - Limba Română) ===")
print(lemmas)

# 5. ANALIZA FRECVENȚEI CUVINTELOR
text_lung = (
    "inteligența artificială este viitorul. tehnologia bazată pe inteligența "
    "artificială schimbă lumea. învățarea automată și tehnologia NLP aduc "
    "soluții noi în tehnologia modernă."
)
text_lung_curat = clean_text(text_lung)
tokens_lungi = word_tokenize(text_lung_curat)

frecventa = Counter(tokens_lungi)
print("\n=== Top 3 Cele Mai Frecvente Cuvinte ===")
for cuvant, numar in frecventa.most_common(3):
    print(f"Cuvântul '{cuvant}' apare de: {numar} ori")
print()
