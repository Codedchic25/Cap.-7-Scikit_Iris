"""
Sesiunea 34 (Proiect Practic): Procesare Text & Generare WordCloud
-----------------------------------------------------------------
Obiectiv: Citirea unui articol de știri și crearea unui WordCloud.

Arhitectură: Salvează WordCloud-ul direct în folderul centralizat 'assets/'.
Autor: Cursant Pro
Data: Iulie 2026
"""

import os
import re
import matplotlib.pyplot as plt
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from wordcloud import WordCloud

try:
    nltk.data.find("corpora/stopwords")
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("stopwords", quiet=True)
    nltk.download("punkt_tab", quiet=True)

# Citire/Creare fișier text
cale_articol = os.path.join("data", "articol_stiri.txt")
if not os.path.exists(cale_articol):
    continut_articol = (
        "Tehnologia modernă evoluează într-un ritm alert. Inteligența artificială "
        "și modelele de limbaj NLP schimbă modul în care companiile folosesc tehnologia."
    )
    with open(cale_articol, "w", encoding="utf-8") as f:
        f.write(continut_articol)

with open(cale_articol, "r", encoding="utf-8") as f:
    text_articol = f.read()

# Preprocesare
stop_words = set(stopwords.words("romanian"))
stop_words.update(["o", "un", "pe", "în", "va", "să", "care", "este", "la"])

txt_curat = text_articol.lower()
txt_curat = re.sub(r"[^a-zăâîșț ]", "", txt_curat)
tokens_curati = word_tokenize(txt_curat)
tokens_curati = [w for w in tokens_curati if w not in stop_words]

# WordCloud
text_pentru_cloud = " ".join(tokens_curati)
wordcloud = WordCloud(width=800, height=400, background_color="white").generate(
    text_pentru_cloud
)

# MUTAT ÎN ASSETS: Salvare WordCloud în assets
plt.figure(figsize=(10, 5))
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")
plt.savefig("assets/wordcloud_articol.png", bbox_inches="tight")
print("[OK] WordCloud-ul a fost salvat în assets/wordcloud_articol.png")
