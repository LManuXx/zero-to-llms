# Mezclar idiomas: presupuesto fijo de texto, distintas proporciones | Mixing languages: fixed text budget, different proportions
import glob, math, re, html
from collections import Counter
es = open("../quijote.txt", encoding="utf-8").read()
es = es.split("*** START")[1].split("*** END")[0]  # quitar la licencia de Gutenberg, en inglés | strip the Gutenberg licence, which is in English
# Inglés: los capítulos en inglés de la primera edición de este libro | English: the English chapters of this book's first edition
en = ""
for f in sorted(glob.glob("../../fuente/base/*.en.html")):
    en += html.unescape(re.sub(r"<[^>]+>", " ", open(f, encoding="utf-8").read()))
limpiar = lambda t: re.sub(r"\s+", " ", t.lower())
es, en = limpiar(es), limpiar(en)
print("chars available: es %d, en %d" % (len(es), len(en)))
es_tr, es_val = es[:-40000], es[-40000:]
en_tr, en_val = en[:-40000], en[-40000:]

def entrenar(texto):  # modelo de bigramas de caracteres | character bigram model
    return Counter(zip(texto, texto[1:])), Counter(texto)
def bits_por_caracter(modelo, texto, V=200):
    pares, unos = modelo
    return -sum(math.log2((pares[(a, b)] + 0.1) / (unos[a] + 0.1 * V)) for a, b in zip(texto, texto[1:])) / (len(texto) - 1)

PRESUPUESTO = 60000  # caracteres de entrenamiento en total | total training characters
for p in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0):
    n_es = int(p * PRESUPUESTO)
    m = entrenar(es_tr[:n_es] + " " + en_tr[:PRESUPUESTO - n_es])
    print("Spanish share %3.0f%% -> bits/char  es %.3f  en %.3f" % (100 * p, bits_por_caracter(m, es_val), bits_por_caracter(m, en_val)))

# Muestreo por temperatura entre idiomas | Temperature sampling across languages
tamaños = {"en": 10000, "es": 500, "eu": 5}  # miles de millones de tokens disponibles (ejemplo) | billions of tokens available (example)
total = sum(tamaños.values())
for T in (1, 2, 5):
    pesos = {k: (v / total) ** (1 / T) for k, v in tamaños.items()}
    z = sum(pesos.values())
    print("T=%d  " % T + "  ".join("%s %5.1f%%" % (k, 100 * w / z) for k, w in pesos.items()))
