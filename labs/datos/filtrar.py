# Filtrar calidad: reglas sencillas y un clasificador | Quality filtering: simple rules and a classifier
import random, re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
random.seed(0)

# «Buenos»: párrafos del Quijote. «Malos»: basura típica de la web, generada | "Good": Quijote paragraphs. "Bad": typical web junk, generated
texto = open("../quijote.txt", encoding="utf-8").read()
buenos = [p.replace("\n", " ") for p in texto.split("\n\n") if 300 < len(p) < 1500]
random.shuffle(buenos); buenos = buenos[:1200]
palabras = re.findall(r"\w+", texto.lower())
def basura():
    tipo = random.randrange(4)
    if tipo == 0:  # menú y pie de página | menu and footer
        return " | ".join(random.choice(["Inicio", "Contacto", "Aviso legal", "Cookies", "Tienda", "Blog", "Ofertas"]) for _ in range(30))
    if tipo == 1:  # lista de palabras clave | keyword stuffing
        k = random.sample(palabras, 3); return " ".join(random.choice(k) for _ in range(80))
    if tipo == 2:  # texto con símbolos y números | text full of symbols and numbers
        return " ".join(random.choice(["###", "$$$", "€99", "!!!", "%%", "2x1", "→→"]) + random.choice(palabras) for _ in range(60))
    return " ".join(random.choice(palabras) for _ in range(120))  # palabras sueltas sin orden | words in random order
malos = [basura() for _ in range(1200)]

# 1. Reglas al estilo de Gopher | 1. Gopher-style rules
STOP = {"de", "la", "que", "el", "en", "y", "a", "los", "se", "del", "las", "un", "por", "con", "no", "una"}
def pasa_reglas(t):
    w = t.split()
    if not 50 <= len(w) <= 100000: return False
    if not 3 <= sum(map(len, w)) / len(w) <= 10: return False               # longitud media de palabra | mean word length
    if sum(c in "#$%€|→!" for c in t) / len(t) > 0.05: return False           # demasiados símbolos | too many symbols
    if sum(x.lower() in STOP for x in w) < 2: return False                     # sin palabras funcionales | no function words
    if len(set(w)) / len(w) < 0.3: return False                               # demasiada repetición | too repetitive
    return True
for nombre, docs in (("good", buenos), ("bad", malos)):
    print("rules keep %4.1f%% of %s documents" % (100 * sum(map(pasa_reglas, docs)) / len(docs), nombre))

# 2. Clasificador: aprende «parecido a lo bueno» | 2. Classifier: learns "similar to the good ones"
docs = buenos + malos; y = [1] * len(buenos) + [0] * len(malos)
idx = list(range(len(docs))); random.shuffle(idx)
tr, te = idx[:1800], idx[1800:]
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
Xtr = vec.fit_transform([docs[i] for i in tr]); Xte = vec.transform([docs[i] for i in te])
clf = LogisticRegression(max_iter=1000).fit(Xtr, [y[i] for i in tr])
print(classification_report([y[i] for i in te], clf.predict(Xte), target_names=["bad", "good"], digits=3))
# Lo que se le escapa a las reglas: palabras del Quijote desordenadas | What slips past the rules: shuffled Quijote words
desordenado = " ".join(random.sample(buenos[0].split(), len(buenos[0].split())))
print("shuffled paragraph -> rules: %s, classifier P(good) = %.2f" % (pasa_reglas(desordenado), clf.predict_proba(vec.transform([desordenado]))[0, 1]))
