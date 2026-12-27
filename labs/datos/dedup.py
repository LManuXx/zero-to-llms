# Deduplicar: exacto con hashes y casi-duplicados con MinHash + LSH | Deduplication: exact with hashes and near-duplicates with MinHash + LSH
import hashlib, random, re
from datasketch import MinHash, MinHashLSH
random.seed(0)
texto = open("../quijote.txt", encoding="utf-8").read()
docs = [p.replace("\n", " ") for p in texto.split("\n\n") if 400 < len(p) < 2000][:2000]

def retocar(t, k):  # copia con k palabras cambiadas, como una web que copia a otra | copy with k words changed, like one website copying another
    w = t.split()
    for i in random.sample(range(len(w)), k): w[i] = random.choice(["web", "click", "aquí", "2024", "oferta"])
    return " ".join(w)
originales = random.sample(range(len(docs)), 200)
corpus = list(docs)
corpus += [docs[i] for i in originales[:100]]                              # 100 copias exactas | 100 exact copies
corpus += [retocar(docs[i], max(1, len(docs[i].split()) // 20)) for i in originales[100:]]  # 100 casi iguales (5%) | 100 near-copies (5%)
n = len(docs)
print("documents: %d (%d originals + 100 exact + 100 near copies)" % (len(corpus), n))

vistos, exactos = set(), 0
for d in corpus:
    h = hashlib.sha256(re.sub(r"\s+", " ", d.lower()).strip().encode()).hexdigest()
    exactos += h in vistos; vistos.add(h)
print("exact dedup removes:", exactos)

def minhash(t, n=5, perm=128):  # firmas sobre 5-gramas de palabras | signatures over word 5-grams
    w = re.findall(r"\w+", t.lower()); m = MinHash(num_perm=perm, seed=1)
    for i in range(len(w) - n + 1): m.update(" ".join(w[i:i + n]).encode())
    return m
for umbral in (0.5, 0.7, 0.9):
    lsh = MinHashLSH(threshold=umbral, num_perm=128)
    copias = originales_quitados = 0
    for i, d in enumerate(corpus):
        m = minhash(d)
        if lsh.query(m):
            if i >= n: copias += 1
            else: originales_quitados += 1  # falso positivo | false positive
        else: lsh.insert(str(i), m)
    print("MinHash LSH threshold %.1f removes %3d copies of 200, and %d originals by mistake" % (umbral, copias, originales_quitados))

# Probabilidad de que LSH junte dos documentos con similitud s (b bandas de r hashes) | Probability that LSH pairs two documents with similarity s (b bands of r hashes)
b, r = 14, 8  # la configuración de FineWeb: 112 hashes | the FineWeb setting: 112 hashes
for s in (0.3, 0.5, 0.7, 0.8, 0.9):
    print("b=%d r=%d  similarity %.1f -> caught with p = %.3f" % (b, r, s, 1 - (1 - s ** r) ** b))
