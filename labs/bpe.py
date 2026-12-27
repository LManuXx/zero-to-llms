# BPE desde cero sobre el Quijote | BPE from scratch on Don Quixote
# Descarga: https://www.gutenberg.org/cache/epub/2000/pg2000.txt -> quijote.txt | Download: https://www.gutenberg.org/cache/epub/2000/pg2000.txt -> quijote.txt
from collections import Counter

texto = open("quijote.txt", encoding="utf-8").read()[:300_000]
palabras = Counter(texto.split())  # frecuencia de cada palabra | frequency of each word
# cada palabra como tupla de bytes (como hacen GPT y Llama) | each word as a tuple of bytes (as GPT and Llama do)
vocab = {tuple(bytes([b]) for b in p.encode("utf-8")): n for p, n in palabras.items()}

def contar_pares(vocab):
    pares = Counter()
    for simbolos, n in vocab.items():
        for a, b in zip(simbolos, simbolos[1:]):
            pares[a, b] += n
    return pares

def fusionar(vocab, par):
    nuevo = {}
    for simbolos, n in vocab.items():
        s, i = [], 0
        while i < len(simbolos):
            if i + 1 < len(simbolos) and (simbolos[i], simbolos[i + 1]) == par:
                s.append(simbolos[i] + simbolos[i + 1]); i += 2
            else:
                s.append(simbolos[i]); i += 1
        nuevo[tuple(s)] = n
    return nuevo

def tokens_por_palabra(vocab):
    total = sum(vocab.values())
    return sum(len(s) * n for s, n in vocab.items()) / total

print("merges=0    tokens/palabra=%.2f" % tokens_por_palabra(vocab))
for paso in range(1, 1001):
    par = contar_pares(vocab).most_common(1)[0][0]
    vocab = fusionar(vocab, par)
    if paso <= 5:
        print("merge %d: %r + %r" % (paso, par[0].decode("utf-8", "replace"), par[1].decode("utf-8", "replace")))
    if paso in (100, 300, 1000):
        print("merges=%-4d tokens/palabra=%.2f" % (paso, tokens_por_palabra(vocab)))
