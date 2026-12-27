# Colapso de modelos: entrenar cada generación solo con lo que generó la anterior | Model collapse: training each generation only on what the previous one generated
import re, numpy as np
from collections import Counter
rng = np.random.default_rng(0)
texto = open("../quijote.txt", encoding="utf-8").read().split("*** START")[1].split("*** END")[0]
real = re.findall(r"\w+", texto.lower())
N = 100_000  # palabras que «genera» cada modelo | words each "model" generates

def modelo(datos):  # el «modelo» es la frecuencia de cada palabra | the "model" is each word's frequency
    c = Counter(datos); palabras = list(c); p = np.array([c[w] for w in palabras], float)
    return palabras, p / p.sum()
def generar(m):
    palabras, p = m
    return [palabras[i] for i in rng.choice(len(palabras), size=N, p=p)]

inicio = list(rng.choice(real, size=N))
print("real data: %d distinct words in %d" % (len(set(inicio)), N))
for nombre, acumular in (("replace", False), ("accumulate", True)):
    datos = list(inicio)
    for g in range(1, 11):
        nuevos = generar(modelo(datos))
        datos = datos + nuevos if acumular else nuevos  # acumular: se conservan los datos reales | accumulate: the real data is kept
        if g in (1, 2, 5, 10):
            palabras, p = modelo(datos)
            print("%-10s gen %2d: %5d distinct words in the model" % (nombre, g, len(palabras)))
