# Un juez con sesgo de posición, y cómo corregirlo | A judge with position bias, and how to correct it
import numpy as np
from sklearn.metrics import cohen_kappa_score
rng = np.random.default_rng(0)
fuerza = {"M1": 1.0, "M2": 0.6, "M3": 0.3, "M4": 0.0}  # calidad real (escala Bradley-Terry) | true quality (Bradley-Terry scale)
nombres = list(fuerza)
SESGO = 0.8  # el juez prefiere lo que va primero | the judge prefers whatever comes first

def juzgar(x, y):  # True si gana el primero | True if the first one wins
    return rng.random() < 1 / (1 + np.exp(-(fuerza[x] - fuerza[y] + SESGO)))

def bradley_terry(victorias, iters=500):  # ajuste iterativo clásico (Zermelo/Hunter) | classic iterative fit (Zermelo/Hunter)
    p = np.ones(len(nombres))
    for _ in range(iters):
        for i in range(len(nombres)):
            w = victorias[i].sum()
            d = sum((victorias[i, j] + victorias[j, i]) / (p[i] + p[j]) for j in range(len(nombres)) if j != i)
            p[i] = w / d
        p /= np.exp(np.log(p).mean())
    return np.log(p)

for nombre, cambiar in (("one order only", False), ("both orders", True)):
    v = np.zeros((4, 4))
    for _ in range(300):
        for i in range(4):
            for j in range(i + 1, 4):
                gana = juzgar(nombres[j], nombres[i])  # el peor va primero | the weaker goes first
                v[j, i] += gana; v[i, j] += 1 - gana
                if cambiar:
                    gana = juzgar(nombres[i], nombres[j])
                    v[i, j] += gana; v[j, i] += 1 - gana
    bt = bradley_terry(v)
    print("%-15s estimated gaps: " % nombre + "  ".join("%s %+.2f" % (n, s - bt[-1]) for n, s in zip(nombres, bt)))
print("true gaps:                      " + "  ".join("%s %+.2f" % (n, fuerza[n]) for n in nombres))

# Acuerdo con humanos: porcentaje frente a kappa | Agreement with humans: percentage versus kappa
humano = (rng.random(400) < 0.85).astype(int)          # la respuesta A suele ser mejor | answer A is usually better
juez = np.where(rng.random(400) < 0.9, 1, humano)      # un juez que casi siempre dice «A» | a judge that almost always says "A"
print("raw agreement %.0f%%, Cohen's kappa %.2f" % (100 * (juez == humano).mean(), cohen_kappa_score(humano, juez)))
