# pass@k (acertar alguna vez) frente a pass^k (acertar siempre) | pass@k (succeed at least once) versus pass^k (succeed every time)
import numpy as np
from math import comb
rng = np.random.default_rng(0)
tareas, n = 100, 10  # 100 tareas, 10 intentos por tarea | 100 tasks, 10 attempts per task
p = rng.beta(0.7, 0.7, tareas)  # probabilidad de éxito de cada tarea: unas fáciles, otras imposibles | each task's success probability: some easy, some impossible
exitos = rng.binomial(n, p)      # c: intentos con éxito por tarea | c: successful attempts per task

def pass_at_k(n, c, k):  # estimador sin sesgo de Chen y otros (2021) | Chen et al. (2021) unbiased estimator
    return 1.0 if n - c < k else 1 - comb(n - c, k) / comb(n, k)
def pass_hat_k(n, c, k):  # todas las k bien, de Yao y otros (2024) | all k right, from Yao et al. (2024)
    return comb(c, k) / comb(n, k)
print("mean success per attempt: %.1f%%" % (100 * exitos.sum() / (tareas * n)))
for k in (1, 2, 4, 8):
    a = np.mean([pass_at_k(n, c, k) for c in exitos]); b = np.mean([pass_hat_k(n, c, k) for c in exitos])
    print("k=%d  pass@k %5.1f%%   pass^k %5.1f%%" % (k, 100 * a, 100 * b))

# Ruido de una sola pasada: repetir la evaluación entera | Noise of a single run: repeat the whole evaluation
una = [rng.binomial(1, p).mean() for _ in range(1000)]
print("single-attempt score over 1000 reruns: %.1f%% to %.1f%% (central 95%%)" % tuple(100 * np.percentile(una, [2.5, 97.5])))
