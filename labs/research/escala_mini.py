# Leyes de escala en miniatura: para cada presupuesto de cómputo, ¿qué tamaño de modelo es mejor? | Scaling laws in miniature: for each compute budget, which model size is best?
import numpy as np
from mini import entrenar, en_paralelo, BASE
B = 64
TOK = B * BASE["T"]  # tokens por paso | tokens per step
def N_de(D, L=3): return 12 * L * D * D + 2 * L * D + D  # parámetros sin embeddings (aprox. de mini.py) | non-embedding parameters (mini.py approx.)
anchos = [48, 64, 96, 128, 192]
presupuestos = [3e12, 1e13, 3e13]
trabajos = []
for C in presupuestos:
    for D in anchos:
        pasos = int(C / (6 * N_de(D) * TOK))
        trabajos.append(dict(D=D, B=B, pasos=pasos, warmup=max(5, min(50, pasos // 10)), C=C))
res = en_paralelo(trabajos)
optimos = []
for C in presupuestos:
    filas = [r for r in res if r["C"] == C]
    print("C = %.0e FLOPs" % C)
    for r in filas:
        print("   D=%3d  N=%7d  tokens=%8d  tokens/param=%6.1f  val loss %.3f" % (r["D"], r["N"], r["tokens"], r["tokens"] / r["N"], r["val"]))
    y = np.array([r["val"] for r in filas])
    if y.argmin() in (0, len(y) - 1):  # el mínimo está en un extremo: no se puede ajustar | the minimum is at an edge: can't be fitted
        print("   best size is at the edge of the range: no optimum fitted"); continue
    x = np.log([r["N"] for r in filas])
    a, b, _ = np.polyfit(x, y, 2)  # parábola en log N: su mínimo es el óptimo | parabola in log N: its minimum is the optimum
    optimos.append((C, np.exp(-b / (2 * a))))
    print("   fitted optimum N = %.0f, about %.0f tokens per parameter" % (optimos[-1][1], C / (6 * optimos[-1][1]) / optimos[-1][1]))
if len(optimos) >= 2:
    pend = np.polyfit(np.log([c for c, _ in optimos]), np.log([n for _, n in optimos]), 1)[0]
    print("N_opt grows as C^%.2f between the fitted budgets (Chinchilla: ~0.5)" % pend)
