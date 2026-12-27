# Leyes de escala: ¿qué tamaño y cuántos tokens para un presupuesto? | Scaling laws: what size and how many tokens for a budget?
# Ajuste de Chinchilla re-estimado por Epoch AI (Besiroglu et al., 2024) | Chinchilla fit re-estimated by Epoch AI (Besiroglu et al., 2024)
import numpy as np
E, A, B, alfa, beta = 1.82, 482.01, 2085.43, 0.3478, 0.3658
perdida = lambda N, D: E + A / N**alfa + B / D**beta

for C in (1e19, 1e21, 1e23):  # operaciones totales: C ≈ 6·N·D | total operations: C ≈ 6·N·D
    N = np.logspace(6, 12, 4000); D = C / (6 * N)
    i = perdida(N, D).argmin()
    print("C=%.0e  N=%.2e params  D=%.2e tokens  D/N=%4.1f  loss=%.3f" % (C, N[i], D[i], D[i] / N[i], perdida(N[i], D[i])))

# Mismo cómputo, modelo pequeño y "sobreentrenado" (más barato de usar) | Same compute, small "overtrained" model (cheaper to run)
C = 1e21
for N in (3e9, 1e9, 3e8):
    D = C / (6 * N); print("N=%.0e  D=%.1e  D/N=%5.0f  loss=%.3f" % (N, D, D / N, perdida(N, D)))
