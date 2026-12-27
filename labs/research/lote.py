# Tamaño de lote: mismos tokens, distinto número de pasos | Batch size: same tokens, different number of steps
from mini import en_paralelo
TOKENS = 500 * 32 * 64  # los mismos tokens para todos | the same tokens for everyone
trabajos = []
for B in (4, 8, 16, 32, 64, 128, 256):
    pasos = TOKENS // (B * 64)
    trabajos.append(dict(B=B, pasos=pasos, warmup=max(5, pasos // 10)))
res = en_paralelo(trabajos)
for r in res: print("batch %3d  steps %4d  val %.3f" % (r["B"], r["pasos"], r["val"]))
