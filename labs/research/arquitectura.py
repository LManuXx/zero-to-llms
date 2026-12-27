# Comparar variantes de arquitectura con el mismo presupuesto | Compare architecture variants with the same budget
import numpy as np
from mini import en_paralelo
variantes = {
    "GPT-2 style (pre-norm, GELU, learned pos)": {},
    "+ SwiGLU": dict(mlp="swiglu"),
    "+ RoPE": dict(pos="rope"),
    "+ SwiGLU + RoPE + QK-norm (modern)": dict(mlp="swiglu", pos="rope", qknorm=True),
    "post-norm (2017 Transformer)": dict(norm="post"),
    "post-norm, lr x3": dict(norm="post", lr=9e-3),
    "pre-norm, lr x3": dict(lr=9e-3),
}
trabajos = [dict(v, nombre=k, semilla=s) for k, v in variantes.items() for s in (0, 1, 2)]
res = en_paralelo(trabajos)
for k in variantes:
    vals = np.array([r["val"] for r in res if r["nombre"] == k]); N = [r["N"] for r in res if r["nombre"] == k][0]
    print("%-44s params %6d  val %.4f ± %.4f" % (k, N, vals.mean(), vals.std(ddof=1)))
