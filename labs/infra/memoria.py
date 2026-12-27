# Memoria por GPU al entrenar, según cómo se reparta | Per-GPU training memory, depending on how it is split
def memoria_gb(params, gpus, zero=0, tp=1, pp=1, b_peso=2, b_grad=2, b_opt=12):
    # b_opt = 12: copia FP32 (4) + dos momentos de Adam (4 + 4) | b_opt = 12: FP32 master copy (4) + two Adam moments (4 + 4)
    p = params / (tp * pp)  # TP y PP reparten el modelo | TP and PP split the model
    dp = gpus // (tp * pp)  # el resto son copias de datos | the rest are data replicas
    peso = p * b_peso / (dp if zero >= 3 else 1)
    grad = p * b_grad / (dp if zero >= 2 else 1)
    opt = p * b_opt / (dp if zero >= 1 else 1)
    return (peso + grad + opt) / 1e9

N = 8e9  # un modelo de 8.000 millones | an 8-billion-parameter model
print("8B params, 8 GPUs, GB per GPU (without activations):")
for nombre, kw in [("DDP", {}), ("ZeRO-1", {"zero": 1}), ("ZeRO-2", {"zero": 2}),
                   ("ZeRO-3 / FSDP", {"zero": 3}), ("TP=8", {"tp": 8}), ("TP=2 + FSDP", {"tp": 2, "zero": 3})]:
    print("  %-14s %6.1f" % (nombre, memoria_gb(N, 8, **kw)))

def activaciones_gb(capas, seq, batch, hidden, bytes_=2, factor=34):
    # Aproximación de Korthikanti et al. (2022): ~34·s·b·h bytes por capa sin recalcular, sin contar la atención s² | Korthikanti et al. (2022) approximation: ~34·s·b·h bytes per layer without recomputation, excluding the s² attention term
    return capas * factor * seq * batch * hidden * bytes_ / 2 / 1e9
print("activations, 32 layers, seq 8192, batch 1, hidden 4096: %.1f GB" % activaciones_gb(32, 8192, 1, 4096))
