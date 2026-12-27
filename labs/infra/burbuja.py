# Burbuja del paralelismo de tuberías: fracción de tiempo ociosa | Pipeline-parallel bubble: fraction of idle time
def burbuja(p, m, v=1):
    # p etapas, m microlotes, v etapas virtuales por GPU (1F1B intercalado) | p stages, m microbatches, v virtual stages per GPU (interleaved 1F1B)
    return (p - 1) / (v * m + p - 1)
for p, m, v in [(4, 4, 1), (4, 16, 1), (4, 64, 1), (8, 16, 1), (8, 16, 4)]:
    print("p=%d m=%-3d v=%d  bubble = %4.1f%%" % (p, m, v, 100 * burbuja(p, m, v)))
