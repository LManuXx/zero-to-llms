# ¿Cada cuánto guardar? Aproximación de Young (1974) | How often to save? Young's (1974) approximation
import math
def intervalo(C, M):
    # C: segundos que cuesta guardar; M: tiempo medio entre fallos de todo el trabajo | C: seconds to save; M: mean time between failures of the whole job
    return math.sqrt(2 * C * M)
def desperdicio(t, C, M):
    # tiempo guardando + trabajo perdido de media al fallar (medio intervalo) | time spent saving + average work lost on failure (half an interval)
    return C / t + t / (2 * M)
for C, M in [(60, 3 * 3600), (60, 24 * 3600), (600, 3 * 3600)]:
    t = intervalo(C, M)
    print("save %3ds, failure every %2dh -> every %4.1f min, waste %4.1f%%" % (C, M // 3600, t / 60, 100 * desperdicio(t, C, M)))
