# RL síncrono frente a asíncrono: las respuestas largas dejan GPUs paradas | Synchronous vs asynchronous RL: long answers leave GPUs idle
import random
random.seed(0)
def longitudes(n):  # longitudes de respuesta con cola larga, como en razonamiento | answer lengths with a long tail, as in reasoning
    return [min(int(random.lognormvariate(7, 0.8)), 32768) for _ in range(n)]

lote, pasos = 256, 50
total_sync = util = 0
for _ in range(pasos):
    L = longitudes(lote)
    total_sync += max(L)                 # el paso espera a la respuesta más larga | the step waits for the longest answer
    util += sum(L) / (lote * max(L))     # fracción de huecos ocupados | fraction of slots in use
print("sync:  mean length %.0f tokens, step waits for max; generator utilisation %.0f%%" % (sum(longitudes(10000)) / 10000, 100 * util / pasos))

# Asíncrono: cada hueco empieza otra respuesta en cuanto termina la suya | Asynchronous: each slot starts a new answer as soon as its own finishes
huecos = [0] * lote
terminadas = []
while len(terminadas) < lote * pasos:
    i = min(range(lote), key=lambda j: huecos[j])
    huecos[i] += longitudes(1)[0]; terminadas.append(huecos[i])
terminadas.sort()
t_async = terminadas[lote * pasos - 1]
print("async: same %d answers in %.0f%% of the synchronous time" % (lote * pasos, 100 * t_async / total_sync))
print("        price: answers are generated with weights that may be 1 or more steps old (off-policy)")
