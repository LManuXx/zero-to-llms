# Generar y verificar: de un «modelo» que acierta a veces a un conjunto de datos limpio | Generate and verify: from a "model" that is sometimes right to a clean dataset
import random
random.seed(0)
preguntas = [(random.randint(10, 999), random.randint(10, 999)) for _ in range(1000)]
dificultad = [random.random() for _ in preguntas]  # cada pregunta tiene su dificultad | each question has its own difficulty

def modelo(i):  # acierta con más probabilidad en las fáciles | more likely right on the easy ones
    a, b = preguntas[i]
    return a * b if random.random() > dificultad[i] else a * b + random.choice([-10, -1, 1, 100])

for k in (1, 4, 16):
    datos = []
    for i, (a, b) in enumerate(preguntas):
        for _ in range(k):
            r = modelo(i)
            if r == a * b:  # el verificador: aquí basta con multiplicar | the verifier: here, just multiply
                datos.append((i, r)); break
    duras = sum(dificultad[i] > 0.8 for i, _ in datos)
    print("k=%2d samples per question -> %4d verified examples (%d of the %d hardest)" % (k, len(datos), duras, sum(d > 0.8 for d in dificultad)))
print("without verifying, k=1: %.0f%% of examples would be wrong" % (100 * sum(modelo(i) != a * b for i, (a, b) in enumerate(preguntas)) / 1000))
