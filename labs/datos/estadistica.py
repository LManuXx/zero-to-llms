# ¿Es real la diferencia entre dos modelos? Errores estándar, bootstrap y pruebas pareadas | Is the difference between two models real? Standard errors, bootstrap and paired tests
import numpy as np
from scipy import stats
rng = np.random.default_rng(0)
n = 500  # preguntas del examen | questions in the benchmark
dificultad = rng.normal(0, 1.5, n)  # las mismas preguntas para los dos modelos | the same questions for both models
def responder(habilidad):
    return (rng.random(n) < 1 / (1 + np.exp(-(habilidad - dificultad)))).astype(int)
a, b = responder(0.30), responder(0.20)  # A es algo mejor de verdad | A is truly a bit better
verdad = lambda h: (1 / (1 + np.exp(-(h - dificultad)))).mean()  # precisión esperada | expected accuracy
print("true expected accuracy: A %.1f%%, B %.1f%%" % (100 * verdad(0.30), 100 * verdad(0.20)))
print("measured accuracy A = %.1f%%, B = %.1f%%, difference %.1f points" % (100 * a.mean(), 100 * b.mean(), 100 * (a.mean() - b.mean())))

# 1. Error estándar de cada modelo | 1. Standard error of each model
for nombre, x in (("A", a), ("B", b)):
    se = np.sqrt(x.mean() * (1 - x.mean()) / n)
    print("%s: %.1f%% ± %.1f (95%% CI)" % (nombre, 100 * x.mean(), 100 * 1.96 * se))

# 2. Bootstrap de la diferencia, pareado: se remuestrean preguntas | 2. Bootstrap of the difference, paired: resample questions
dif = stats.bootstrap(((a - b).astype(float),), np.mean, n_resamples=10000, random_state=0).confidence_interval
print("paired bootstrap 95%% CI of the difference: [%.1f, %.1f] points" % (100 * dif.low, 100 * dif.high))

# 3. Prueba de McNemar: solo cuentan las preguntas en que discrepan | 3. McNemar test: only the questions where they disagree count
solo_a, solo_b = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
p = stats.binomtest(solo_a, solo_a + solo_b, 0.5).pvalue
print("only A right: %d, only B right: %d, McNemar exact p = %.3f" % (solo_a, solo_b, p))

# 4. ¿Cuántas preguntas harían falta? | 4. How many questions would be needed?
for d in (0.05, 0.02, 0.01):
    print("to detect %.0f points at ~60%% accuracy (unpaired, 95%%/80%%): ~%d questions" % (100 * d, int(2 * (1.96 + 0.84) ** 2 * 0.6 * 0.4 / d ** 2)))
