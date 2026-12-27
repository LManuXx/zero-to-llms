%f Revisado en diciembre de 2026 · PyTorch 2.16 · Referencias: AdamW, Muon, Moonshot, Kimi K2, Wen y otros (2025), WSD, μP.

!! El optimizador decide cómo se mueve cada peso a partir de los gradientes. AdamW sigue siendo el estándar. Muon, que «ortogonaliza» las actualizaciones de las matrices, se ha ganado un sitio en modelos grandes. Pero las mejoras de los optimizadores nuevos suelen ser menores de lo que se anuncia, y casi todo depende de ajustar bien el learning rate y su programación.

### AdamW en una línea

Adam guarda dos medias móviles por peso: la del gradiente (m, el «momento») y la de su cuadrado (v). Cada peso se mueve en la dirección de m dividido por √v, así que cada uno tiene su propio tamaño de paso. AdamW (Loshchilov y Hutter, 2017) separa el *weight decay* de esa división, y es lo que todo el mundo usa.

Valores de partida habituales para LLMs: β₁ = 0,9; β₂ = 0,95; *weight decay* 0,1; recorte del gradiente a norma 1,0. Cuesta 8 bytes extra por parámetro en FP32 (capítulo [[c5]]).

### Muon

Muon (Jordan y otros, 2024) trata cada matriz de pesos como una matriz, no como una lista de números. Calcula el momento del gradiente y, antes de aplicarlo, lo **ortogonaliza**: lo sustituye por la matriz ortogonal más cercana, que tiene la misma «dirección» pero todos sus valores singulares iguales a 1. Así ninguna dirección domina la actualización. La ortogonalización se aproxima con unas pocas iteraciones de **Newton-Schulz**, que son solo multiplicaciones de matrices.

Su implementación cabe en unas líneas; esta es la de `mini.py`:

```python
def ortogonalizar(G, pasos=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G / (G.norm() + 1e-7)
    if X.shape[0] > X.shape[1]: X = X.T
    for _ in range(pasos):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X  # (se traspone de vuelta si hacía falta)
```

- Se usa **solo para las matrices** de los bloques. Embeddings, cabeza de salida, normalizaciones y sesgos siguen con AdamW.
- Guarda un solo búfer (el momento), así que gasta menos memoria que AdamW.
- Moonshot (2025) lo escaló a modelos grandes añadiendo *weight decay* y escalando la actualización para que tenga el mismo tamaño que la de AdamW, de forma que se pueden reutilizar sus learning rates. Kimi K2 (1 billón de parámetros) se entrenó con una variante, MuonClip, que añade un recorte de los logits de la atención.

PyTorch incluye `torch.optim.Muon` desde la versión 2.9.

### Laboratorio: comparar bien

@@lab research/optimizadores.py

%ok Probado con PyTorch 2.16 en CPU (unos 3 minutos con 16 núcleos). Necesita `mini.py`.

@@out optimizadores

Cómo leerlo:

- **El learning rate importa más que el optimizador.** Con AdamW, pasar de 3e-3 a 1e-2 baja la pérdida de 1,97 a 1,78; cambiar a Muon con el mismo 3e-3 la baja a 1,87. Si solo hubiéramos probado 3e-3, el valor por defecto de `mini.py`, no habríamos visto que ajustar el learning rate de AdamW mejora más que cambiar de optimizador.
- **Comparando cada uno en su mejor learning rate,** Muon (1,668 con 1e-2) gana a AdamW (1,781 con 3e-2). Esa es la comparación justa, y a esta escala la ventaja es clara.
- **Cada optimizador tiene su óptimo:** AdamW sigue mejorando hasta 3e-2, Muon empeora a partir de 1e-2. Usar el mismo valor para los dos favorece a uno de ellos.
- **Programadores:** con un learning rate demasiado bajo (3e-3), el coseno es el peor porque empieza a bajarlo muy pronto; constante y WSD quedan casi igual, porque con 500 pasos y un pico bajo la fase final de WSD aporta poco. Con el learning rate bien ajustado, la bajada final suele marcar más diferencia.
- Dos semillas por punto es poco: es suficiente para estas diferencias grandes, no para las pequeñas (capítulo [[zabl]]).

### Lo que dicen las comparaciones cuidadosas

Wen y otros (2025) compararon diez optimizadores en modelos de 100 a 1.200 millones de parámetros, ajustando bien los hiperparámetros de **todos**. Encontraron que las mejoras anunciadas, de 1,4 a 2 veces más rápido que AdamW, se quedaban en mucho menos, y bajaban con el tamaño: unas **1,1 veces** en el modelo de 1.200 millones. Los optimizadores basados en matrices, como Muon o SOAP, eran los que más mejoraban. Las lecciones generales:

1. **Ajusta a todos por igual.** Los hiperparámetros óptimos de un optimizador no lo son para otro.
2. **Compara al final del entrenamiento,** no a mitad: las curvas se cruzan.
3. **Compara a varias escalas** y con varias proporciones de datos por parámetro.

### El programador del learning rate

| Programador | Forma | Ventaja |
|---|---|---|
| **Coseno** | Calentamiento y bajada suave hasta casi cero | El clásico; hay que fijar la duración de antemano |
| **WSD** (*warmup-stable-decay*) | Calentamiento, meseta larga y bajada corta al final (10–20%) | Se puede alargar el entrenamiento, y sacar modelos intermedios haciendo solo la bajada |
| **Constante** | Sin bajada | Peor resultado final: la bajada es la que da la mejora |

Hägele y otros (2024) mostraron que WSD con una bajada final corta iguala al coseno, y permite estudiar leyes de escala con un único entrenamiento largo y varias bajadas desde puntos intermedios. MiniCPM lo popularizó, y hoy es habitual (también lo usan los laboratorios de este libro).

### Transferir el learning rate entre tamaños: μP

Con la parametrización estándar, el learning rate óptimo **cambia** con la anchura del modelo: lo que funciona en uno de 100 millones puede hacer diverger uno de 10.000 millones. **μP** (Yang y otros, 2022) cambia la inicialización y los learning rates por capa según la anchura, de forma que el óptimo se mantiene. Así se ajustan los hiperparámetros en un modelo pequeño y se transfieren al grande. Muchos laboratorios usan μP o variantes; otros ajustan leyes de escala para el learning rate y el tamaño de lote (capítulo [[zpre]]).

### Ejercicios

?? ¿Por qué Muon no se usa para los embeddings? || Porque una tabla de embeddings no actúa como una transformación lineal sobre un vector oculto: cada fila es un vector independiente que solo se actualiza cuando aparece su token. Ortogonalizar mezclaría filas sin relación.
?? Un artículo compara su optimizador con AdamW a mitad del entrenamiento y saca un 20% de ventaja. ¿Qué objetas? || Que hay que comparar al final: con programadores distintos, las curvas pueden cruzarse, y la bajada final de AdamW puede cerrar la diferencia.
?? Entrenas con WSD durante 100.000 pasos y quieres un modelo «terminado» a los 60.000 para evaluarlo. ¿Cómo lo haces sin repetir todo? || Desde el checkpoint de la meseta en el paso 60.000, haces una bajada corta (por ejemplo, 6.000 a 12.000 pasos) aparte. El entrenamiento principal sigue desde el mismo checkpoint sin bajada.

### Fuentes

- Kingma y Ba, [Adam](https://arxiv.org/abs/1412.6980) (2014); Loshchilov y Hutter, [AdamW](https://arxiv.org/abs/1711.05101) (2017).
- Jordan y otros, [Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/) (2024).
- Liu y otros, [Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982) (2025); Kimi Team, [Kimi K2](https://arxiv.org/abs/2507.20534) (2025).
- Wen y otros, [Fantastic Pretraining Optimizers and Where to Find Them](https://arxiv.org/abs/2509.02046) (2025); Vyas y otros, [SOAP](https://arxiv.org/abs/2409.11321) (2024).
- Hu y otros, [MiniCPM](https://arxiv.org/abs/2404.06395) (2024); Hägele y otros, [Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations](https://arxiv.org/abs/2405.18392) (2024).
- Yang y otros, [Tensor Programs V (μP)](https://arxiv.org/abs/2203.03466) (2022).
=====EN=====
%f Reviewed in December 2026 · PyTorch 2.16 · References: AdamW, Muon, Moonshot, Kimi K2, Wen et al. (2025), WSD, μP.

!! The optimizer decides how each weight moves based on the gradients. AdamW is still the standard. Muon, which "orthogonalizes" the matrix updates, has earned a place in large models. But the gains of new optimizers are usually smaller than advertised, and almost everything depends on tuning the learning rate and its schedule well.

### AdamW in one line

Adam keeps two moving averages per weight: that of the gradient (m, the "momentum") and that of its square (v). Each weight moves in the direction of m divided by √v, so each has its own step size. AdamW (Loshchilov and Hutter, 2017) separates weight decay from that division, and is what everyone uses.

Usual starting values for LLMs: β₁ = 0.9; β₂ = 0.95; weight decay 0.1; gradient clipping at norm 1.0. It costs 8 extra bytes per parameter in FP32 (chapter [[c5]]).

### Muon

Muon (Jordan et al., 2024) treats each weight matrix as a matrix, not as a list of numbers. It computes the gradient's momentum and, before applying it, **orthogonalizes** it: it replaces it with the nearest orthogonal matrix, which has the same "direction" but all its singular values equal to 1. That way no direction dominates the update. The orthogonalization is approximated with a few **Newton-Schulz** iterations, which are just matrix multiplications.

Its implementation fits in a few lines; this is the one in `mini.py`:

```python
def ortogonalizar(G, pasos=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G / (G.norm() + 1e-7)
    if X.shape[0] > X.shape[1]: X = X.T
    for _ in range(pasos):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X  # (transposed back if needed)
```

- It is used **only for the matrices** in the blocks. Embeddings, output head, normalizations and biases stay on AdamW.
- It keeps a single buffer (the momentum), so it uses less memory than AdamW.
- Moonshot (2025) scaled it to large models by adding weight decay and scaling the update to have the same size as AdamW's, so that AdamW learning rates can be reused. Kimi K2 (1 trillion parameters) was trained with a variant, MuonClip, which adds clipping of the attention logits.

PyTorch has included `torch.optim.Muon` since version 2.9.

### Lab: comparing fairly

@@lab research/optimizadores.py

%ok Tested with PyTorch 2.16 on CPU (about 3 minutes with 16 cores). It needs `mini.py`.

@@out optimizadores

How to read it:

- **The learning rate matters more than the optimizer.** With AdamW, going from 3e-3 to 1e-2 lowers the loss from 1.97 to 1.78; switching to Muon at the same 3e-3 lowers it to 1.87. Had we only tried 3e-3, `mini.py`'s default, we wouldn't have seen that tuning AdamW's learning rate helps more than switching optimizer.
- **Comparing each at its best learning rate,** Muon (1.668 at 1e-2) beats AdamW (1.781 at 3e-2). That's the fair comparison, and at this scale the advantage is clear.
- **Each optimizer has its own optimum:** AdamW keeps improving up to 3e-2, Muon gets worse beyond 1e-2. Using the same value for both favours one of them.
- **Schedules:** with too low a learning rate (3e-3), cosine is the worst because it starts lowering it very early; constant and WSD end up almost the same, because with 500 steps and a low peak WSD's final phase adds little. With a well-tuned learning rate, the final decay usually makes more of a difference.
- Two seeds per point is few: enough for these large differences, not for small ones (chapter [[zabl]]).

### What careful comparisons say

Wen et al. (2025) compared ten optimizers on models from 100 to 1,200 million parameters, tuning the hyperparameters of **all** of them properly. They found that the advertised gains, 1.4 to 2 times faster than AdamW, were much smaller, and shrank with size: about **1.1 times** for the 1,200-million model. Matrix-based optimizers, such as Muon or SOAP, gave the largest gains. The general lessons:

1. **Tune everyone equally.** One optimizer's optimal hyperparameters aren't another's.
2. **Compare at the end of training,** not halfway: the curves cross.
3. **Compare at several scales** and with several data-per-parameter ratios.

### The learning-rate schedule

| Schedule | Shape | Advantage |
|---|---|---|
| **Cosine** | Warm-up and a smooth decay to near zero | The classic; the duration must be fixed in advance |
| **WSD** (*warmup-stable-decay*) | Warm-up, a long plateau and a short decay at the end (10–20%) | Training can be extended, and intermediate models obtained by doing just the decay |
| **Constant** | No decay | Worse final result: the decay is what brings the gain |

Hägele et al. (2024) showed that WSD with a short final decay matches cosine, and lets you study scaling laws with a single long run and several decays from intermediate points. MiniCPM popularized it, and today it's common (the labs in this book use it too).

### Transferring the learning rate across sizes: μP

With the standard parametrization, the optimal learning rate **changes** with model width: what works for a 100-million model can make a 10-billion one diverge. **μP** (Yang et al., 2022) changes the initialization and per-layer learning rates according to width, so that the optimum stays put. That way hyperparameters are tuned on a small model and transferred to the large one. Many labs use μP or variants; others fit scaling laws for the learning rate and batch size (chapter [[zpre]]).

### Exercises

?? Why isn't Muon used for the embeddings? || Because an embedding table doesn't act as a linear transformation on a hidden vector: each row is an independent vector that is only updated when its token appears. Orthogonalizing would mix unrelated rows.
?? A paper compares its optimizer with AdamW halfway through training and gets a 20% advantage. What do you object? || That you have to compare at the end: with different schedules the curves can cross, and AdamW's final decay can close the gap.
?? You train with WSD for 100,000 steps and want a "finished" model at 60,000 to evaluate it. How do you do it without repeating everything? || From the plateau checkpoint at step 60,000, you run a short decay (for example, 6,000 to 12,000 steps) separately. The main run continues from the same checkpoint without decay.

### Sources

- Kingma and Ba, [Adam](https://arxiv.org/abs/1412.6980) (2014); Loshchilov and Hutter, [AdamW](https://arxiv.org/abs/1711.05101) (2017).
- Jordan et al., [Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/) (2024).
- Liu et al., [Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982) (2025); Kimi Team, [Kimi K2](https://arxiv.org/abs/2507.20534) (2025).
- Wen et al., [Fantastic Pretraining Optimizers and Where to Find Them](https://arxiv.org/abs/2509.02046) (2025); Vyas et al., [SOAP](https://arxiv.org/abs/2409.11321) (2024).
- Hu et al., [MiniCPM](https://arxiv.org/abs/2404.06395) (2024); Hägele et al., [Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations](https://arxiv.org/abs/2405.18392) (2024).
- Yang et al., [Tensor Programs V (μP)](https://arxiv.org/abs/2203.03466) (2022).
