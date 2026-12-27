%f Revisado en diciembre de 2026 · PyTorch 2.16 · Cifras de fallos del artículo de Llama 3 (Meta, 2024).

!! A gran escala, que algo falle no es la excepción: es lo normal. Un entrenamiento sano es el que detecta el fallo rápido, sabe si es del hardware o del propio entrenamiento, y vuelve a estar en marcha en minutos.

### Cuánto falla

Meta publicó el registro de 54 días del preentrenamiento de Llama 3 405B en hasta 16.384 H100:

- **466 interrupciones**: 47 planificadas (mantenimiento, cambios de configuración) y **419 inesperadas**.
- Alrededor del **78%** de las inesperadas se atribuyeron a problemas de hardware confirmados o sospechados.
- Las GPUs fueron la primera causa (un 30,1%), seguidas de la memoria HBM3 (un 17,2%).
- Aun así, mantuvieron **más del 90%** de tiempo efectivo de entrenamiento.

Es más o menos un fallo cada tres horas. La aritmética lo explica: si cada GPU falla de media una vez cada pocos años, con miles de ellas el trabajo entero falla cada pocas horas.

### Dos familias de fallos

| | Fallos de la infraestructura | Fallos del entrenamiento |
|---|---|---|
| Ejemplos | GPU caída, error de memoria, enlace de red, nodo colgado | Pérdida que se dispara, NaN, divergencia lenta |
| Síntoma | El trabajo se cuelga o muere | El trabajo sigue, pero el modelo se estropea |
| Respuesta | Sacar el nodo, reanudar desde el último checkpoint | Saltarse lotes, volver atrás y cambiar algo |

**El fallo silencioso** es el peor de los dos mundos: una GPU que calcula mal sin dar error (*silent data corruption*). Se detecta comparando resultados, por ejemplo repitiendo un mismo cálculo en GPUs distintas, o vigilando que todas las réplicas de DP tengan los mismos pesos.

### Reanudar rápido

El tiempo perdido por fallo es: detectarlo + reiniciar + cargar el checkpoint + rehacer el trabajo desde el último guardado. Se ataca cada parte:

- **Detectar:** un *timeout* razonable en las colectivas (minutos, no horas) y un vigilante que mata el trabajo si no avanza.
- **Reiniciar:** relanzar automáticamente sin el nodo malo (`--requeue` en Slurm, nodos de repuesto preparados).
- **Cargar:** checkpoints en almacenamiento rápido, o en la memoria de otros nodos.
- **Rehacer:** checkpoints más frecuentes, que el guardado asíncrono abarata (capítulo [[xalm]]).

`torchrun` puede reiniciar los procesos por sí solo (`--max-restarts`) y, en modo elástico (`--nnodes=MIN:MAX`), seguir con menos nodos. Esto obliga a que el código sepa cambiar de reparto y ajustar el lote. Hay librerías que van más allá, como **torchft**, que permite reemplazar réplicas de DP sin parar las demás.

### Vigilar el entrenamiento

Lo que conviene registrar en cada paso, o cada pocos pasos:

| Señal | Qué indica |
|---|---|
| Pérdida de entrenamiento | La salud general; cualquier salto merece una mirada |
| Norma del gradiente | Sube antes que la pérdida cuando algo va mal |
| Learning rate | Comprobar que el programador hace lo que crees |
| Tokens por segundo y MFU | Rendimiento; una caída indica un nodo lento |
| Normas de pesos y activaciones por capa | Valores que crecen sin parar anticipan inestabilidad |
| Pérdida de validación y evaluaciones periódicas | Si el modelo aprende lo que quieres (capítulo [[yest]]) |

### Picos de pérdida

Un **pico** es una subida brusca de la pérdida. A veces se recupera sola; a veces el modelo diverge. Causas típicas: un lote con datos raros, un learning rate demasiado alto, *logits* de la atención que crecen sin control o problemas numéricos en precisión baja.

Defensas, de la más barata a la más cara:

1. **Recortar el gradiente** (*gradient clipping*) a una norma máxima, normalmente 1,0.
2. **Saltarse el lote** si la pérdida o la norma del gradiente se salen mucho de lo habitual.
3. **Volver a un checkpoint anterior** y saltarse los datos problemáticos, o bajar el learning rate.
4. **Cambios de arquitectura** que reducen los picos: QK-norm (normalizar consultas y claves antes de la atención), *z-loss* sobre los logits de salida, y una buena inicialización (capítulo [[zarq]]).

@@lab infra/vigia.py

%ok Probado con PyTorch 2.16 en CPU.

@@out vigia

El vigilante detecta el lote corrupto (pérdida de 2.000 millones) y el NaN, se los salta, y el modelo termina sano. Sin él, el NaN habría pasado a todos los pesos en un solo paso. Las últimas líneas muestran por qué los fallos son lo normal a gran escala: con 16.384 GPUs que fallen cada una una vez cada 5 años, el trabajo entero falla cada 2,7 horas, como en Llama 3.

!n El umbral del laboratorio (media más 6 desviaciones) es un ejemplo. En la práctica se ajusta con los datos de tu entrenamiento. Y saltarse lotes no arregla un problema de fondo: si los picos se repiten, hay que buscar la causa.

### El cuaderno de bitácora

Los equipos que entrenan modelos grandes mantienen un registro de todo lo que pasa: cada fallo, cada reinicio, cada cambio de configuración y su porqué. Meta publicó el de OPT-175B (2022), y leerlo es una de las mejores formas de ver cómo es un entrenamiento real: decenas de reinicios, cambios de learning rate a mitad de camino y nodos defectuosos.

### Ejercicios

?? Tu trabajo usa 4.096 GPUs y cada una falla de media una vez cada 4 años. ¿Cada cuánto falla el trabajo entero? || 4 × 365 × 24 / 4.096 ≈ 8,6 horas.
?? La pérdida sube de golpe en el paso 50.000, pero la norma del gradiente llevaba creciendo desde el 48.000. ¿Qué haces? || Volver a un checkpoint anterior al 48.000 y cambiar algo: bajar el learning rate, saltarse esos datos o, a más largo plazo, añadir QK-norm o z-loss.
?? Las réplicas de DP deberían tener pesos idénticos, pero una se ha desviado. ¿Qué sospechas? || Corrupción silenciosa de datos en una GPU de esa réplica. Hay que identificar la GPU, sacarla y volver a un checkpoint anterior a la desviación.

### Fuentes

- Meta, [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) (2024), sección de fiabilidad de la infraestructura.
- Zhang y otros, [OPT: Open Pre-trained Transformer Language Models](https://arxiv.org/abs/2205.01068) (2022), y su [cuaderno de bitácora](https://github.com/facebookresearch/metaseq/tree/main/projects/OPT/chronicles).
- Wortsman y otros, [Small-scale proxies for large-scale Transformer training instabilities](https://arxiv.org/abs/2309.14322) (2023): QK-norm, z-loss y picos.
- [torchrun](https://docs.pytorch.org/docs/stable/elastic/run.html) y [torchft](https://github.com/meta-pytorch/torchft).
=====EN=====
%f Reviewed in December 2026 · PyTorch 2.16 · Failure figures from the Llama 3 paper (Meta, 2024).

!! At large scale, something failing isn't the exception: it's normal. A healthy training run is one that detects the failure fast, knows whether it's the hardware or the training itself, and is up and running again in minutes.

### How often things fail

Meta published the 54-day log of Llama 3 405B pre-training on up to 16,384 H100s:

- **466 interruptions**: 47 planned (maintenance, configuration changes) and **419 unexpected**.
- Around **78%** of the unexpected ones were attributed to confirmed or suspected hardware problems.
- GPUs were the top cause (30.1%), followed by HBM3 memory (17.2%).
- Even so, they kept **more than 90%** effective training time.

That's roughly one failure every three hours. The arithmetic explains it: if each GPU fails on average once every few years, with thousands of them the whole job fails every few hours.

### Two families of failures

| | Infrastructure failures | Training failures |
|---|---|---|
| Examples | GPU down, memory error, network link, hung node | Loss that shoots up, NaN, slow divergence |
| Symptom | The job hangs or dies | The job continues, but the model gets ruined |
| Response | Remove the node, resume from the last checkpoint | Skip batches, roll back and change something |

**Silent failure** is the worst of both worlds: a GPU that computes wrongly without raising an error (*silent data corruption*). It is detected by comparing results, for example repeating the same computation on different GPUs, or checking that all DP replicas have the same weights.

### Resuming fast

The time lost per failure is: detecting it + restarting + loading the checkpoint + redoing the work since the last save. You attack each part:

- **Detect:** a reasonable *timeout* on collectives (minutes, not hours) and a watchdog that kills the job if it stops making progress.
- **Restart:** relaunch automatically without the bad node (`--requeue` in Slurm, spare nodes ready).
- **Load:** checkpoints on fast storage, or in other nodes' memory.
- **Redo:** more frequent checkpoints, made cheaper by asynchronous saving (chapter [[xalm]]).

`torchrun` can restart the processes on its own (`--max-restarts`) and, in elastic mode (`--nnodes=MIN:MAX`), carry on with fewer nodes. This requires the code to know how to reshard and adjust the batch. Some libraries go further, such as **torchft**, which lets you replace DP replicas without stopping the others.

### Watching the training

What's worth logging every step, or every few steps:

| Signal | What it tells you |
|---|---|
| Training loss | Overall health; any jump deserves a look |
| Gradient norm | Rises before the loss when something is going wrong |
| Learning rate | Check that the scheduler does what you think |
| Tokens per second and MFU | Performance; a drop points to a slow node |
| Per-layer weight and activation norms | Values that keep growing foreshadow instability |
| Validation loss and periodic evaluations | Whether the model learns what you want (chapter [[yest]]) |

### Loss spikes

A **spike** is a sudden rise in the loss. Sometimes it recovers by itself; sometimes the model diverges. Typical causes: a batch with odd data, a learning rate that's too high, attention *logits* growing out of control, or numerical problems in low precision.

Defences, from cheapest to most expensive:

1. **Gradient clipping** to a maximum norm, usually 1.0.
2. **Skip the batch** if the loss or gradient norm are far outside the usual range.
3. **Roll back to an earlier checkpoint** and skip the problematic data, or lower the learning rate.
4. **Architecture changes** that reduce spikes: QK-norm (normalizing queries and keys before attention), *z-loss* on the output logits, and good initialization (chapter [[zarq]]).

@@lab infra/vigia.py

%ok Tested with PyTorch 2.16 on CPU.

@@out vigia

The watchdog detects the corrupted batch (a loss of 2 billion) and the NaN, skips them, and the model ends up healthy. Without it, the NaN would have spread to every weight in a single step. The last lines show why failures are normal at large scale: with 16,384 GPUs that each fail once every 5 years, the whole job fails every 2.7 hours, as with Llama 3.

!n The lab's threshold (mean plus 6 standard deviations) is an example. In practice it is tuned with your own training data. And skipping batches doesn't fix an underlying problem: if spikes keep happening, you need to find the cause.

### The logbook

Teams training large models keep a log of everything that happens: every failure, every restart, every configuration change and why. Meta published the one for OPT-175B (2022), and reading it is one of the best ways to see what a real training run is like: dozens of restarts, learning-rate changes midway and faulty nodes.

### Exercises

?? Your job uses 4,096 GPUs and each fails on average once every 4 years. How often does the whole job fail? || 4 × 365 × 24 / 4,096 ≈ 8.6 hours.
?? The loss jumps suddenly at step 50,000, but the gradient norm had been growing since 48,000. What do you do? || Roll back to a checkpoint before 48,000 and change something: lower the learning rate, skip that data or, longer term, add QK-norm or z-loss.
?? DP replicas should have identical weights, but one has drifted. What do you suspect? || Silent data corruption on a GPU in that replica. Identify the GPU, remove it and roll back to a checkpoint from before the drift.

### Sources

- Meta, [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) (2024), infrastructure reliability section.
- Zhang et al., [OPT: Open Pre-trained Transformer Language Models](https://arxiv.org/abs/2205.01068) (2022), and its [logbook](https://github.com/facebookresearch/metaseq/tree/main/projects/OPT/chronicles).
- Wortsman et al., [Small-scale proxies for large-scale Transformer training instabilities](https://arxiv.org/abs/2309.14322) (2023): QK-norm, z-loss and spikes.
- [torchrun](https://docs.pytorch.org/docs/stable/elastic/run.html) and [torchft](https://github.com/meta-pytorch/torchft).
