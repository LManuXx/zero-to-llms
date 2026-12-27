%f Revisado en diciembre de 2026 · SciPy 1.18 · lm-evaluation-harness 0.4.13 · lighteval 0.13 · inspect_ai 0.3.

!! Una cifra de un examen no es un hecho: es una medida con ruido, que depende de cómo se formule la pregunta, de cómo se lea la respuesta y de si el modelo ya había visto el examen. Evaluar bien es dar intervalos de confianza, comparar de forma pareada, fijar el formato y vigilar la contaminación.

### Qué se puede medir

| Formato | Cómo se puntúa | Ventaja | Problema |
|---|---|---|---|
| Opción múltiple por verosimilitud | Se elige la opción a la que el modelo da más probabilidad | Barato; da señal en modelos pequeños y sin ajustar | No es como se usa el modelo de verdad |
| Opción múltiple generativa | El modelo escribe la letra | Como se usa de verdad | Los modelos pequeños no siguen el formato |
| Respuesta libre con comprobación | Se compara con la solución (número, código con tests) | Objetivo | Solo para tareas verificables |
| Respuesta libre con juez | Otro modelo puntúa (capítulo [[yjue]]) | Sirve para casi todo | Sesgos del juez |
| Agentes | Se mide si completa una tarea en un entorno (capítulo [[yage]]) | Lo más realista | Caro y con mucha varianza |

**El formato importa mucho.** Las preguntas de opción múltiple se pueden presentar como *cloze* (se puntúa cada respuesta como continuación del texto) o con letras (A, B, C, D). Los modelos pequeños o al principio del entrenamiento solo dan señal con la primera; los grandes, con la segunda. OLMES (Gu y otros, 2024) propone fijar todos estos detalles para que las cifras sean comparables. Sclar y otros (2023) mostraron que cambios de formato sin importancia, como los separadores o los espacios, podían mover la precisión de un mismo modelo hasta 76 puntos.

### Ruido: cuánto se puede fiar uno de una cifra

Un examen de n preguntas con precisión p tiene un error estándar de √(p(1 − p)/n). Con 500 preguntas y p ≈ 55%, el intervalo de confianza al 95% es de **±4,4 puntos**. Muchas tablas comparan modelos que se diferencian en 1 o 2 puntos sin dar este dato.

@@lab datos/estadistica.py

%ok Probado con SciPy 1.18 y NumPy 2.5.

@@out estadistica

Lo que enseña:

1. A es mejor que B de verdad (55,9% frente a 54,2% esperados), pero en esta medida la diferencia sale de 0,8 puntos, y cada modelo tiene ±4,4 de margen.
2. **Comparar pareado** (las mismas preguntas para los dos) es más preciso: el bootstrap remuestrea preguntas, no modelos. Aun así, el intervalo de la diferencia (−4,2 a 5,8) incluye el cero.
3. **McNemar** solo usa las preguntas en las que los modelos discrepan (84 frente a 80): p = 0,82, nada concluyente.
4. Para detectar con fiabilidad diferencias de 2 puntos harían falta unas 9.400 preguntas, y de 1 punto, más de 37.000. Comparar de forma pareada reduce bastante estas cifras, porque las preguntas compartidas se cancelan.

Miller (2024) recomienda dar siempre el error estándar, agrupar las preguntas que no son independientes (varias sobre el mismo texto) y comparar de forma pareada.

**Más fuentes de ruido.** El orden de las respuestas, la semilla del muestreo si se genera con temperatura, y la propia semilla del entrenamiento: dos modelos entrenados igual con semillas distintas no puntúan igual (capítulo [[zabl]]). Para modelos razonadores, se suele dar la media de varias muestras por pregunta.

### Elegir exámenes que den señal

Durante el preentrenamiento interesa saber pronto si un cambio mejora el modelo. FineWeb eligió las tareas para sus ablaciones con criterios explícitos: que la puntuación **suba de forma monótona** con el entrenamiento, que tenga **poco ruido** entre semillas, que esté **por encima del azar** desde pronto y que **ordene** los modelos de forma consistente. Muchos exámenes famosos no cumplen esto en modelos pequeños: dan resultados al azar hasta que el modelo es grande.

**Exámenes saturados.** Cuando los mejores modelos sacan más del 90%, el examen deja de distinguir. Se crean versiones más difíciles: MMLU-Pro (10 opciones y preguntas más difíciles), GPQA Diamond (198 preguntas de ciencia de nivel de doctorado) o Humanity's Last Exam (2025).

### Contaminación

Si las preguntas del examen estaban en los datos de entrenamiento, la cifra mide memoria, no capacidad. Formas de contaminación, de más a menos fácil de detectar:

- **Directa:** las preguntas, tal cual, en los datos.
- **Derivada:** reformuladas, traducidas o comentadas en un foro.
- **Temporal:** el examen se publicó antes de la fecha de corte de los datos.

Angulo y otros (2026) proponen clasificarlas según qué medida las evita, y recomiendan publicar con cada cifra qué medidas se aplicaron, aceptando «desconocido» como respuesta válida.

Defensas:

- **Descontaminar** los datos buscando n-gramas largos de los exámenes (capítulo [[yded]]). Detecta la directa, no la derivada.
- **Cadenas canario:** algunos exámenes incluyen un identificador único para que quien entrene pueda buscarlo y excluirlo.
- **Exámenes con fecha:** LiveCodeBench usa problemas publicados después de la fecha de corte del modelo.
- **Conjuntos privados** que nunca se publican.
- **Perturbar:** cambiar números o nombres en las preguntas. Si la precisión cae mucho, había memoria.

### Herramientas

- **lm-evaluation-harness** (EleutherAI): cientos de tareas; el estándar para modelos base.
- **lighteval** (Hugging Face): el usado en las ablaciones de FineWeb; rápido y con muchas tareas multilingües.
- **inspect_ai** (UK AI Security Institute): pensado para evaluaciones con generación, herramientas y agentes.

Las cifras de herramientas distintas para el mismo examen pueden no coincidir. Al comparar, usa la misma herramienta, versión, formato y número de ejemplos en el *prompt*.

### Ejercicios

?? Un examen tiene 200 preguntas y tu modelo saca un 70%. ¿Cuál es el intervalo de confianza al 95%? || √(0,7 × 0,3 / 200) ≈ 0,032; × 1,96 ≈ ±6,4 puntos. El intervalo va del 63,6% al 76,4%.
?? Dos modelos aciertan las mismas 450 de 500 preguntas, y cada uno acierta 10 que el otro falla. ¿Hay diferencia? || No: McNemar con 10 frente a 10 da p = 1. Ambos tienen exactamente la misma precisión.
?? Tu modelo saca un 85% en un examen de programación de 2023 y un 40% en problemas parecidos de 2026. ¿Qué sospechas? || Contaminación del examen de 2023, o al menos que se parezca mucho a los datos de entrenamiento. Los problemas posteriores a la fecha de corte dan una medida más fiable.

### Fuentes

- Miller, [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640) (2024).
- Gu y otros, [OLMES](https://arxiv.org/abs/2406.08446) (2024).
- Sclar y otros, [Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design](https://arxiv.org/abs/2310.11324) (2023).
- Angulo y otros, [Benchmark Contamination: A Taxonomy Organized by Defeated Mitigation](https://arxiv.org/abs/2608.29463) (2026).
- Jain y otros, [LiveCodeBench](https://arxiv.org/abs/2403.07974) (2024); Phan y otros, [Humanity's Last Exam](https://arxiv.org/abs/2501.14249) (2025).
- Penedo y otros, [The FineWeb Datasets](https://arxiv.org/abs/2406.17557) (2024), sección sobre la elección de tareas.
- [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness), [lighteval](https://github.com/huggingface/lighteval) e [inspect_ai](https://github.com/UKGovernmentBEIS/inspect_ai).
=====EN=====
%f Reviewed in December 2026 · SciPy 1.18 · lm-evaluation-harness 0.4.13 · lighteval 0.13 · inspect_ai 0.3.

!! A benchmark score isn't a fact: it's a noisy measurement, which depends on how the question is phrased, how the answer is read and whether the model had already seen the test. Evaluating well means giving confidence intervals, comparing in a paired way, fixing the format and watching out for contamination.

### What can be measured

| Format | How it's scored | Advantage | Problem |
|---|---|---|---|
| Multiple choice by likelihood | The option the model gives the most probability is chosen | Cheap; gives a signal on small and base models | Not how the model is really used |
| Generative multiple choice | The model writes the letter | How it's really used | Small models don't follow the format |
| Free answer with checking | Compared with the solution (a number, code with tests) | Objective | Only for verifiable tasks |
| Free answer with a judge | Another model scores it (chapter [[yjue]]) | Works for almost anything | The judge's biases |
| Agents | Whether it completes a task in an environment (chapter [[yage]]) | The most realistic | Expensive and high-variance |

**Format matters a lot.** Multiple-choice questions can be presented as *cloze* (each answer is scored as a continuation of the text) or with letters (A, B, C, D). Small models, or models early in training, only give a signal with the first; large ones, with the second. OLMES (Gu et al., 2024) proposes fixing all these details so that numbers are comparable. Sclar et al. (2023) showed that unimportant format changes, such as separators or spaces, could move the same model's accuracy by up to 76 points.

### Noise: how far you can trust a number

A benchmark of n questions with accuracy p has a standard error of √(p(1 − p)/n). With 500 questions and p ≈ 55%, the 95% confidence interval is **±4.4 points**. Many tables compare models that differ by 1 or 2 points without giving this figure.

@@lab datos/estadistica.py

%ok Tested with SciPy 1.18 and NumPy 2.5.

@@out estadistica

What it shows:

1. A is genuinely better than B (55.9% against 54.2% expected), but in this measurement the difference comes out at 0.8 points, and each model has a ±4.4 margin.
2. **Paired comparison** (the same questions for both) is more precise: the bootstrap resamples questions, not models. Even so, the interval for the difference (−4.2 to 5.8) includes zero.
3. **McNemar** only uses the questions where the models disagree (84 against 80): p = 0.82, nothing conclusive.
4. To reliably detect 2-point differences you'd need about 9,400 questions, and for 1 point more than 37,000. Paired comparison reduces these numbers considerably, because the shared questions cancel out.

Miller (2024) recommends always giving the standard error, clustering questions that aren't independent (several about the same passage) and comparing in a paired way.

**More sources of noise.** The order of the answers, the sampling seed if generating with temperature, and the training seed itself: two models trained identically with different seeds don't score the same (chapter [[zabl]]). For reasoning models, the average over several samples per question is usually reported.

### Choosing benchmarks that give a signal

During pre-training you want to know early whether a change improves the model. FineWeb chose the tasks for its ablations with explicit criteria: that the score **rises monotonically** with training, that it has **little noise** across seeds, that it is **above chance** early on and that it **ranks** models consistently. Many famous benchmarks don't meet this for small models: they give random results until the model is large.

**Saturated benchmarks.** When the best models score over 90%, the benchmark stops distinguishing them. Harder versions are created: MMLU-Pro (10 options and harder questions), GPQA Diamond (198 PhD-level science questions) or Humanity's Last Exam (2025).

### Contamination

If the benchmark questions were in the training data, the score measures memory, not ability. Forms of contamination, from easiest to hardest to detect:

- **Direct:** the questions, verbatim, in the data.
- **Derivative:** rephrased, translated or discussed in a forum.
- **Temporal:** the benchmark was published before the data's cut-off date.

Angulo et al. (2026) propose classifying them by which measure prevents them, and recommend publishing with every score which measures were applied, accepting "unknown" as a valid answer.

Defences:

- **Decontaminate** the data by looking for long n-grams from the benchmarks (chapter [[yded]]). It catches direct contamination, not derivative.
- **Canary strings:** some benchmarks include a unique identifier so that whoever trains can search for it and exclude it.
- **Dated benchmarks:** LiveCodeBench uses problems published after the model's cut-off date.
- **Private sets** that are never published.
- **Perturbing:** changing numbers or names in the questions. If accuracy drops a lot, there was memorization.

### Tools

- **lm-evaluation-harness** (EleutherAI): hundreds of tasks; the standard for base models.
- **lighteval** (Hugging Face): the one used in the FineWeb ablations; fast and with many multilingual tasks.
- **inspect_ai** (UK AI Security Institute): designed for evaluations with generation, tools and agents.

Scores from different tools for the same benchmark may not match. When comparing, use the same tool, version, format and number of examples in the *prompt*.

### Exercises

?? A benchmark has 200 questions and your model scores 70%. What is the 95% confidence interval? || √(0.7 × 0.3 / 200) ≈ 0.032; × 1.96 ≈ ±6.4 points. The interval runs from 63.6% to 76.4%.
?? Two models get the same 450 of 500 questions right, and each gets 10 right that the other gets wrong. Is there a difference? || No: McNemar with 10 against 10 gives p = 1. Both have exactly the same accuracy.
?? Your model scores 85% on a 2023 programming benchmark and 40% on similar 2026 problems. What do you suspect? || Contamination of the 2023 benchmark, or at least that it closely resembles the training data. Problems after the cut-off date give a more reliable measurement.

### Sources

- Miller, [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640) (2024).
- Gu et al., [OLMES](https://arxiv.org/abs/2406.08446) (2024).
- Sclar et al., [Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design](https://arxiv.org/abs/2310.11324) (2023).
- Angulo et al., [Benchmark Contamination: A Taxonomy Organized by Defeated Mitigation](https://arxiv.org/abs/2608.29463) (2026).
- Jain et al., [LiveCodeBench](https://arxiv.org/abs/2403.07974) (2024); Phan et al., [Humanity's Last Exam](https://arxiv.org/abs/2501.14249) (2025).
- Penedo et al., [The FineWeb Datasets](https://arxiv.org/abs/2406.17557) (2024), section on task selection.
- [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness), [lighteval](https://github.com/huggingface/lighteval) and [inspect_ai](https://github.com/UKGovernmentBEIS/inspect_ai).
