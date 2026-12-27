%f Revisado en diciembre de 2026 · PyTorch 2.16 · TRL 1.20 · Referencias: DeepSeekMath, DeepSeek-R1, DAPO, Dr. GRPO, GSPO, ScaleRL, Yue y otros (2025).

!! El refuerzo con recompensas verificables (RLVR) es lo que convirtió a los LLM en modelos razonadores. La receta básica, GRPO, cabe en unas líneas. Investigar en RL es entender qué detalles de esa receta importan, qué mide de verdad la mejora y si el modelo aprende algo nuevo o solo afina lo que ya sabía.

### GRPO en detalle

El capítulo [[pref]] presenta GRPO. Para cada pregunta:

1. Se generan **G respuestas** (por ejemplo, 8) con el modelo actual.
2. Cada una recibe una **recompensa** (1 si la respuesta final es correcta, 0 si no).
3. La **ventaja** de cada respuesta es su recompensa menos la media del grupo, dividida por la desviación típica del grupo.
4. Se sube la probabilidad de los tokens de las respuestas con ventaja positiva y se baja la de las negativas, con un recorte como en PPO para no alejarse demasiado.

Si todas las respuestas del grupo aciertan, o todas fallan, la ventaja es cero y la pregunta no enseña nada. Por eso importa tanto la **dificultad** de las preguntas: tienen que estar en el límite de lo que el modelo sabe hacer.

### Laboratorio: RL sobre la tarea de invertir palabras

Este laboratorio parte del modelo con 300 pasos de SFT del capítulo [[zpos]], que acierta el 76,7%, y lo mejora con GRPO usando como recompensa si la palabra invertida es exacta. No se le enseña ninguna respuesta: solo se le dice si acertó.

@@lab research/grpo.py

%ok Probado con PyTorch 2.16 en CPU (unos 4 minutos con 16 núcleos). Necesita `sft_300.pt`, que crea `sft.py`.

@@out grpo

Cómo leerlo:

- **La precisión sin muestreo (*greedy*) sube del 76,7% al 81–85%** sin ver ni una respuesta correcta, solo con la señal de acierto o fallo. Con 300 palabras de prueba el error es de unos ±2,5 puntos, así que la subida es real pero las oscilaciones entre los pasos 150 y 200 pueden ser ruido.
- **pass@8 sube del 78% al 91%.** Aquí el RL no solo afina la primera respuesta: también resuelve palabras que antes no acertaba en ningún intento. En modelos grandes, Yue y otros (2025) vieron lo contrario con k grande (lo explicamos más abajo); con un modelo pequeño y una tarea sencilla, el RL todavía tiene margen para enseñar algo nuevo.
- **La recompensa media de entrenamiento oscila** (0,75, 0,81, 0,73, 0,63) porque cada paso usa 16 palabras distintas y se mide con muestreo a temperatura 1. No es una buena medida del progreso: mira siempre una evaluación aparte.
- **Simplificación:** el script hace una sola actualización con cada lote de respuestas, justo con el modelo que las generó. Por eso no necesita el recorte de PPO del paso 4: la proporción entre el modelo nuevo y el viejo es siempre 1. Las implementaciones reales reutilizan cada lote en varias actualizaciones, o lo generan con un modelo algo atrasado (capítulo [[xrl]]), y ahí el recorte sí hace falta.

### Los detalles que importan

En 2025 se publicaron muchas variantes de GRPO, cada una corrigiendo un detalle:

| Variante | Qué cambia | Por qué |
|---|---|---|
| **DAPO** | Recorte asimétrico (más margen hacia arriba), descartar grupos sin señal, pérdida por token, penalizar respuestas cortadas | Evita que la entropía se desplome y que las respuestas largas pesen menos |
| **Dr. GRPO** | Quita la división por la longitud y por la desviación típica | Esas divisiones introducían sesgos: favorecían respuestas largas incorrectas y preguntas fáciles o muy difíciles |
| **GSPO** | El cociente de importancia se calcula por respuesta, no por token | Más estable, sobre todo en modelos MoE |

Khatri y otros (2025) estudiaron estos detalles con más de 400.000 horas de GPU. Encontraron que el rendimiento frente al cómputo sigue una **curva sigmoide** predecible, y que la mayoría de detalles (cómo se agrega la pérdida, la normalización, el *curriculum*) cambian **la eficiencia** pero no **el techo** al que se llega. Con una receta estable, se puede predecir el resultado de un entrenamiento grande a partir de uno pequeño.

### ¿Aprende algo nuevo?

Una pregunta abierta: el RL, ¿enseña razonamientos nuevos o solo hace más probables los que el modelo ya sabía hacer?

- Yue y otros (2025) midieron **pass@k con k grande** (capítulo [[yage]]): los modelos tras RL ganan con k = 1, pero los modelos base ganan con k grande. Su conclusión: el RL de la época concentraba la probabilidad en soluciones que el modelo base ya podía encontrar, sin ampliar sus límites.
- Liu y otros (ProRL, 2025) defendieron que, con entrenamientos de RL mucho más largos y estables, sí se amplía lo que el modelo puede resolver.
- Shao y otros (2025) encontraron que, en algunos modelos (Qwen2.5-Math), el RL mejoraba incluso con **recompensas aleatorias o incorrectas**, porque reforzaba comportamientos que el modelo ya tenía, como escribir código para razonar. En otras familias de modelos no pasaba. Lección: prueba tus métodos con varias familias de modelos y con recompensas de control.

### Entropía y exploración

Al reforzar lo que funciona, el modelo se vuelve cada vez más seguro y deja de explorar: la **entropía** de sus tokens cae. Cui y otros (2025) mostraron que la mejora se estanca cuando la entropía se agota, y propusieron limitar la actualización de los tokens que más la reducen. En la práctica: vigila la entropía, usa recortes asimétricos como DAPO y no entrenes demasiadas épocas sobre las mismas preguntas.

### Ejercicios

?? Tu conjunto de RL tiene preguntas que el modelo acierta el 95% de las veces. ¿Qué pasará con GRPO? || La mayoría de los grupos tendrán todas las respuestas correctas, sin ventaja y sin señal. Hay que filtrar por dificultad y dejar las que el modelo acierta a veces.
?? Tras RL, pass@1 sube del 30% al 50%, pero pass@64 baja del 85% al 80%. ¿Cómo lo interpretas? || El RL ha concentrado la probabilidad en soluciones que ya sabía encontrar (mejor a la primera), a costa de diversidad. No ha ampliado lo que puede resolver.
?? ¿Por qué conviene repetir un experimento de RL con recompensas aleatorias? || Como control: si el modelo mejora igual, la mejora no se debe a la señal de recompensa, sino a otro efecto (formato, longitud, comportamientos previos del modelo).

### Fuentes

- Shao y otros, [DeepSeekMath](https://arxiv.org/abs/2402.03300) (2024), donde se presenta GRPO; DeepSeek-AI, [DeepSeek-R1](https://arxiv.org/abs/2501.12948) (2025).
- Yu y otros, [DAPO](https://arxiv.org/abs/2503.14476) (2025); Liu y otros, [Understanding R1-Zero-Like Training (Dr. GRPO)](https://arxiv.org/abs/2503.20783) (2025); Zheng y otros, [GSPO](https://arxiv.org/abs/2507.18071) (2025).
- Khatri y otros, [The Art of Scaling Reinforcement Learning Compute for LLMs](https://arxiv.org/abs/2510.13786) (2025).
- Yue y otros, [Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?](https://arxiv.org/abs/2504.13837) (2025); Liu y otros, [ProRL](https://arxiv.org/abs/2505.24864) (2025).
- Shao y otros, [Spurious Rewards](https://arxiv.org/abs/2506.10947) (2025); Cui y otros, [The Entropy Mechanism of Reinforcement Learning for Reasoning Language Models](https://arxiv.org/abs/2505.22617) (2025).
=====EN=====
%f Reviewed in December 2026 · PyTorch 2.16 · TRL 1.20 · References: DeepSeekMath, DeepSeek-R1, DAPO, Dr. GRPO, GSPO, ScaleRL, Yue et al. (2025).

!! Reinforcement learning with verifiable rewards (RLVR) is what turned LLMs into reasoning models. The basic recipe, GRPO, fits in a few lines. Researching RL means understanding which details of that recipe matter, what the improvement really measures and whether the model learns something new or just sharpens what it already knew.

### GRPO in detail

Chapter [[pref]] introduces GRPO. For each question:

1. **G answers** are generated (say, 8) with the current model.
2. Each one gets a **reward** (1 if the final answer is correct, 0 if not).
3. Each answer's **advantage** is its reward minus the group mean, divided by the group's standard deviation.
4. The probability of the tokens in answers with positive advantage is raised and that of the negative ones lowered, with clipping as in PPO so as not to stray too far.

If every answer in the group is right, or every one wrong, the advantage is zero and the question teaches nothing. That's why question **difficulty** matters so much: they have to be at the edge of what the model can do.

### Lab: RL on the word-reversal task

This lab starts from the model with 300 SFT steps from chapter [[zpos]], which gets 76.7% right, and improves it with GRPO using as reward whether the reversed word is exact. It is never shown an answer: it is only told whether it was right.

@@lab research/grpo.py

%ok Tested with PyTorch 2.16 on CPU (about 4 minutes with 16 cores). It needs `sft_300.pt`, which `sft.py` creates.

@@out grpo

How to read it:

- **Greedy accuracy rises from 76.7% to 81–85%** without seeing a single correct answer, only the right-or-wrong signal. With 300 test words the error is about ±2.5 points, so the rise is real but the swings between steps 150 and 200 may be noise.
- **pass@8 rises from 78% to 91%.** Here RL doesn't just sharpen the first answer: it also solves words it previously got wrong on every attempt. In large models, Yue et al. (2025) saw the opposite at large k (explained below); with a small model and a simple task, RL still has room to teach something new.
- **The mean training reward fluctuates** (0.75, 0.81, 0.73, 0.63) because each step uses 16 different words and is measured with sampling at temperature 1. It isn't a good measure of progress: always look at a separate evaluation.
- **Simplification:** the script makes a single update with each batch of answers, using exactly the model that generated them. That's why it doesn't need step 4's PPO clipping: the ratio between the new and the old model is always 1. Real implementations reuse each batch for several updates, or generate it with a slightly stale model (chapter [[xrl]]), and there clipping is needed.

### The details that matter

In 2025 many GRPO variants were published, each fixing a detail:

| Variant | What it changes | Why |
|---|---|---|
| **DAPO** | Asymmetric clipping (more room upwards), dropping groups with no signal, per-token loss, penalizing truncated answers | Keeps entropy from collapsing and long answers from counting less |
| **Dr. GRPO** | Removes the division by length and by standard deviation | Those divisions introduced biases: they favoured long wrong answers and very easy or very hard questions |
| **GSPO** | The importance ratio is computed per answer, not per token | More stable, especially for MoE models |

Khatri et al. (2025) studied these details with more than 400,000 GPU-hours. They found that performance against compute follows a predictable **sigmoid curve**, and that most details (how the loss is aggregated, normalization, curriculum) change **efficiency** but not the **ceiling** reached. With a stable recipe, the result of a large run can be predicted from a small one.

### Does it learn anything new?

An open question: does RL teach new reasoning, or does it just make more likely what the model could already do?

- Yue et al. (2025) measured **pass@k with large k** (chapter [[yage]]): models after RL win at k = 1, but base models win at large k. Their conclusion: the RL of the time concentrated probability on solutions the base model could already find, without extending its limits.
- Liu et al. (ProRL, 2025) argued that with much longer and more stable RL runs, what the model can solve does expand.
- Shao et al. (2025) found that, in some models (Qwen2.5-Math), RL improved even with **random or incorrect rewards**, because it reinforced behaviours the model already had, such as writing code to reason. In other model families this didn't happen. Lesson: test your methods on several model families and with control rewards.

### Entropy and exploration

By reinforcing what works, the model becomes more and more confident and stops exploring: the **entropy** of its tokens falls. Cui et al. (2025) showed that improvement stalls when entropy runs out, and proposed limiting the update of the tokens that reduce it most. In practice: watch entropy, use asymmetric clipping as in DAPO and don't train too many epochs on the same questions.

### Exercises

?? Your RL dataset has questions the model gets right 95% of the time. What will happen with GRPO? || Most groups will have all answers correct, with no advantage and no signal. You need to filter by difficulty and keep the ones the model sometimes gets right.
?? After RL, pass@1 rises from 30% to 50%, but pass@64 falls from 85% to 80%. How do you interpret it? || RL has concentrated probability on solutions it could already find (better at the first try), at the cost of diversity. It hasn't expanded what it can solve.
?? Why is it worth repeating an RL experiment with random rewards? || As a control: if the model improves just the same, the improvement isn't due to the reward signal, but to another effect (format, length, the model's prior behaviours).

### Sources

- Shao et al., [DeepSeekMath](https://arxiv.org/abs/2402.03300) (2024), which introduces GRPO; DeepSeek-AI, [DeepSeek-R1](https://arxiv.org/abs/2501.12948) (2025).
- Yu et al., [DAPO](https://arxiv.org/abs/2503.14476) (2025); Liu et al., [Understanding R1-Zero-Like Training (Dr. GRPO)](https://arxiv.org/abs/2503.20783) (2025); Zheng et al., [GSPO](https://arxiv.org/abs/2507.18071) (2025).
- Khatri et al., [The Art of Scaling Reinforcement Learning Compute for LLMs](https://arxiv.org/abs/2510.13786) (2025).
- Yue et al., [Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?](https://arxiv.org/abs/2504.13837) (2025); Liu et al., [ProRL](https://arxiv.org/abs/2505.24864) (2025).
- Shao et al., [Spurious Rewards](https://arxiv.org/abs/2506.10947) (2025); Cui et al., [The Entropy Mechanism of Reinforcement Learning for Reasoning Language Models](https://arxiv.org/abs/2505.22617) (2025).
