%f Revisado en diciembre de 2026 · TRL 1.20 · verl 0.10 · prime-rl 0.13 · slime 0.4 · vLLM 0.36.

!! Entrenar con refuerzo (RL) un LLM mezcla dos cargas muy distintas: generar muchísimas respuestas (inferencia) y actualizar el modelo con ellas (entrenamiento). La infraestructura de RL consiste en repartir las GPUs entre ambas, pasar los pesos nuevos rápido a los generadores, y que las respuestas largas no dejen todo parado.

### El bucle

El capítulo [[pref]] explica los algoritmos (PPO, GRPO) y el [[zrl]] cómo se investigan. Aquí, lo que pasa en las máquinas:

@@html
<figure><svg viewBox="0 0 400 190" role="img" aria-label="Bucle de RL: los generadores producen respuestas, el verificador las puntúa, el entrenador actualiza el modelo y envía los pesos nuevos a los generadores">
<rect x="20" y="20" width="110" height="46" rx="8" class="bx"/><text x="75" y="40" text-anchor="middle" class="t">generadores</text><text x="75" y="56" text-anchor="middle" class="s">vLLM / SGLang</text>
<rect x="270" y="20" width="110" height="46" rx="8" class="bx"/><text x="325" y="40" text-anchor="middle" class="t">verificador</text><text x="325" y="56" text-anchor="middle" class="s">tests, sandbox, juez</text>
<rect x="145" y="120" width="110" height="46" rx="8" class="bx"/><text x="200" y="140" text-anchor="middle" class="t">entrenador</text><text x="200" y="156" text-anchor="middle" class="s">FSDP / Megatron</text>
<path d="M130 43H266" class="lp" marker-end="url(#a)"/><text x="198" y="36" text-anchor="middle" class="s">respuestas</text>
<path d="M325 66L255 126" class="lp" marker-end="url(#a)"/><text x="310" y="104" class="s">recompensas</text>
<path d="M145 143L75 70" class="ls" marker-end="url(#ap)"/><text x="40" y="112" class="s">pesos nuevos</text>
</svg><figcaption>Los tres bloques suelen ir en GPUs (o máquinas) distintas.</figcaption></figure>
@@

1. Los **generadores** reciben prompts y generan varias respuestas por cada uno, con un motor de inferencia (capítulo [[xinf]]).
2. El **verificador** las puntúa: ejecuta tests de código en un *sandbox*, comprueba respuestas matemáticas, o consulta un modelo de recompensa o un juez.
3. El **entrenador** calcula las ventajas y actualiza el modelo, con FSDP o Megatron (capítulo [[xpar]]).
4. Los pesos nuevos se envían a los generadores, y vuelta a empezar.

En los modelos de razonamiento actuales, la generación se lleva la mayor parte del tiempo: las respuestas tienen miles o decenas de miles de tokens.

### El problema de la cola larga

Las longitudes de las respuestas son muy desiguales: la mayoría son cortas y unas pocas, larguísimas. En un esquema **síncrono**, el paso de entrenamiento espera a la última respuesta del lote.

@@lab infra/rl_colas.py

%ok Probado con Python 3.12. Es una simulación simplificada: longitudes con distribución log-normal, sin contar el tiempo de entrenamiento.

@@out rl_colas

En esta simulación, los generadores pasan el 84% del tiempo esperando a las respuestas más largas. Si cada hueco empieza otra respuesta en cuanto termina la suya (**asíncrono**), las mismas respuestas salen en una fracción del tiempo. Los sistemas reales no llegan a ser tan malos, porque rellenan los huecos con otros prompts, pero el efecto existe y es la razón principal de que el RL actual sea asíncrono.

### Asíncrono y fuera de política

Si los generadores no esperan al entrenador, generan con pesos de uno o varios pasos atrás. Los datos ya no son exactamente del modelo que se entrena: el entrenamiento pasa a ser **fuera de política** (*off-policy*). Se corrige en parte con:

- **Límite de retraso:** como mucho k pasos de antigüedad (prime-rl, por ejemplo, lo configura explícitamente).
- **Pesos de importancia:** el cociente entre la probabilidad del token con los pesos nuevos y con los viejos, recortado (como en PPO) o truncado.
- **Desajuste entre motores:** incluso con los mismos pesos, el motor de inferencia y el de entrenamiento dan probabilidades algo distintas (otros kernels, otra precisión). En 2025 se vio que este desajuste podía desestabilizar el entrenamiento, y se corrige con los mismos pesos de importancia.

### Repartir las GPUs

- **Separados:** unas GPUs generan y otras entrenan. Es sencillo y permite asíncrono, pero hay que equilibrar: si generar es el cuello de botella, el entrenador espera, y al revés.
- **Compartidos (*colocated*):** las mismas GPUs alternan entre generar y entrenar, liberando la memoria de una fase para la otra. Sin GPUs ociosas por desequilibrio, pero es síncrono por naturaleza. verl lo popularizó.

### Pasar los pesos

Tras cada paso hay que mover el modelo entero del entrenador a los generadores. Para un modelo de 30.000 millones en BF16, son 60 GB en cada paso.

- **Por NCCL** (broadcast desde el entrenador): lo más rápido si todo está en el mismo clúster.
- **Por disco o almacenamiento compartido:** más lento, pero sencillo y robusto.
- **Por internet,** en RL descentralizado: INTELLECT-2 y 3 de Prime Intellect distribuyen los pesos a generadores repartidos por el mundo y verifican que el trabajo de cada uno sea honesto (capítulo [[i8]]).

Hay que cambiar también el reparto: el entrenador tiene los pesos troceados con FSDP, y los generadores pueden usar TP con otro número de GPUs.

### Entornos y verificadores

El verificador puede convertirse en el cuello de botella. Ejecutar código no fiable requiere *sandboxes* aislados que arranquen en milisegundos, muchos en paralelo. Los agentes con herramientas (capítulo [[agentes]]) necesitan entornos con estado y varias vueltas de conversación. Hoy se empaquetan como **entornos** reutilizables, con su conjunto de tareas y su función de recompensa. Prime Intellect mantiene un *Environments Hub* público, y verl, slime y prime-rl tienen formatos propios.

### Herramientas

| Herramienta | Enfoque |
|---|---|
| **TRL** (Hugging Face) | Para empezar: GRPO y DPO con pocas líneas; integra vLLM para generar |
| **verl** | Muy usado en investigación; colocado o separado; FSDP o Megatron |
| **OpenRLHF** | Basado en Ray; separado; sencillo de escalar |
| **prime-rl** | Asíncrono desde el diseño; usado en INTELLECT-3 |
| **slime** | Megatron + SGLang; usado en los modelos GLM |

!n Las versiones de la ficha son las de diciembre de 2026. Este campo cambia mucho; mira siempre la fecha del último *release*.

### Fallos típicos

- **La recompensa sube pero el modelo empeora:** el modelo explota un fallo del verificador (*reward hacking*, capítulo [[pref]]). Lee muestras a menudo.
- **La entropía se desploma:** el modelo deja de explorar y siempre dice lo mismo. Vigila la entropía de los tokens.
- **Probabilidades distintas entre generador y entrenador:** compara la log-probabilidad de los mismos tokens en los dos motores al principio; diferencias grandes indican un fallo de configuración.
- **Respuestas que se cortan al límite de longitud:** decide qué recompensa reciben; si se les da cero, el modelo aprende a ser breve; si no, a alargarse.

### Ejercicios

?? En tu RL síncrono, la respuesta media tiene 2.000 tokens y la más larga del lote 30.000. ¿Qué uso tienen los generadores, aproximadamente? || Unos 2.000 / 30.000 ≈ 7% si cada hueco espera al final. Toca pasar a asíncrono o rellenar huecos.
?? ¿Por qué un esquema asíncrono necesita pesos de importancia? || Porque las respuestas se generaron con pesos más antiguos que los que se entrenan: hay que corregir la diferencia entre la política que generó los datos y la actual.
?? Pasas los pesos de un modelo de 8.000 millones en BF16 por una red de 50 GB/s. ¿Cuánto tarda? || 16 GB / 50 GB/s ≈ 0,32 s, más la reorganización del reparto. Por disco o internet sería mucho más.

### Fuentes

- [TRL](https://github.com/huggingface/trl), [verl](https://github.com/verl-project/verl), [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF), [prime-rl](https://github.com/PrimeIntellect-ai/prime-rl) y [slime](https://github.com/THUDM/slime).
- Sheng y otros, [HybridFlow](https://arxiv.org/abs/2409.19256) (2024), el artículo de verl.
- Noukhovitch y otros, [Asynchronous RLHF](https://arxiv.org/abs/2410.18252) (2024).
- DeepSeek-AI, [DeepSeek-R1](https://arxiv.org/abs/2501.12948) (2025).
=====EN=====
%f Reviewed in December 2026 · TRL 1.20 · verl 0.10 · prime-rl 0.13 · slime 0.4 · vLLM 0.36.

!! Training an LLM with reinforcement learning (RL) mixes two very different workloads: generating huge numbers of answers (inference) and updating the model with them (training). RL infrastructure is about splitting the GPUs between the two, getting the new weights to the generators quickly, and keeping long answers from stalling everything.

### The loop

Chapter [[pref]] explains the algorithms (PPO, GRPO) and [[zrl]] how they are researched. Here, what happens on the machines:

@@html
<figure><svg viewBox="0 0 400 190" role="img" aria-label="RL loop: the generators produce answers, the verifier scores them, the trainer updates the model and sends the new weights to the generators">
<rect x="20" y="20" width="110" height="46" rx="8" class="bx"/><text x="75" y="40" text-anchor="middle" class="t">generators</text><text x="75" y="56" text-anchor="middle" class="s">vLLM / SGLang</text>
<rect x="270" y="20" width="110" height="46" rx="8" class="bx"/><text x="325" y="40" text-anchor="middle" class="t">verifier</text><text x="325" y="56" text-anchor="middle" class="s">tests, sandbox, judge</text>
<rect x="145" y="120" width="110" height="46" rx="8" class="bx"/><text x="200" y="140" text-anchor="middle" class="t">trainer</text><text x="200" y="156" text-anchor="middle" class="s">FSDP / Megatron</text>
<path d="M130 43H266" class="lp" marker-end="url(#a)"/><text x="198" y="36" text-anchor="middle" class="s">answers</text>
<path d="M325 66L255 126" class="lp" marker-end="url(#a)"/><text x="310" y="104" class="s">rewards</text>
<path d="M145 143L75 70" class="ls" marker-end="url(#ap)"/><text x="40" y="112" class="s">new weights</text>
</svg><figcaption>The three blocks usually run on different GPUs (or machines).</figcaption></figure>
@@

1. The **generators** receive prompts and generate several answers for each, with an inference engine (chapter [[xinf]]).
2. The **verifier** scores them: it runs code tests in a *sandbox*, checks maths answers, or queries a reward model or a judge.
3. The **trainer** computes the advantages and updates the model, with FSDP or Megatron (chapter [[xpar]]).
4. The new weights are sent to the generators, and round again.

In today's reasoning models, generation takes most of the time: answers are thousands or tens of thousands of tokens long.

### The long-tail problem

Answer lengths are very uneven: most are short and a few are extremely long. In a **synchronous** scheme, the training step waits for the batch's last answer.

@@lab infra/rl_colas.py

%ok Tested with Python 3.12. It is a simplified simulation: lengths with a log-normal distribution, not counting training time.

@@out rl_colas

In this simulation, the generators spend 84% of the time waiting for the longest answers. If each slot starts another answer as soon as its own finishes (**asynchronous**), the same answers come out in a fraction of the time. Real systems aren't quite that bad, because they fill the gaps with other prompts, but the effect is real and is the main reason today's RL is asynchronous.

### Asynchronous and off-policy

If the generators don't wait for the trainer, they generate with weights from one or more steps back. The data no longer comes exactly from the model being trained: training becomes **off-policy**. It is partly corrected with:

- **A lag limit:** at most k steps old (prime-rl, for example, makes this explicit in its configuration).
- **Importance weights:** the ratio between the token's probability under the new weights and under the old ones, clipped (as in PPO) or truncated.
- **Engine mismatch:** even with the same weights, the inference engine and the training engine give slightly different probabilities (different kernels, different precision). In 2025 it emerged that this mismatch could destabilize training, and it is corrected with the same importance weights.

### Splitting the GPUs

- **Separate:** some GPUs generate and others train. It's simple and allows asynchrony, but you have to balance: if generation is the bottleneck, the trainer waits, and vice versa.
- **Colocated:** the same GPUs alternate between generating and training, freeing one phase's memory for the other. No GPUs idle from imbalance, but it's synchronous by nature. verl popularized it.

### Moving the weights

After each step the whole model has to move from the trainer to the generators. For a 30-billion-parameter model in BF16, that's 60 GB every step.

- **Over NCCL** (broadcast from the trainer): fastest if everything is in the same cluster.
- **Through disk or shared storage:** slower, but simple and robust.
- **Over the internet,** in decentralized RL: Prime Intellect's INTELLECT-2 and 3 distribute the weights to generators spread around the world and check that each one's work is honest (chapter [[i8]]).

The split also has to change: the trainer holds the weights sharded with FSDP, and the generators may use TP with a different number of GPUs.

### Environments and verifiers

The verifier can become the bottleneck. Running untrusted code needs isolated *sandboxes* that start in milliseconds, many in parallel. Agents with tools (chapter [[agentes]]) need stateful environments and multi-turn conversations. Today they are packaged as reusable **environments**, with their task set and reward function. Prime Intellect runs a public *Environments Hub*, and verl, slime and prime-rl have their own formats.

### Tools

| Tool | Approach |
|---|---|
| **TRL** (Hugging Face) | To get started: GRPO and DPO in a few lines; integrates vLLM for generation |
| **verl** | Widely used in research; colocated or separate; FSDP or Megatron |
| **OpenRLHF** | Built on Ray; separate; easy to scale |
| **prime-rl** | Asynchronous by design; used in INTELLECT-3 |
| **slime** | Megatron + SGLang; used in the GLM models |

!n The versions in the header are those of December 2026. This field changes fast; always check the date of the latest release.

### Typical failures

- **The reward goes up but the model gets worse:** the model exploits a flaw in the verifier (*reward hacking*, chapter [[pref]]). Read samples often.
- **Entropy collapses:** the model stops exploring and always says the same thing. Watch token entropy.
- **Different probabilities in generator and trainer:** compare the log-probability of the same tokens in both engines at the start; large differences point to a configuration bug.
- **Answers cut off at the length limit:** decide what reward they get; give them zero and the model learns to be brief; don't, and it learns to ramble.

### Exercises

?? In your synchronous RL, the average answer has 2,000 tokens and the longest in the batch 30,000. Roughly what utilization do the generators have? || About 2,000 / 30,000 ≈ 7% if each slot waits for the end. Time to go asynchronous or fill the gaps.
?? Why does an asynchronous scheme need importance weights? || Because the answers were generated with older weights than the ones being trained: you have to correct the difference between the policy that generated the data and the current one.
?? You move the weights of an 8-billion-parameter model in BF16 over a 50 GB/s network. How long does it take? || 16 GB / 50 GB/s ≈ 0.32 s, plus reorganizing the split. Over disk or the internet it would take much longer.

### Sources

- [TRL](https://github.com/huggingface/trl), [verl](https://github.com/verl-project/verl), [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF), [prime-rl](https://github.com/PrimeIntellect-ai/prime-rl) and [slime](https://github.com/THUDM/slime).
- Sheng et al., [HybridFlow](https://arxiv.org/abs/2409.19256) (2024), the verl paper.
- Noukhovitch et al., [Asynchronous RLHF](https://arxiv.org/abs/2410.18252) (2024).
- DeepSeek-AI, [DeepSeek-R1](https://arxiv.org/abs/2501.12948) (2025).
