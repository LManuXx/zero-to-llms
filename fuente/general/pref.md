!! Después de enseñar con ejemplos, se enseña con juicios: esta respuesta es mejor que esa (preferencias) o esta respuesta ha acertado (refuerzo). RLHF fue la receta original; DPO la simplificó; GRPO es la base del entrenamiento de razonamiento actual.

### Por qué no basta con ejemplos

El ajuste con ejemplos (SFT, capítulo [[lora]]) enseña a imitar. Pero para muchas cosas es más fácil **juzgar** que **escribir**: cualquiera distingue cuál de dos resúmenes es más claro, aunque le cueste escribir el ideal. Y en matemáticas o código se puede comprobar si una respuesta es correcta sin tener que escribirla.

### RLHF: la receta de InstructGPT

En 2022, OpenAI describió en InstructGPT el proceso que llevó a ChatGPT:

1. **SFT** con respuestas escritas por personas.
2. **Modelo de recompensa:** personas comparan pares de respuestas del modelo y se entrena otro modelo para predecir cuál prefieren. Se usa el modelo de Bradley-Terry: la probabilidad de preferir A sobre B es σ(r(A) − r(B)), donde r es la puntuación y σ la función sigmoide.
3. **Refuerzo con PPO:** el modelo genera respuestas, el modelo de recompensa las puntúa y se ajusta para obtener más puntuación. Una penalización (la divergencia KL) impide que se aleje demasiado del modelo de partida.

Un resultado llamativo del artículo: las personas preferían las respuestas del InstructGPT de 1.300 millones de parámetros a las del GPT-3 de 175.000 millones.

!n El modelo aprende a sacar buena nota, no a ser bueno. Si el modelo de recompensa tiene fallos, por ejemplo premiar respuestas largas, el modelo los explota. Se llama *reward hacking*, y por eso se limita cuánto puede alejarse del modelo inicial.

### DPO: preferencias sin refuerzo

RLHF es complejo: hay que mantener a la vez el modelo, su copia de referencia, el modelo de recompensa y, con PPO, un cuarto modelo que estima valores. DPO (Rafailov y otros, 2023) demostró que se puede optimizar el mismo objetivo **directamente sobre pares de respuestas**, con una pérdida de clasificación y sin modelo de recompensa:

$$ pérdida = −log σ( β · [ (log π(buena) − log π_ref(buena)) − (log π(mala) − log π_ref(mala)) ] )

En palabras: sube la probabilidad de la respuesta buena y baja la de la mala, **en relación con la copia de referencia**. β controla cuánto puede alejarse de ella.

### GRPO: refuerzo sin crítico

GRPO (*group relative policy optimization*), presentado en DeepSeekMath (2024) y usado en DeepSeek-R1, simplifica PPO. Para cada pregunta genera un **grupo** de respuestas y compara cada una con la media del grupo:

$$ ventaja = (premio − media del grupo) / desviación del grupo

Las respuestas mejores que la media se refuerzan; las peores, se penalizan. No hace falta un modelo aparte que estime cuánto vale cada estado.

### Laboratorio: las dos fórmulas con números

@@lab dpo_grpo.py

%ok Probado con PyTorch 2.16 en CPU.

@@out dpo_grpo

- En DPO, el modelo ya prefiere la buena un poco más que la referencia (margen 2), así que la pérdida baja de log 2 ≈ 0,693, que es lo que vale cuando no distingue nada.
- En GRPO, las 3 respuestas correctas reciben ventaja positiva y las 5 incorrectas negativa.
- Si **todas** fallan (o todas aciertan), la ventaja es cero: ese problema no enseña nada. Por eso se eligen problemas ni demasiado fáciles ni demasiado difíciles para el modelo actual.

### Premios comprobables (RLVR)

Cuando el premio lo da una comprobación automática (el resultado numérico coincide, el código pasa las pruebas), no hace falta modelo de recompensa y es más difícil hacer trampa. Esta es la base de los modelos de razonamiento (capítulo [[razon]]). La parte cara no es entrenar, sino **generar** muchas respuestas, lo que cambia la infraestructura necesaria (capítulo [[xrl]]).

### Otras variantes que verás

- **RLAIF:** las preferencias las da otro modelo en lugar de personas, a menudo guiado por una lista de principios escritos.
- **Variantes de DPO** (KTO, SimPO, ORPO…): cambian la pérdida o eliminan la copia de referencia.
- **Variantes de GRPO** (DAPO, Dr. GRPO, GSPO…): corrigen sesgos en cómo se promedia por longitud o por token.

La especialización de research las compara a fondo en el capítulo [[zrl]].

?? ¿Qué problema resuelve la penalización KL en RLHF? || Evita que el modelo se aleje demasiado del original para explotar fallos del modelo de recompensa.
?? En un grupo de 8 respuestas, todas incorrectas, ¿qué aprende el modelo con GRPO? || Nada: todas tienen ventaja cero.
?? ¿Qué necesita DPO que no necesita GRPO, y al revés? || DPO necesita pares de respuestas con preferencia. GRPO necesita una forma de puntuar cada respuesta, como una comprobación automática, y generar varias por pregunta.
=====EN=====
!! After teaching with examples, you teach with judgements: this answer is better than that one (preferences) or this answer got it right (reinforcement). RLHF was the original recipe; DPO simplified it; GRPO is the basis of today's reasoning training.

### Why examples aren't enough

Fine-tuning with examples (SFT, chapter [[lora]]) teaches imitation. But for many things it is easier to **judge** than to **write**: anyone can tell which of two summaries is clearer, even if they'd struggle to write the ideal one. And in math or code you can check whether an answer is correct without having to write it.

### RLHF: the InstructGPT recipe

In 2022, OpenAI described in InstructGPT the process that led to ChatGPT:

1. **SFT** on answers written by people.
2. **Reward model:** people compare pairs of the model's answers and another model is trained to predict which one they prefer. It uses the Bradley-Terry model: the probability of preferring A over B is σ(r(A) − r(B)), where r is the score and σ the sigmoid function.
3. **Reinforcement with PPO:** the model generates answers, the reward model scores them, and the model is tuned to get higher scores. A penalty (the KL divergence) stops it from drifting too far from the starting model.

A striking result from the paper: people preferred the answers of the 1.3-billion-parameter InstructGPT over those of the 175-billion-parameter GPT-3.

!n The model learns to get a good score, not to be good. If the reward model has flaws, such as rewarding long answers, the model exploits them. This is called *reward hacking*, and it is why the model's drift from the initial one is limited.

### DPO: preferences without reinforcement

RLHF is complex: you have to keep the model, its reference copy, the reward model and, with PPO, a fourth model that estimates values, all at once. DPO (Rafailov et al., 2023) showed that the same objective can be optimized **directly on pairs of answers**, with a classification loss and no reward model:

$$ loss = −log σ( β · [ (log π(good) − log π_ref(good)) − (log π(bad) − log π_ref(bad)) ] )

In words: raise the probability of the good answer and lower that of the bad one, **relative to the reference copy**. β controls how far it may move from it.

### GRPO: reinforcement without a critic

GRPO (*group relative policy optimization*), introduced in DeepSeekMath (2024) and used in DeepSeek-R1, simplifies PPO. For each question it generates a **group** of answers and compares each one to the group average:

$$ advantage = (reward − group mean) / group standard deviation

Answers better than average are reinforced; worse ones are penalized. No separate model is needed to estimate how much each state is worth.

### Lab: both formulas with numbers

@@lab dpo_grpo.py

%ok Tested with PyTorch 2.16 on CPU.

@@out dpo_grpo

- In DPO, the model already prefers the good answer a bit more than the reference does (margin 2), so the loss drops below log 2 ≈ 0.693, which is its value when the model can't tell them apart.
- In GRPO, the 3 correct answers get a positive advantage and the 5 wrong ones a negative one.
- If **all** of them fail (or all succeed), the advantage is zero: that problem teaches nothing. That is why problems are chosen that are neither too easy nor too hard for the current model.

### Verifiable rewards (RLVR)

When the reward comes from an automatic check (the numeric result matches, the code passes the tests), no reward model is needed and cheating is harder. This is the basis of reasoning models (chapter [[razon]]). The expensive part isn't training but **generating** many answers, which changes the infrastructure needed (chapter [[xrl]]).

### Other variants you'll see

- **RLAIF:** preferences come from another model instead of people, often guided by a list of written principles.
- **DPO variants** (KTO, SimPO, ORPO…): change the loss or drop the reference copy.
- **GRPO variants** (DAPO, Dr. GRPO, GSPO…): fix biases in how things are averaged over length or tokens.

The research specialization compares them in depth in chapter [[zrl]].

?? What problem does the KL penalty solve in RLHF? || It stops the model from drifting too far from the original in order to exploit flaws in the reward model.
?? In a group of 8 answers, all wrong, what does the model learn with GRPO? || Nothing: they all have zero advantage.
?? What does DPO need that GRPO doesn't, and vice versa? || DPO needs pairs of answers with a preference. GRPO needs a way to score each answer, such as an automatic check, and to generate several per question.
