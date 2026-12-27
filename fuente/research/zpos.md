%f Revisado en diciembre de 2026 · PyTorch 2.16 · TRL 1.20 · Referencias: InstructGPT, LIMA, Tülu 3, SmolLM3, DPO, Model soups.

!! Post-entrenar convierte un modelo que solo continúa textos en un asistente: aprende el formato de conversación, a seguir instrucciones, a razonar cuando conviene y a negarse a lo que no debe. Hoy se hace en etapas: ajuste supervisado (SFT), preferencias (DPO y similares) y refuerzo con recompensas verificables. Los datos pesan más que el algoritmo.

### Las etapas de una receta actual

| Etapa | Qué aprende | Datos |
|---|---|---|
| **SFT** | Formato de chat, seguir instrucciones, estilo, razonar | Cientos de miles a millones de conversaciones, buena parte sintéticas (capítulo [[ysin]]) |
| **Preferencias** (DPO, APO…) | Elegir la mejor de dos respuestas: tono, utilidad, seguridad | Parejas de respuestas elegida/rechazada |
| **RL con recompensas verificables** | Matemáticas, código, seguir restricciones exactas | Problemas con solución comprobable (capítulo [[zrl]]) |
| **Fusión de modelos** (opcional) | Combinar variantes entrenadas por separado | — |

Tülu 3 (Lambert y otros, 2024) publicó una receta completa con estas etapas, sus datos y su código; y SmolLM3 describe cómo construyó un modelo con modo «pensar» y «no pensar» combinando SFT, preferencias (APO) y fusión de modelos.

### SFT en detalle

- **Plantilla de chat:** el texto se envuelve con los tokens especiales de cada rol (capítulo [[prompt]]). Entrenar con una plantilla y usar otra es un error frecuente que estropea el modelo.
- **Enmascarar la pérdida:** normalmente solo se calcula sobre las respuestas del asistente, no sobre lo que escribe el usuario ni el sistema. El modelo no tiene que aprender a escribir preguntas.
- **Empaquetar:** juntar varias conversaciones en una secuencia para no desperdiciar cómputo en relleno, cuidando que la atención no cruce de una a otra.
- **Pocas épocas** (de 1 a 3) y learning rate más bajo que en el preentrenamiento.
- **Calidad sobre cantidad:** LIMA (Zhou y otros, 2023) consiguió un asistente razonable con solo 1.000 ejemplos muy cuidados. Las recetas actuales usan muchos más, pero un poco de basura sigue estropeando mucho.

### Laboratorio: SFT con y sin máscara

Un modelo preentrenado con el Quijote aprende una tarea nueva, escribir palabras al revés, con ejemplos del tipo `P: casa` → `R: asac`. Se evalúa con 300 palabras que nunca vio.

@@lab research/tarea.py

@@lab research/sft.py

%ok Probado con PyTorch 2.16 en CPU (unos 7 minutos con 16 núcleos). Necesita `mini.py` y el Quijote.

@@out sft

Cómo leerlo:

- **Antes del SFT, 0%:** el modelo preentrenado no sabe que tiene que invertir la palabra. Solo continúa texto.
- **Con 100 pasos casi no aprende (1,3%); con 300 llega al 76,7% y con 1.000 al 97,7%.** La tarea se aprende de golpe a partir de cierto punto, algo frecuente en tareas algorítmicas.
- **Enmascarar la pregunta ayuda:** con los mismos 300 pasos, 76,7% frente a 67,3%. Sin máscara, parte del aprendizaje se va en predecir las letras de la pregunta, que son aleatorias y no enseñan nada sobre la tarea.
- **La sorpresa:** un modelo aleatorio, sin preentrenar, llega al 96,3% con 300 pasos, mucho más que el preentrenado. Invertir palabras es un algoritmo que no tiene nada que ver con continuar el Quijote, y el modelo preentrenado tiene que «desaprender» su costumbre de escribir castellano antiguo. En los LLM de verdad pasa lo contrario porque las tareas de SFT (responder, resumir, razonar) sí se apoyan en lo aprendido al preentrenar. La lección general: el preentrenamiento ayuda cuando la tarea se parece a sus datos.

!n Las 300 palabras de prueba dan un error de muestreo de unos ±2,5 puntos (capítulo [[yest]]), así que la diferencia entre 76,7% y 67,3% es clara, pero conviene repetirla con más semillas antes de darla por segura (capítulo [[zabl]]).

### Preferencias, más allá de DPO

El capítulo [[pref]] explica DPO. En la práctica:

- **De dónde salen las parejas:** varias respuestas de modelos distintos, juzgadas por un LLM con rúbrica (capítulo [[yjue]]), o respuestas del propio modelo con su versión corregida.
- **Las respuestas del propio modelo** (*on-policy*) suelen funcionar mejor que las de otros.
- **Vigilar la longitud:** DPO tiende a alargar las respuestas, porque los jueces y las personas prefieren las largas.

### Fusionar modelos

Promediar los pesos de varios modelos ajustados desde el mismo punto de partida (*model soups*, Wortsman y otros, 2022) a menudo da un modelo mejor que cualquiera de ellos. Métodos como TIES resuelven los conflictos entre cambios de signo opuesto. SmolLM3, por ejemplo, fusionó checkpoints de su etapa de preferencias con un modelo de contexto largo para recuperar esa capacidad.

### Ejercicios

?? Entrenas un asistente sin enmascarar la pérdida y empieza a inventarse preguntas del usuario tras sus respuestas. ¿Por qué? || Porque aprendió también a escribir los turnos del usuario. Con la máscara, solo aprende las respuestas del asistente, y a terminar con el token de fin de turno.
?? Tu modelo ajustado con DPO gana en las comparaciones con juez, pero sus respuestas son un 60% más largas. ¿Es mejor de verdad? || No se puede saber todavía: hay que controlar la longitud (capítulo [[yjue]]) y revisar si la información añadida es útil.
?? ¿Por qué se puede promediar los pesos de dos modelos ajustados desde el mismo base, pero no los de dos modelos entrenados desde cero? || Porque los ajustados parten del mismo punto y se mueven poco, así que siguen en la misma «zona» de pesos. Dos modelos entrenados desde cero llegan a soluciones con las neuronas en órdenes distintos, y su media no tiene sentido.

### Fuentes

- Ouyang y otros, [InstructGPT](https://arxiv.org/abs/2203.02155) (2022); Zhou y otros, [LIMA](https://arxiv.org/abs/2305.11206) (2023).
- Lambert y otros, [Tülu 3](https://arxiv.org/abs/2411.15124) (2024).
- Hugging Face, [SmolLM3](https://huggingface.co/blog/smollm3) (2025), sección de post-entrenamiento.
- Rafailov y otros, [DPO](https://arxiv.org/abs/2305.18290) (2023).
- Wortsman y otros, [Model soups](https://arxiv.org/abs/2203.05482) (2022); Yadav y otros, [TIES-Merging](https://arxiv.org/abs/2306.01708) (2023).
- [TRL](https://github.com/huggingface/trl): SFTTrainer, DPOTrainer y GRPOTrainer.
=====EN=====
%f Reviewed in December 2026 · PyTorch 2.16 · TRL 1.20 · References: InstructGPT, LIMA, Tülu 3, SmolLM3, DPO, Model soups.

!! Post-training turns a model that only continues texts into an assistant: it learns the conversation format, to follow instructions, to reason when appropriate and to refuse what it shouldn't do. Today it's done in stages: supervised fine-tuning (SFT), preferences (DPO and similar) and reinforcement with verifiable rewards. The data matters more than the algorithm.

### The stages of a current recipe

| Stage | What it learns | Data |
|---|---|---|
| **SFT** | Chat format, following instructions, style, reasoning | Hundreds of thousands to millions of conversations, many of them synthetic (chapter [[ysin]]) |
| **Preferences** (DPO, APO…) | Choosing the better of two answers: tone, helpfulness, safety | Chosen/rejected answer pairs |
| **RL with verifiable rewards** | Maths, code, following exact constraints | Problems with a checkable solution (chapter [[zrl]]) |
| **Model merging** (optional) | Combining variants trained separately | — |

Tülu 3 (Lambert et al., 2024) published a complete recipe with these stages, its data and its code; and SmolLM3 describes how it built a model with "think" and "no think" modes by combining SFT, preferences (APO) and model merging.

### SFT in detail

- **Chat template:** the text is wrapped with each role's special tokens (chapter [[prompt]]). Training with one template and using another is a common mistake that ruins the model.
- **Masking the loss:** it is usually computed only on the assistant's answers, not on what the user or the system writes. The model doesn't need to learn to write questions.
- **Packing:** putting several conversations in one sequence so as not to waste compute on padding, making sure attention doesn't cross from one to another.
- **Few epochs** (1 to 3) and a lower learning rate than in pre-training.
- **Quality over quantity:** LIMA (Zhou et al., 2023) got a reasonable assistant with just 1,000 very carefully chosen examples. Current recipes use many more, but a little junk still does a lot of damage.

### Lab: SFT with and without a mask

A model pre-trained on the Quijote learns a new task, writing words backwards, with examples like `P: casa` → `R: asac`. It is evaluated on 300 words it never saw.

@@lab research/tarea.py

@@lab research/sft.py

%ok Tested with PyTorch 2.16 on CPU (about 7 minutes with 16 cores). It needs `mini.py` and the Quijote.

@@out sft

How to read it:

- **Before SFT, 0%:** the pre-trained model doesn't know it has to reverse the word. It only continues text.
- **With 100 steps it barely learns (1.3%); with 300 it reaches 76.7% and with 1,000, 97.7%.** The task is learned all at once past a certain point, which is common in algorithmic tasks.
- **Masking the prompt helps:** with the same 300 steps, 76.7% versus 67.3%. Without the mask, part of the learning goes into predicting the prompt's letters, which are random and teach nothing about the task.
- **The surprise:** a random model, with no pre-training, reaches 96.3% in 300 steps, far more than the pre-trained one. Reversing words is an algorithm that has nothing to do with continuing the Quijote, and the pre-trained model has to "unlearn" its habit of writing old Spanish. In real LLMs the opposite happens, because SFT tasks (answering, summarizing, reasoning) do build on what was learned in pre-training. The general lesson: pre-training helps when the task resembles its data.

!n The 300 test words give a sampling error of about ±2.5 points (chapter [[yest]]), so the gap between 76.7% and 67.3% is clear, but it's worth repeating with more seeds before taking it as settled (chapter [[zabl]]).

### Preferences, beyond DPO

Chapter [[pref]] explains DPO. In practice:

- **Where the pairs come from:** several answers from different models, judged by an LLM with a rubric (chapter [[yjue]]), or the model's own answers with their corrected version.
- **The model's own answers** (*on-policy*) usually work better than other models'.
- **Watch the length:** DPO tends to make answers longer, because judges and people prefer long ones.

### Merging models

Averaging the weights of several models fine-tuned from the same starting point (*model soups*, Wortsman et al., 2022) often gives a better model than any of them. Methods like TIES resolve conflicts between changes of opposite sign. SmolLM3, for example, merged checkpoints from its preference stage with a long-context model to recover that ability.

### Exercises

?? You train an assistant without masking the loss and it starts inventing user questions after its answers. Why? || Because it also learned to write the user's turns. With the mask, it only learns the assistant's answers, and to finish with the end-of-turn token.
?? Your DPO-tuned model wins the judged comparisons, but its answers are 60% longer. Is it really better? || You can't tell yet: you need to control for length (chapter [[yjue]]) and check whether the added information is useful.
?? Why can you average the weights of two models fine-tuned from the same base, but not those of two models trained from scratch? || Because the fine-tuned ones start from the same point and move little, so they stay in the same "region" of weights. Two models trained from scratch reach solutions with their neurons in different orders, and their average makes no sense.

### Sources

- Ouyang et al., [InstructGPT](https://arxiv.org/abs/2203.02155) (2022); Zhou et al., [LIMA](https://arxiv.org/abs/2305.11206) (2023).
- Lambert et al., [Tülu 3](https://arxiv.org/abs/2411.15124) (2024).
- Hugging Face, [SmolLM3](https://huggingface.co/blog/smollm3) (2025), post-training section.
- Rafailov et al., [DPO](https://arxiv.org/abs/2305.18290) (2023).
- Wortsman et al., [Model soups](https://arxiv.org/abs/2203.05482) (2022); Yadav et al., [TIES-Merging](https://arxiv.org/abs/2306.01708) (2023).
- [TRL](https://github.com/huggingface/trl): SFTTrainer, DPOTrainer and GRPOTrainer.
