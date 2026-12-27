%f Revisado en diciembre de 2026 · Referencias: Phi-1, Cosmopedia, WRAP, Nemotron-CC, Magpie, DeepSeek-R1, Shumailov y otros (2024).

!! Hoy una parte grande de los datos de entrenamiento la generan otros modelos: reescrituras de la web, libros de texto inventados, conversaciones y razonamientos paso a paso. Funciona muy bien si se controla la diversidad, se verifica lo que se puede verificar y no se pierde de vista el texto real.

### Para qué se usan

| Uso | Ejemplo | Dónde entra |
|---|---|---|
| Reescribir la web | Convertir páginas en preguntas y respuestas, o en estilo enciclopédico | Preentrenamiento |
| Libros de texto sintéticos | Explicaciones de temas generadas desde cero | Preentrenamiento y recocido |
| Instrucciones y conversaciones | Pares de pregunta y respuesta para el ajuste | Post-entrenamiento |
| Razonamientos | Cadenas de pensamiento de un modelo razonador | Destilación |
| Datos de preferencias | Respuestas buenas y malas, juzgadas por un modelo | DPO y similares |

### Para preentrenar

- **Phi-1** (Gunasekar y otros, 2023), «Textbooks Are All You Need»: un modelo de 1.300 millones entrenado con unos 7.000 millones de tokens (web filtrada y unos 1.000 millones de libros de texto y ejercicios sintéticos) llegó al 50,6% en HumanEval, por encima de modelos mucho mayores.
- **Cosmopedia** (Hugging Face, 2024): unos 25.000 millones de tokens de libros de texto, artículos e historias generados con Mixtral. Para que no salga siempre lo mismo, cada *prompt* parte de un tema o de una página web distinta y pide un público concreto (niños, universitarios…).
- **Reescribir** (*rephrasing*): WRAP (Maini y otros, 2024) reescribió la web en estilos como «Wikipedia» o «preguntas y respuestas» y entrenó unas 3 veces más rápido. Nemotron-CC usa la misma idea para recuperar texto de calidad media en vez de tirarlo (capítulo [[yfil]]).

**La diversidad es lo difícil.** Si pides mil veces «escribe un texto sobre fotosíntesis», obtienes mil textos casi iguales. Las técnicas que funcionan: partir de semillas reales (páginas web, temas de una lista larga), variar el público, el formato y el estilo, y deduplicar el resultado (capítulo [[yded]]).

### Para post-entrenar

- **Self-Instruct** (Wang y otros, 2022): un modelo genera instrucciones nuevas a partir de unos pocos ejemplos, y respuestas para ellas. Así se creó Alpaca.
- **Magpie** (Xu y otros, 2024): a un modelo ya ajustado se le da solo el comienzo de la plantilla de chat (lo que va antes de la pregunta del usuario) y él mismo «inventa» una pregunta típica, que luego responde. Saca instrucciones variadas sin escribir ningún *prompt*.
- **Destilación de razonamiento:** DeepSeek-R1 generó unos 800.000 ejemplos con razonamientos y los usó para ajustar modelos Qwen y Llama más pequeños, que mejoraron mucho en matemáticas y código. Es hoy la forma más barata de dar capacidad de razonamiento a un modelo pequeño.

### Generar y verificar

Un modelo que genera datos se equivoca. Cuando la respuesta se puede comprobar (matemáticas, código con tests, formatos), lo que funciona es **generar muchas y quedarse solo con las correctas** (*rejection sampling*):

@@lab datos/verificar.py

%ok Probado con Python 3.12.

@@out verificar

- Sin verificar, la mitad de los ejemplos serían falsos: el modelo aprendería a equivocarse.
- Con una muestra por pregunta, solo salen ejemplos de las preguntas fáciles: casi ninguna de las difíciles (27 de 224).
- Con 16 muestras, hay ejemplos correctos de 162 de las 224 difíciles. Generar más compensa, porque las preguntas difíciles son las que más enseñan.

Cuando no hay forma automática de verificar, se usa un modelo como juez (capítulo [[yjue]]), con sus sesgos.

### El colapso de los modelos

Shumailov y otros (Nature, 2024) mostraron que si cada generación de modelos se entrena **solo** con lo que generó la anterior, la distribución se va estrechando: primero desaparecen las rarezas y al final todo se parece.

@@lab datos/colapso.py

%ok Probado con NumPy 2.5. Necesita el Quijote.

@@out colapso

Aquí el «modelo» es la frecuencia de cada palabra. Con cada generación, las palabras raras que no salen en la muestra desaparecen para siempre: tras 10 generaciones queda solo un tercio del vocabulario. Si en vez de **sustituir** los datos se **acumulan** (los reales se conservan y se añaden los generados), el vocabulario no se pierde. Gerstgrasser y otros (2024) mostraron lo mismo con modelos de verdad: acumular evita el colapso.

La lección práctica: los datos sintéticos **complementan** a los reales, no los sustituyen. Y la web de hoy ya contiene mucho texto generado por modelos, así que conviene saber de qué fecha son tus datos.

### Licencias y responsabilidad

- Las **condiciones de uso** de algunos modelos limitan usar sus salidas para entrenar otros modelos, o imponen condiciones al resultado. Léelas antes de generar millones de ejemplos.
- Los datos sintéticos heredan los **sesgos y errores** del modelo que los genera. Evalúa el modelo final, no solo los datos.
- Documenta qué modelo generó qué, con qué *prompts*. Es lo que permite reproducirlo y depurarlo.

### Ejercicios

?? Generas 100.000 explicaciones con el mismo *prompt* y una temperatura de 0,7. Al deduplicar quitas el 70%. ¿Qué cambiarías? || Aumentar la diversidad de entrada: partir de semillas distintas (temas, páginas web), variar público, formato y estilo. Subir la temperatura ayuda poco y empeora la calidad.
?? ¿Por qué hacer *rejection sampling* con más muestras por pregunta mejora los datos más allá de la cantidad? || Porque las preguntas difíciles solo consiguen respuestas correctas con muchas muestras: sin ellas, el conjunto de datos solo cubre lo que el modelo ya sabía hacer.
?? Destilas un modelo razonador grande en uno de 1.000 millones. El pequeño escribe razonamientos larguísimos que no llegan a la respuesta. ¿Qué pruebas? || Filtrar ejemplos por longitud o elegir los razonamientos más cortos que aciertan, revisar que el pequeño tenga suficiente contexto para entrenar con ellos, y considerar una fase de RL posterior con recompensa por acertar (capítulo [[zrl]]).

### Fuentes

- Gunasekar y otros, [Textbooks Are All You Need](https://arxiv.org/abs/2306.11644) (2023).
- Hugging Face, [Cosmopedia](https://huggingface.co/blog/cosmopedia) (2024).
- Maini y otros, [Rephrasing the Web (WRAP)](https://arxiv.org/abs/2401.16380) (2024).
- Wang y otros, [Self-Instruct](https://arxiv.org/abs/2212.10560) (2022); Xu y otros, [Magpie](https://arxiv.org/abs/2406.08464) (2024).
- DeepSeek-AI, [DeepSeek-R1](https://arxiv.org/abs/2501.12948) (2025).
- Shumailov y otros, [AI models collapse when trained on recursively generated data](https://www.nature.com/articles/s41586-024-07566-y) (Nature, 2024); Gerstgrasser y otros, [Is Model Collapse Inevitable?](https://arxiv.org/abs/2404.01413) (2024).
=====EN=====
%f Reviewed in December 2026 · References: Phi-1, Cosmopedia, WRAP, Nemotron-CC, Magpie, DeepSeek-R1, Shumailov et al. (2024).

!! Today a large part of training data is generated by other models: rewrites of the web, invented textbooks, conversations and step-by-step reasoning. It works very well if you control diversity, verify what can be verified and don't lose sight of real text.

### What it's used for

| Use | Example | Where it goes in |
|---|---|---|
| Rewriting the web | Turning pages into questions and answers, or encyclopaedic style | Pre-training |
| Synthetic textbooks | Explanations of topics generated from scratch | Pre-training and annealing |
| Instructions and conversations | Question-answer pairs for fine-tuning | Post-training |
| Reasoning | Chains of thought from a reasoning model | Distillation |
| Preference data | Good and bad answers, judged by a model | DPO and similar |

### For pre-training

- **Phi-1** (Gunasekar et al., 2023), "Textbooks Are All You Need": a 1.3-billion-parameter model trained on about 7 billion tokens (filtered web plus about 1 billion tokens of synthetic textbooks and exercises) reached 50.6% on HumanEval, above much bigger models.
- **Cosmopedia** (Hugging Face, 2024): about 25 billion tokens of textbooks, articles and stories generated with Mixtral. So that it doesn't always produce the same thing, each *prompt* starts from a different topic or web page and asks for a specific audience (children, university students…).
- **Rephrasing**: WRAP (Maini et al., 2024) rewrote the web in styles such as "Wikipedia" or "question and answer" and trained about 3 times faster. Nemotron-CC uses the same idea to recover medium-quality text instead of throwing it away (chapter [[yfil]]).

**Diversity is the hard part.** If you ask a thousand times for "write a text about photosynthesis", you get a thousand near-identical texts. Techniques that work: start from real seeds (web pages, topics from a long list), vary the audience, format and style, and deduplicate the result (chapter [[yded]]).

### For post-training

- **Self-Instruct** (Wang et al., 2022): a model generates new instructions from a few examples, and answers for them. That's how Alpaca was made.
- **Magpie** (Xu et al., 2024): an already fine-tuned model is given only the start of the chat template (what comes before the user's question) and it "invents" a typical question itself, which it then answers. It produces varied instructions without writing any *prompt*.
- **Reasoning distillation:** DeepSeek-R1 generated about 800,000 examples with reasoning and used them to fine-tune smaller Qwen and Llama models, which improved a lot in maths and code. It is today the cheapest way to give a small model reasoning ability.

### Generate and verify

A model that generates data makes mistakes. When the answer can be checked (maths, code with tests, formats), what works is **generating many and keeping only the correct ones** (*rejection sampling*):

@@lab datos/verificar.py

%ok Tested with Python 3.12.

@@out verificar

- Without verification, half the examples would be wrong: the model would learn to make mistakes.
- With one sample per question, you only get examples for the easy questions: hardly any of the hard ones (27 of 224).
- With 16 samples, there are correct examples for 162 of the 224 hard ones. Generating more pays off, because the hard questions are the ones that teach the most.

When there's no automatic way to verify, a model is used as a judge (chapter [[yjue]]), with its biases.

### Model collapse

Shumailov et al. (Nature, 2024) showed that if each generation of models is trained **only** on what the previous one generated, the distribution keeps narrowing: first the rarities disappear and in the end everything looks alike.

@@lab datos/colapso.py

%ok Tested with NumPy 2.5. It needs the Quijote.

@@out colapso

Here the "model" is the frequency of each word. With each generation, the rare words that don't come up in the sample disappear for good: after 10 generations only a third of the vocabulary is left. If instead of **replacing** the data you **accumulate** it (the real data is kept and the generated data added), the vocabulary isn't lost. Gerstgrasser et al. (2024) showed the same with real models: accumulating avoids collapse.

The practical lesson: synthetic data **complements** real data, it doesn't replace it. And today's web already contains a lot of model-generated text, so it's worth knowing how old your data is.

### Licences and responsibility

- The **terms of use** of some models restrict using their outputs to train other models, or impose conditions on the result. Read them before generating millions of examples.
- Synthetic data inherits the **biases and errors** of the model that generates it. Evaluate the final model, not just the data.
- Document which model generated what, with which *prompts*. That's what makes it reproducible and debuggable.

### Exercises

?? You generate 100,000 explanations with the same *prompt* at temperature 0.7. Deduplicating removes 70%. What would you change? || Increase input diversity: start from different seeds (topics, web pages), vary audience, format and style. Raising the temperature helps little and hurts quality.
?? Why does rejection sampling with more samples per question improve the data beyond the quantity? || Because the hard questions only get correct answers with many samples: without them, the dataset only covers what the model could already do.
?? You distil a large reasoning model into a 1-billion-parameter one. The small one writes extremely long reasoning that never reaches the answer. What do you try? || Filter examples by length or pick the shortest correct reasoning, check that the small model has enough context to train on them, and consider a later RL phase rewarding correct answers (chapter [[zrl]]).

### Sources

- Gunasekar et al., [Textbooks Are All You Need](https://arxiv.org/abs/2306.11644) (2023).
- Hugging Face, [Cosmopedia](https://huggingface.co/blog/cosmopedia) (2024).
- Maini et al., [Rephrasing the Web (WRAP)](https://arxiv.org/abs/2401.16380) (2024).
- Wang et al., [Self-Instruct](https://arxiv.org/abs/2212.10560) (2022); Xu et al., [Magpie](https://arxiv.org/abs/2406.08464) (2024).
- DeepSeek-AI, [DeepSeek-R1](https://arxiv.org/abs/2501.12948) (2025).
- Shumailov et al., [AI models collapse when trained on recursively generated data](https://www.nature.com/articles/s41586-024-07566-y) (Nature, 2024); Gerstgrasser et al., [Is Model Collapse Inevitable?](https://arxiv.org/abs/2404.01413) (2024).
