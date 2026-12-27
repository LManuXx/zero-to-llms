%f Revisado en diciembre de 2026 · PyTorch 2.16 · Referencias: Kaplan y otros (2020), Chinchilla, Besiroglu y otros (2024), Porian y otros (2024), Gadre y otros (2024), DeepSeek LLM.

!! Con un presupuesto de cómputo fijo hay que elegir entre un modelo grande con pocos datos o uno pequeño con muchos. Las leyes de escala responden midiendo en pequeño: entrenas muchos modelos con varios presupuestos, buscas el tamaño óptimo de cada uno y extrapolas. Hoy casi nadie entrena en el óptimo: los modelos se entrenan con muchos más datos para que sean baratos de usar.

### La pregunta

El capítulo [[escala]] presenta las leyes de escala. El cómputo de entrenamiento es aproximadamente

$$ C ≈ 6 · N · D

donde N son los parámetros y D los tokens. Con C fijo, si duplicas N tienes que dividir D entre dos. ¿Qué reparto da la menor pérdida?

- **Kaplan y otros (2020)** concluyeron que convenía crecer sobre todo en parámetros: el tamaño óptimo crecía como C elevado a 0,73.
- **Chinchilla (Hoffmann y otros, 2022)** encontró que hay que crecer igual en las dos cosas: N y D crecen como C elevado a 0,5, lo que da unos **20 tokens por parámetro**.
- **Porian y otros (2024)** explicaron la discrepancia: Kaplan no contaba el coste de la última capa, usaba un calentamiento demasiado largo para los modelos pequeños y no ajustaba los hiperparámetros a cada escala. Corrigiendo esas tres cosas, se reproduce Chinchilla.
- **Besiroglu y otros (2024)** intentaron reproducir uno de los tres métodos de Chinchilla y vieron que el ajuste publicado no encajaba ni con los datos ni con los otros dos métodos; con un ajuste corregido, el resultado vuelve a ser compatible con unos 20 tokens por parámetro.

### Laboratorio: IsoFLOP en miniatura

El método IsoFLOP de Chinchilla: para cada presupuesto C, entrena varios tamaños de modelo, cada uno con los tokens que permite C. La pérdida dibuja una U en función de N; su mínimo es el tamaño óptimo para ese presupuesto. Repitiéndolo con varios presupuestos, se ve cómo crece el óptimo.

@@lab research/escala_mini.py

%ok Probado con PyTorch 2.16 en CPU (16 núcleos, unos 40 minutos). Necesita `mini.py` y el Quijote.

@@out escala_mini

Cómo leerlo:

- **Con el presupuesto más pequeño, el mejor modelo es el más pequeño probado.** El mínimo está en el borde del rango, así que no se puede ajustar: habría que probar modelos aún menores. Es un error típico al diseñar un barrido, y el script lo detecta en lugar de dar un número sin sentido.
- **Con los otros dos sí hay una U,** y el óptimo pasa de unos 140.000 a unos 280.000 parámetros al triplicar el cómputo.
- **El exponente sale 0,65,** entre el 0,5 de Chinchilla y el 0,73 de Kaplan. Con solo dos puntos, un único modelo por tamaño y un learning rate fijo para todos, no es una medida fiable: es un ejemplo de cómo se hace, no un resultado. Porian y otros mostraron precisamente que no ajustar los hiperparámetros a cada tamaño desplaza el exponente.
- **El óptimo sale en 60–90 tokens por parámetro,** no en 20. El número depende del tipo de datos, del tokenizador (aquí, caracteres) y de cómo se cuentan los parámetros (aquí, sin embeddings). El 20 de Chinchilla no es una constante universal.
- **Cerca del óptimo, la curva es plana:** con 3 × 10¹³ FLOPs, modelos entre 150.000 y 600.000 parámetros quedan a menos de 0,01 del mejor. Por eso salirse del óptimo cuesta poco, y se puede elegir un modelo más pequeño de lo óptimo sin perder mucho.

!n Para un estudio de verdad: más tamaños, al menos cuatro o cinco presupuestos, varias semillas, el learning rate ajustado en cada tamaño y comprobar que el mínimo no cae en un borde. «A Hitchhiker's Guide to Scaling Law Estimation» (Choshen y otros, 2024) recoge muchos consejos prácticos.

### Más allá del óptimo: sobreentrenar

El óptimo de Chinchilla minimiza el coste de **entrenar**. Pero un modelo se usa millones de veces, y un modelo más pequeño es más barato de servir. Por eso hoy se entrena con muchos más tokens por parámetro:

| Modelo | Parámetros | Tokens | Tokens por parámetro |
|---|---|---|---|
| Chinchilla | 70.000 millones | 1,4 billones | 20 |
| Llama 3 8B | 8.000 millones | más de 15 billones | casi 2.000 |
| SmolLM3 | 3.000 millones | 11,2 billones | unos 3.700 |

Gadre y otros (2024) entrenaron 104 modelos y mostraron que la pérdida de los modelos sobreentrenados también sigue leyes predecibles, y que se puede predecir la nota media en exámenes a partir de la pérdida.

### Leyes de escala para hiperparámetros

También se puede medir cómo cambian el learning rate y el tamaño de lote óptimos con el cómputo. DeepSeek LLM (2024) ajustó leyes de este tipo con modelos pequeños y las usó para elegir los de sus modelos de 7.000 y 67.000 millones; además, midió el tamaño del modelo en FLOPs por token en vez de en parámetros, porque así la ley encajaba mejor. Es la alternativa a μP para transferir hiperparámetros (capítulo [[zopt]]).

### Para qué sirven en investigación

- **Decidir el tamaño** de un entrenamiento antes de lanzarlo.
- **Comparar ideas a varias escalas:** si una mejora solo cambia la constante y no la pendiente, se mantiene; si se reduce al crecer, desaparecerá (capítulo [[zabl]]).
- **Predecir y vigilar:** si a mitad del entrenamiento la pérdida se aleja de la curva prevista, algo va mal (capítulo [[zpre]]).

### Ejercicios

?? Tienes cómputo para entrenar un modelo de 1.000 millones de parámetros con 20.000 millones de tokens. Tu modelo se usará muchísimo. ¿Qué harías con ese mismo cómputo? || Entrenar un modelo más pequeño (por ejemplo, de 300 a 500 millones) con más tokens. La pérdida será algo peor, pero el modelo será mucho más barato de servir, y cerca del óptimo la curva es plana.
?? En tu barrido IsoFLOP, el mejor modelo de un presupuesto es el más grande que probaste. ¿Qué haces? || Añadir tamaños más grandes a ese presupuesto. Si el mínimo está en el borde, el óptimo real está fuera del rango y cualquier ajuste será una extrapolación sin base.
?? ¿Por qué el laboratorio da 60–90 tokens por parámetro y no 20? || Porque el número depende de los datos, del tokenizador, de cómo se cuentan los parámetros y de los hiperparámetros. Aquí hay caracteres, un texto muy pequeño, parámetros sin embeddings y un learning rate fijo. El 20 de Chinchilla vale para su configuración.

### Fuentes

- Kaplan y otros, [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) (2020).
- Hoffmann y otros, [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) (2022), Chinchilla.
- Besiroglu y otros, [Chinchilla Scaling: A replication attempt](https://arxiv.org/abs/2404.10102) (2024).
- Porian y otros, [Resolving Discrepancies in Compute-Optimal Scaling of Language Models](https://arxiv.org/abs/2406.19146) (2024).
- Gadre y otros, [Language models scale reliably with over-training and on downstream tasks](https://arxiv.org/abs/2403.08540) (2024).
- DeepSeek-AI, [DeepSeek LLM: Scaling Open-Source Language Models with Longtermism](https://arxiv.org/abs/2401.02954) (2024).
- Choshen y otros, [A Hitchhiker's Guide to Scaling Law Estimation](https://arxiv.org/abs/2410.11840) (2024).
=====EN=====
%f Reviewed in December 2026 · PyTorch 2.16 · References: Kaplan et al. (2020), Chinchilla, Besiroglu et al. (2024), Porian et al. (2024), Gadre et al. (2024), DeepSeek LLM.

!! With a fixed compute budget you have to choose between a big model with little data or a small one with a lot. Scaling laws answer by measuring small: you train many models at several budgets, find each budget's optimal size and extrapolate. Today almost nobody trains at the optimum: models are trained on far more data so they're cheap to use.

### The question

Chapter [[escala]] introduces scaling laws. Training compute is roughly

$$ C ≈ 6 · N · D

where N is the parameters and D the tokens. With C fixed, if you double N you have to halve D. Which split gives the lowest loss?

- **Kaplan et al. (2020)** concluded it paid to grow mostly in parameters: the optimal size grew as C to the power 0.73.
- **Chinchilla (Hoffmann et al., 2022)** found you should grow both equally: N and D grow as C to the power 0.5, which gives about **20 tokens per parameter**.
- **Porian et al. (2024)** explained the discrepancy: Kaplan didn't count the last layer's cost, used a warmup too long for the small models and didn't tune hyperparameters at each scale. Fixing those three things reproduces Chinchilla.
- **Besiroglu et al. (2024)** tried to reproduce one of Chinchilla's three methods and found the published fit matched neither the data nor the other two methods; with a corrected fit, the result is again consistent with about 20 tokens per parameter.

### Lab: IsoFLOP in miniature

Chinchilla's IsoFLOP method: for each budget C, train several model sizes, each with the tokens C allows. The loss traces a U as a function of N; its minimum is the optimal size for that budget. Repeating it for several budgets shows how the optimum grows.

@@lab research/escala_mini.py

%ok Tested with PyTorch 2.16 on CPU (16 cores, about 40 minutes). It needs `mini.py` and the Quijote.

@@out escala_mini

How to read it:

- **With the smallest budget, the best model is the smallest one tried.** The minimum is at the edge of the range, so it can't be fitted: you'd need to try even smaller models. It's a typical mistake when designing a sweep, and the script detects it instead of giving a meaningless number.
- **With the other two there is a U,** and the optimum goes from about 140,000 to about 280,000 parameters when compute triples.
- **The exponent comes out at 0.65,** between Chinchilla's 0.5 and Kaplan's 0.73. With only two points, a single model per size and one fixed learning rate for all, it isn't a reliable measurement: it's an example of how it's done, not a result. Porian et al. showed precisely that not tuning hyperparameters at each size shifts the exponent.
- **The optimum lands at 60–90 tokens per parameter,** not 20. The number depends on the kind of data, the tokenizer (here, characters) and how parameters are counted (here, without embeddings). Chinchilla's 20 isn't a universal constant.
- **Near the optimum the curve is flat:** at 3 × 10¹³ FLOPs, models between 150,000 and 600,000 parameters are within 0.01 of the best. That's why straying from the optimum costs little, and you can pick a smaller-than-optimal model without losing much.

!n For a real study: more sizes, at least four or five budgets, several seeds, the learning rate tuned at each size, and checking that the minimum doesn't fall on an edge. "A Hitchhiker's Guide to Scaling Law Estimation" (Choshen et al., 2024) collects a lot of practical advice.

### Beyond the optimum: over-training

Chinchilla's optimum minimizes the cost of **training**. But a model is used millions of times, and a smaller model is cheaper to serve. That's why today models are trained on far more tokens per parameter:

| Model | Parameters | Tokens | Tokens per parameter |
|---|---|---|---|
| Chinchilla | 70 billion | 1.4 trillion | 20 |
| Llama 3 8B | 8 billion | over 15 trillion | almost 2,000 |
| SmolLM3 | 3 billion | 11.2 trillion | about 3,700 |

Gadre et al. (2024) trained 104 models and showed that the loss of over-trained models also follows predictable laws, and that average benchmark scores can be predicted from the loss.

### Scaling laws for hyperparameters

You can also measure how the optimal learning rate and batch size change with compute. DeepSeek LLM (2024) fitted laws of this kind with small models and used them to choose those of its 7- and 67-billion-parameter models; it also measured model size in FLOPs per token rather than in parameters, because the law fitted better that way. It's the alternative to μP for transferring hyperparameters (chapter [[zopt]]).

### What they're for in research

- **Deciding the size** of a training run before launching it.
- **Comparing ideas at several scales:** if an improvement only changes the constant and not the slope, it holds; if it shrinks as things grow, it will disappear (chapter [[zabl]]).
- **Predicting and monitoring:** if halfway through training the loss drifts from the predicted curve, something is wrong (chapter [[zpre]]).

### Exercises

?? You have compute to train a 1-billion-parameter model on 20 billion tokens. Your model will be used a lot. What would you do with that same compute? || Train a smaller model (say, 300 to 500 million) on more tokens. The loss will be somewhat worse, but the model will be much cheaper to serve, and near the optimum the curve is flat.
?? In your IsoFLOP sweep, a budget's best model is the largest one you tried. What do you do? || Add larger sizes to that budget. If the minimum is on the edge, the real optimum is outside the range and any fit will be an unfounded extrapolation.
?? Why does the lab give 60–90 tokens per parameter and not 20? || Because the number depends on the data, the tokenizer, how parameters are counted and the hyperparameters. Here there are characters, a very small text, non-embedding parameters and a fixed learning rate. Chinchilla's 20 holds for its configuration.

### Sources

- Kaplan et al., [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) (2020).
- Hoffmann et al., [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) (2022), Chinchilla.
- Besiroglu et al., [Chinchilla Scaling: A replication attempt](https://arxiv.org/abs/2404.10102) (2024).
- Porian et al., [Resolving Discrepancies in Compute-Optimal Scaling of Language Models](https://arxiv.org/abs/2406.19146) (2024).
- Gadre et al., [Language models scale reliably with over-training and on downstream tasks](https://arxiv.org/abs/2403.08540) (2024).
- DeepSeek-AI, [DeepSeek LLM: Scaling Open-Source Language Models with Longtermism](https://arxiv.org/abs/2401.02954) (2024).
- Choshen et al., [A Hitchhiker's Guide to Scaling Law Estimation](https://arxiv.org/abs/2410.11840) (2024).
