!! Si aumentas el tamaño del modelo, los datos y el cómputo, la pérdida baja de forma predecible. Con una fórmula se puede elegir qué tamaño y cuántos tokens usar antes de gastar nada.

### La observación

En 2020, Kaplan y otros entrenaron muchos modelos de distintos tamaños y vieron algo sorprendente: al dibujar la pérdida frente al cómputo en escala logarítmica, salían líneas casi rectas. Eso permite **extrapolar**: entrenar modelos pequeños y baratos para predecir cómo irá uno grande.

### Chinchilla: cuántos datos por parámetro

En 2022, el equipo de Chinchilla (DeepMind) volvió a hacer las cuentas con más cuidado. Su conclusión: muchos modelos de la época eran demasiado grandes para los datos que leían. Para un presupuesto de cómputo fijo, conviene crecer tamaño y datos a la par, con **unos 20 tokens por parámetro**.

Lo demostraron entrenando Chinchilla, de 70.000 millones de parámetros, con 1,4 billones de tokens. Con el mismo cómputo que Gopher (280.000 millones de parámetros y 300.000 millones de tokens), lo superó en casi todo.

La fórmula que ajustaron tiene tres términos:

$$ pérdida(N, D) = E + A / N^α + B / D^β

- **E:** la pérdida mínima posible, la entropía del propio texto. Ni un modelo infinito baja de ahí.
- **A / N^α:** lo que se pierde por tener un modelo finito (N parámetros).
- **B / D^β:** lo que se pierde por leer datos finitos (D tokens).

Y el cómputo es el de siempre:

$$ C ≈ 6 · N · D

Para un C fijo, si subes N tienes que bajar D. Hay un punto óptimo.

### Las cuentas, en código

Este laboratorio usa los coeficientes re-estimados por Epoch AI en 2024, que corrigieron algunos problemas del ajuste original:

@@lab escala.py

%ok Probado con NumPy 2.

@@out escala

Fíjate en dos cosas. El cociente D/N sale cerca de 20, como dice Chinchilla. Y con el mismo cómputo, un modelo tres veces más pequeño entrenado con muchos más datos pierde poco: 2,341 frente a 2,308.

### Por qué hoy se «sobreentrena»

Chinchilla optimiza **el coste de entrenar**. Pero un modelo se entrena una vez y se usa millones de veces, y usarlo cuesta según su tamaño. Por eso hoy los modelos pequeños leen muchos más tokens de los que diría Chinchilla:

| Modelo | Parámetros | Tokens | Tokens por parámetro |
|---|---|---|---|
| Chinchilla (2022) | 70.000 M | 1,4 billones | 20 |
| Llama 3 8B (2024) | 8.000 M | más de 15 billones | ~1.900 |
| SmolLM3 (2025) | 3.000 M | 11,2 billones | ~3.700 |

Pagas más al entrenar a cambio de un modelo más barato de usar y mejor de lo que su tamaño haría esperar.

### Qué pasa cuando se acaban los datos

En idiomas con menos texto que el inglés, o con filtros de calidad muy estrictos, los datos únicos se acaban. Muennighoff y otros (2023) midieron que repetir los mismos datos hasta unas 4 veces rinde casi igual que tener datos nuevos. A partir de ahí, cada repetición aporta cada vez menos.

### Lo que las leyes de escala no dicen

- **Predicen la pérdida, no las habilidades.** Una tarea concreta puede mejorar de golpe o poco a poco. Algunas «habilidades emergentes» parecen saltos solo por cómo se mide (Schaeffer y otros, 2023).
- **Dependen de todo lo demás:** datos, arquitectura y receta. Si cambias algo de eso, hay que volver a ajustar la fórmula.
- **No incluyen el cómputo al usar el modelo.** Los modelos de razonamiento muestran una segunda escala: pensar más tiempo al responder también mejora los resultados (capítulo [[razon]]).

!n Para elegir tamaño y datos en un proyecto real, ajusta tu propia ley de escala con modelos pequeños de tu receta. Los coeficientes publicados son una referencia, no una garantía. La especialización de research lo trata a fondo en el capítulo [[zesc]].

?? Si tienes cómputo para 6×10²¹ operaciones y quieres seguir la regla de Chinchilla, ¿qué tamaño elegirías? || Con D = 20·N, C = 6·N·20·N = 120·N². N = √(6×10²¹ / 120) ≈ 7.000 millones de parámetros y unos 140.000 millones de tokens.
?? ¿Por qué Llama 3 8B leyó muchos más tokens de los que recomienda Chinchilla? || Porque un modelo pequeño muy entrenado es más barato de usar. Se paga más al entrenar para ahorrar en cada uso.
=====EN=====
!! If you increase model size, data and compute, the loss falls predictably. With a formula you can choose what size and how many tokens to use before spending anything.

### The observation

In 2020, Kaplan and colleagues trained many models of different sizes and saw something surprising: plotting loss against compute on a log scale gave almost straight lines. That makes it possible to **extrapolate**: train small, cheap models to predict how a big one will do.

### Chinchilla: how much data per parameter

In 2022, the Chinchilla team (DeepMind) redid the maths more carefully. Their conclusion: many models of the time were too big for the data they read. For a fixed compute budget, size and data should grow together, at **about 20 tokens per parameter**.

They proved it by training Chinchilla, with 70 billion parameters, on 1.4 trillion tokens. With the same compute as Gopher (280 billion parameters and 300 billion tokens), it beat it on almost everything.

The formula they fitted has three terms:

$$ loss(N, D) = E + A / N^α + B / D^β

- **E:** the lowest possible loss, the entropy of the text itself. Not even an infinite model goes below it.
- **A / N^α:** what is lost by having a finite model (N parameters).
- **B / D^β:** what is lost by reading finite data (D tokens).

And compute is the usual:

$$ C ≈ 6 · N · D

For a fixed C, if you raise N you must lower D. There is an optimum.

### The numbers, in code

This lab uses the coefficients re-estimated by Epoch AI in 2024, which fixed some problems in the original fit:

@@lab escala.py

%ok Tested with NumPy 2.

@@out escala

Notice two things. The D/N ratio comes out close to 20, as Chinchilla says. And with the same compute, a model three times smaller trained on much more data loses little: 2.341 versus 2.308.

### Why models are "overtrained" today

Chinchilla optimizes **the cost of training**. But a model is trained once and used millions of times, and using it costs according to its size. That is why today's small models read far more tokens than Chinchilla would suggest:

| Model | Parameters | Tokens | Tokens per parameter |
|---|---|---|---|
| Chinchilla (2022) | 70 billion | 1.4 trillion | 20 |
| Llama 3 8B (2024) | 8 billion | over 15 trillion | ~1,900 |
| SmolLM3 (2025) | 3 billion | 11.2 trillion | ~3,700 |

You pay more to train in exchange for a model that is cheaper to run and better than its size would suggest.

### What happens when data runs out

In languages with less text than English, or with very strict quality filters, unique data runs out. Muennighoff and colleagues (2023) measured that repeating the same data up to about 4 times performs almost as well as having new data. Beyond that, each repetition adds less and less.

### What scaling laws don't tell you

- **They predict loss, not skills.** A specific task may improve suddenly or gradually. Some "emergent abilities" look like jumps only because of how they are measured (Schaeffer et al., 2023).
- **They depend on everything else:** data, architecture and recipe. If you change any of that, the formula has to be refitted.
- **They don't include compute at use time.** Reasoning models show a second scale: thinking longer when answering also improves results (chapter [[razon]]).

!n To choose size and data in a real project, fit your own scaling law with small models of your recipe. Published coefficients are a reference, not a guarantee. The research specialization covers this in depth in chapter [[zesc]].

?? If you have compute for 6×10²¹ operations and want to follow the Chinchilla rule, what size would you pick? || With D = 20·N, C = 6·N·20·N = 120·N². N = √(6×10²¹ / 120) ≈ 7 billion parameters and about 140 billion tokens.
?? Why did Llama 3 8B read far more tokens than Chinchilla recommends? || Because a small, heavily trained model is cheaper to run. You pay more for training to save on every use.
