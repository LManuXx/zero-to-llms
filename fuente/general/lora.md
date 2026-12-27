!! Ajustar (*fine-tuning*) es seguir entrenando un modelo ya hecho con tus datos. LoRA lo abarata: congela los pesos originales y entrena solo dos matrices pequeñas por capa, con lo que basta una fracción mínima de la memoria.

### Cuándo ajustar y cuándo no

Antes de ajustar, prueba un buen prompt (capítulo [[prompt]]) y, si necesitas datos propios, un RAG (capítulo [[rag]]).

| Necesitas… | Mejor opción |
|---|---|
| Que use información que cambia o que tiene que citar | RAG |
| Un formato, un estilo o un tono muy concretos y estables | Ajuste |
| Una tarea estrecha y repetida con muchos ejemplos (clasificar, extraer) | Ajuste, a menudo de un modelo pequeño |
| Que «aprenda» hechos nuevos | Normalmente RAG: el ajuste fija mal los hechos y puede aumentar las invenciones |

### El problema de memoria

Ajustar todos los pesos con AdamW gasta unos 16 bytes por parámetro (capítulo [[c5]]). Un modelo de 8.000 millones necesitaría unos 128 GB solo para pesos, gradientes y optimizador. Eso no cabe en una gráfica de casa.

### La idea de LoRA

Hu y otros (2021) partieron de una observación: el cambio que necesita una matriz de pesos para adaptarse a una tarea suele tener **rango bajo**. Es decir, se puede escribir como el producto de dos matrices estrechas.

$$ W' = W + (α / r) · B · A

- **W** (d × k) son los pesos originales, **congelados**.
- **A** (r × k) y **B** (d × r) son las únicas que se entrenan. **r** es el rango, por ejemplo 8 o 16.
- **B** empieza a cero, así que al principio el modelo es exactamente el original.
- **α** es un factor de escala. Con α/r fijo, cambiar r no obliga a reajustar el *learning rate*.

Para una matriz de 4.096 × 4.096 con r = 16: en vez de 16,8 millones de números se entrenan 2 × 4.096 × 16 = **131.072**, un 0,78%.

### Laboratorio: LoRA desde cero

@@lab lora.py

%ok Probado con PyTorch 2.16 en CPU, en menos de un minuto.

@@out lora

El cambio que había que aprender tenía rango 4, y LoRA con r = 8 lo aprende hasta error cero entrenando solo un 3% de los números. Al final se **fusiona** B·A dentro de W: el modelo ajustado cuesta lo mismo de usar que el original.

### En la práctica, con peft

Con la librería peft de Hugging Face no hay que escribir nada de lo anterior:

@@lab peft_lora.py

%ok Probado con transformers 5.27 y peft 0.22, sobre un modelo creado al azar para no descargar nada.

@@out peft_lora

Las cuentas cuadran a mano: en cada capa, q y o (512 → 512) suman 16 × 1.024 cada una; k y v (512 → 128, porque hay 2 cabezas de K y V) suman 16 × 640; y las tres del MLP (512 ↔ 1.408) suman 16 × 1.920. Por 8 capas, 1.163.264.

### QLoRA: aún menos memoria

QLoRA (Dettmers y otros, 2023) guarda el modelo congelado en **4 bits** con un formato pensado para pesos (NF4) y entrena LoRA encima en 16 bits. Así ajustaron un modelo de 65.000 millones en una sola gráfica de 48 GB. Un modelo de 8.000 millones en 4 bits ocupa unos 5 GB, y cabe para ajustarlo en una gráfica de 12–16 GB.

### Los datos importan más que la técnica

- **Formato de conversación:** cada ejemplo es un intercambio con la plantilla de chat del modelo.
- **Pérdida solo en las respuestas:** se suele calcular la pérdida solo sobre los tokens del asistente, para que el modelo no aprenda a escribir preguntas.
- **Calidad antes que cantidad:** unos cientos o miles de ejemplos buenos y variados suelen ganar a muchos mediocres.
- **Validación:** guarda ejemplos aparte para comprobar que mejora en tu tarea y que no empeora en otras cosas.

!n Ajustar puede hacer que el modelo olvide cosas que sabía o que pierda parte de su comportamiento seguro. Evalúa también lo que no querías cambiar.

### Valores de partida habituales

No son reglas: son puntos de partida que luego se ajustan con experimentos.

- r = 8–64 y α = r o 2·r.
- LoRA en todas las capas lineales de atención y MLP suele funcionar mejor que solo en q y v.
- *Learning rate* del orden de 10⁻⁴ para LoRA, unas diez veces mayor que para un ajuste completo.
- 1–3 épocas. Si la pérdida de validación sube, estás memorizando.

?? ¿Cuántos parámetros entrena LoRA con r = 8 en una matriz de 2.048 × 8.192? || r × (2.048 + 8.192) = 8 × 10.240 = 81.920.
?? ¿Por qué B empieza a cero? || Para que al principio B·A = 0 y el modelo sea exactamente el original. El ajuste parte de lo que ya sabe.
?? Quieres que un asistente responda sobre los productos de tu tienda, que cambian cada semana. ¿Ajuste o RAG? || RAG: la información cambia a menudo y conviene citarla. El ajuste podría servir para el tono, no para los datos.
=====EN=====
!! Fine-tuning means continuing to train an existing model on your data. LoRA makes it cheap: it freezes the original weights and trains only two small matrices per layer, so a tiny fraction of the memory is enough.

### When to fine-tune and when not to

Before fine-tuning, try a good prompt (chapter [[prompt]]) and, if you need your own data, RAG (chapter [[rag]]).

| You need… | Better option |
|---|---|
| It to use information that changes or must be cited | RAG |
| A very specific, stable format, style or tone | Fine-tuning |
| A narrow, repeated task with many examples (classify, extract) | Fine-tuning, often of a small model |
| It to "learn" new facts | Usually RAG: fine-tuning stores facts poorly and can increase made-up answers |

### The memory problem

Fine-tuning every weight with AdamW takes about 16 bytes per parameter (chapter [[c5]]). An 8-billion-parameter model would need about 128 GB just for weights, gradients and optimizer. That doesn't fit on a home graphics card.

### The LoRA idea

Hu and colleagues (2021) started from an observation: the change a weight matrix needs to adapt to a task usually has **low rank**. That is, it can be written as the product of two narrow matrices.

$$ W' = W + (α / r) · B · A

- **W** (d × k) are the original weights, **frozen**.
- **A** (r × k) and **B** (d × r) are the only ones trained. **r** is the rank, for example 8 or 16.
- **B** starts at zero, so at first the model is exactly the original.
- **α** is a scaling factor. With α/r fixed, changing r doesn't force you to retune the learning rate.

For a 4,096 × 4,096 matrix with r = 16: instead of 16.8 million numbers you train 2 × 4,096 × 16 = **131,072**, or 0.78%.

### Lab: LoRA from scratch

@@lab lora.py

%ok Tested with PyTorch 2.16 on CPU, in under a minute.

@@out lora

The change to be learned had rank 4, and LoRA with r = 8 learns it to zero error while training only 3% of the numbers. At the end B·A is **merged** into W: the fine-tuned model costs the same to run as the original.

### In practice, with peft

With Hugging Face's peft library you don't have to write any of the above:

@@lab peft_lora.py

%ok Tested with transformers 5.27 and peft 0.22, on a randomly created model so nothing is downloaded.

@@out peft_lora

The numbers add up by hand: in each layer, q and o (512 → 512) contribute 16 × 1,024 each; k and v (512 → 128, because there are 2 K/V heads) contribute 16 × 640; and the three MLP matrices (512 ↔ 1,408) contribute 16 × 1,920. Over 8 layers, 1,163,264.

### QLoRA: even less memory

QLoRA (Dettmers et al., 2023) stores the frozen model in **4 bits** using a format designed for weights (NF4) and trains LoRA on top in 16 bits. That is how they fine-tuned a 65-billion-parameter model on a single 48 GB card. An 8-billion-parameter model in 4 bits takes about 5 GB, and fits for fine-tuning on a 12–16 GB card.

### Data matters more than technique

- **Conversation format:** each example is an exchange using the model's chat template.
- **Loss on answers only:** the loss is usually computed only on the assistant's tokens, so the model doesn't learn to write questions.
- **Quality over quantity:** a few hundred or thousand good, varied examples usually beat many mediocre ones.
- **Validation:** keep examples aside to check that it improves on your task and doesn't get worse at other things.

!n Fine-tuning can make the model forget things it knew or lose part of its safe behaviour. Also evaluate what you didn't want to change.

### Usual starting values

These aren't rules: they are starting points to tune later with experiments.

- r = 8–64 and α = r or 2·r.
- LoRA on every linear layer of attention and the MLP usually works better than only on q and v.
- A learning rate around 10⁻⁴ for LoRA, about ten times higher than for full fine-tuning.
- 1–3 epochs. If the validation loss goes up, you are memorizing.

?? How many parameters does LoRA train with r = 8 on a 2,048 × 8,192 matrix? || r × (2,048 + 8,192) = 8 × 10,240 = 81,920.
?? Why does B start at zero? || So that at first B·A = 0 and the model is exactly the original. Fine-tuning starts from what it already knows.
?? You want an assistant to answer questions about your shop's products, which change every week. Fine-tuning or RAG? || RAG: the information changes often and should be cited. Fine-tuning could help with tone, not with the data.
