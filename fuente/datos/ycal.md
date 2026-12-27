%f Revisado en diciembre de 2026 · Referencias: DoReMi, RegMix, UniMax, Llama 3, OLMo 2, SmolLM2.

!! Con los datos ya limpios, falta decidir cuánto de cada cosa (web, código, matemáticas, libros, cada idioma) y en qué orden. La mezcla cambia mucho lo que sabe el modelo. Hoy se entrena por fases: mucha web al principio y, al final, mientras el learning rate baja, una mezcla de alta calidad.

### El dilema de la mezcla

Cada fuente compite por el mismo presupuesto de tokens. Más código mejora la programación y algo el razonamiento, pero quita sitio a la web. Más español mejora el español, pero quita inglés, que es la mayor fuente de conocimiento.

Este laboratorio lo muestra a escala diminuta: un modelo de bigramas de caracteres entrenado con un presupuesto fijo de texto, mezclando español (el Quijote) e inglés (este libro):

@@lab datos/mezcla.py

%ok Probado con Python 3.12. Necesita el Quijote y los capítulos de `fuente/base`.

@@out mezcla

Lo que muestra la primera tabla, en bits por carácter (menos es mejor):

- Cada idioma mejora cuanta más parte del presupuesto recibe, y empeora el otro.
- La relación no es lineal. Pasar del 100% al 90% de español apenas cuesta en español (de 3,255 a 3,291) y mejora mucho el inglés (de 5,33 a 4,42). Un poco de cada fuente rinde mucho.

En modelos reales pasa algo parecido, con un matiz importante: los idiomas y dominios **se ayudan entre sí** (transferencia). El inglés mejora el razonamiento en español, y el código mejora el razonamiento en general. Por eso las mezclas reales no se deciden solo por idioma.

### Muestreo por temperatura y UniMax

Con muchos idiomas de tamaños muy distintos, la mezcla «natural» (proporcional a lo disponible) casi ignora los pequeños. El **muestreo por temperatura** reparte con probabilidad proporcional a (tamaño)^(1/T). La segunda tabla de la salida lo muestra: con T = 1 el euskera no recibe nada; con T = 5, un 12%.

El riesgo: un idioma pequeño muy repetido se memoriza. **UniMax** (Chung y otros, 2023) lo resuelve repartiendo el presupuesto lo más uniformemente posible, pero con un máximo de **épocas** por idioma (por ejemplo, 4, de acuerdo con lo que se sabe de repetir datos, capítulo [[escala]]).

### Buscar la mezcla con modelos pequeños

Probar mezclas con modelos grandes es carísimo. Los métodos actuales usan modelos pequeños como guía:

- **DoReMi** (Xie y otros, 2023): un modelo pequeño aprende qué dominios le cuestan más que a un modelo de referencia, y les da más peso. En The Pile mejoró en todos los dominios y llegó a la precisión del modelo de referencia 2,6 veces más rápido.
- **RegMix** (Liu y otros, 2024): se entrenan cientos de modelos diminutos con mezclas aleatorias, se ajusta una regresión que predice la pérdida a partir de la mezcla, y se elige la mejor mezcla predicha.
- **Leyes de mezcla** (Ye y otros, 2024): funciones que predicen la pérdida de cada dominio a partir de las proporciones, ajustadas con pocos experimentos.

Lo que estos métodos optimizan es una pérdida o una evaluación concreta. Elegir qué medir sigue siendo decisión tuya (capítulo [[yest]]).

### Entrenar por fases

Los modelos abiertos recientes no usan una mezcla fija durante todo el entrenamiento:

1. **Preentrenamiento principal:** mucha web filtrada, con algo de código, matemáticas y otros idiomas.
2. **Recocido** (*annealing*) o **mid-training:** en la parte final, mientras el learning rate baja (por ejemplo, la fase de caída del programador WSD, capítulo [[zopt]]), se cambia a una mezcla de alta calidad: matemáticas, código, datos de instrucciones, textos educativos y sintéticos.
3. **Contexto largo:** una fase corta con documentos largos para ampliar la ventana.

Llama 3 hizo recocido con datos de alta calidad al final y vio mejoras importantes en sus modelos pequeños. OLMo 2 publicó su mezcla de mid-training («Dolmino») y SmolLM2 entrenó en varias fases, ajustando la mezcla entre una y otra según las evaluaciones.

**El recocido como herramienta de medida.** Llama 3 también usó el recocido para evaluar conjuntos de datos pequeños: tomar un checkpoint a medio entrenar, recocerlo con un 30% del conjunto candidato, y ver cuánto mejora. Es mucho más barato que entrenar desde cero.

!n El orden de los datos más allá de estas fases (el *curriculum learning* clásico, de lo fácil a lo difícil) tiene resultados poco consistentes en preentrenamiento. La parte que sí funciona de forma fiable es dejar lo mejor para el final.

### Fallos típicos

- **Evaluar la mezcla solo con la pérdida media:** la pérdida global puede bajar mientras empeora el dominio que te importa. Mide por dominio.
- **Contaminar en el recocido:** los datos de alta calidad del final suelen parecerse mucho a los exámenes. Descontamina también esta fase (capítulo [[yded]]).
- **Repetir demasiado un dominio pequeño:** cuenta las épocas de cada fuente, no solo las del total.

### Ejercicios

?? Tienes 600.000 millones de tokens en catalán y quieres entrenar con 10 billones en total. Con un máximo de 4 épocas, ¿qué porcentaje como mucho puede ser catalán? || 4 × 0,6 = 2,4 billones de tokens, el 24% del total.
?? ¿Por qué se deja la mezcla de alta calidad para cuando baja el learning rate? || Porque con el learning rate bajo el modelo «asienta» lo último que ve sin olvidarlo enseguida. Los datos mejores al final tienen el mayor efecto sobre el modelo final.
?? Con muestreo por temperatura T = 3, ¿qué proporción reciben dos idiomas con 900 y 100 tokens? || 900^(1/3) ≈ 9,65 y 100^(1/3) ≈ 4,64. Proporciones: 67,5% y 32,5%, frente al 90% y 10% sin temperatura.

### Fuentes

- Xie y otros, [DoReMi](https://arxiv.org/abs/2305.10429) (2023).
- Liu y otros, [RegMix](https://arxiv.org/abs/2407.01492) (2024).
- Ye y otros, [Data Mixing Laws](https://arxiv.org/abs/2403.16952) (2024).
- Chung y otros, [UniMax](https://arxiv.org/abs/2304.09151) (2023).
- Meta, [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) (2024), secciones de mezcla y recocido.
- OLMo Team, [2 OLMo 2 Furious](https://arxiv.org/abs/2501.00656) (2025); Allal y otros, [SmolLM2](https://arxiv.org/abs/2502.02737) (2025).
=====EN=====
%f Reviewed in December 2026 · References: DoReMi, RegMix, UniMax, Llama 3, OLMo 2, SmolLM2.

!! With the data already clean, you still have to decide how much of each thing (web, code, maths, books, each language) and in what order. The mixture changes a lot what the model knows. Today training is done in phases: lots of web at the start and, at the end, while the learning rate goes down, a high-quality mixture.

### The mixture dilemma

Each source competes for the same token budget. More code improves programming and somewhat improves reasoning, but takes space from the web. More Spanish improves Spanish, but takes away English, which is the largest source of knowledge.

This lab shows it at a tiny scale: a character bigram model trained on a fixed text budget, mixing Spanish (the Quijote) and English (this book):

@@lab datos/mezcla.py

%ok Tested with Python 3.12. It needs the Quijote and the chapters in `fuente/base`.

@@out mezcla

What the first table shows, in bits per character (lower is better):

- Each language improves the bigger its share of the budget, and the other one gets worse.
- The relationship isn't linear. Going from 100% to 90% Spanish costs Spanish very little (from 3.255 to 3.291) and improves English a lot (from 5.33 to 4.42). A little of each source goes a long way.

In real models something similar happens, with an important twist: languages and domains **help each other** (transfer). English improves reasoning in Spanish, and code improves reasoning in general. That's why real mixtures aren't decided by language alone.

### Temperature sampling and UniMax

With many languages of very different sizes, the "natural" mixture (proportional to what's available) almost ignores the small ones. **Temperature sampling** allocates with probability proportional to (size)^(1/T). The second table of the output shows it: with T = 1, Basque gets nothing; with T = 5, 12%.

The risk: a small language repeated many times gets memorized. **UniMax** (Chung et al., 2023) solves this by spreading the budget as uniformly as possible, but with a maximum number of **epochs** per language (for example, 4, in line with what is known about repeating data, chapter [[escala]]).

### Finding the mixture with small models

Trying mixtures with large models is very expensive. Current methods use small models as a guide:

- **DoReMi** (Xie et al., 2023): a small model learns which domains it finds harder than a reference model does, and gives them more weight. On The Pile it improved on every domain and reached the reference model's accuracy 2.6 times faster.
- **RegMix** (Liu et al., 2024): hundreds of tiny models are trained on random mixtures, a regression is fitted that predicts the loss from the mixture, and the best predicted mixture is chosen.
- **Mixing laws** (Ye et al., 2024): functions that predict each domain's loss from the proportions, fitted with a few experiments.

What these methods optimize is a specific loss or evaluation. Choosing what to measure is still your decision (chapter [[yest]]).

### Training in phases

Recent open models don't use a fixed mixture for the whole run:

1. **Main pre-training:** lots of filtered web, with some code, maths and other languages.
2. **Annealing** or **mid-training:** in the final part, while the learning rate goes down (for example, the decay phase of the WSD scheduler, chapter [[zopt]]), you switch to a high-quality mixture: maths, code, instruction data, educational and synthetic texts.
3. **Long context:** a short phase with long documents to extend the window.

Llama 3 annealed on high-quality data at the end and saw significant gains in its small models. OLMo 2 published its mid-training mixture ("Dolmino") and SmolLM2 trained in several phases, adjusting the mixture between them according to the evaluations.

**Annealing as a measuring tool.** Llama 3 also used annealing to evaluate small datasets: take a half-trained checkpoint, anneal it with 30% of the candidate dataset, and see how much it improves. It's much cheaper than training from scratch.

!n Data ordering beyond these phases (classic *curriculum learning*, from easy to hard) has inconsistent results in pre-training. The part that reliably works is saving the best for last.

### Typical failures

- **Evaluating the mixture by the average loss alone:** the overall loss can go down while the domain you care about gets worse. Measure per domain.
- **Contaminating during annealing:** the high-quality data at the end often looks a lot like the benchmarks. Decontaminate this phase too (chapter [[yded]]).
- **Repeating a small domain too much:** count the epochs of each source, not just of the total.

### Exercises

?? You have 600 billion tokens in Catalan and want to train on 10 trillion in total. With a maximum of 4 epochs, what is the largest share Catalan can have? || 4 × 0.6 = 2.4 trillion tokens, 24% of the total.
?? Why is the high-quality mixture left for when the learning rate goes down? || Because with a low learning rate the model "settles" what it sees last without quickly forgetting it. The best data at the end has the greatest effect on the final model.
?? With temperature sampling T = 3, what share do two languages with 900 and 100 tokens get? || 900^(1/3) ≈ 9.65 and 100^(1/3) ≈ 4.64. Shares: 67.5% and 32.5%, compared with 90% and 10% without temperature.

### Sources

- Xie et al., [DoReMi](https://arxiv.org/abs/2305.10429) (2023).
- Liu et al., [RegMix](https://arxiv.org/abs/2407.01492) (2024).
- Ye et al., [Data Mixing Laws](https://arxiv.org/abs/2403.16952) (2024).
- Chung et al., [UniMax](https://arxiv.org/abs/2304.09151) (2023).
- Meta, [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) (2024), sections on mixture and annealing.
- OLMo Team, [2 OLMo 2 Furious](https://arxiv.org/abs/2501.00656) (2025); Allal et al., [SmolLM2](https://arxiv.org/abs/2502.02737) (2025).
