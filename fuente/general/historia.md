!! Las ideas de fondo tienen más de 80 años. Lo que cambió en la última década fue la escala: más datos, más cómputo y una arquitectura, el Transformer, que aprovecha ambos.

### Las fechas que conviene conocer

| Año | Qué pasó | Por qué importa |
|---|---|---|
| 1943 | McCulloch y Pitts describen una «neurona» matemática | La idea de calcular con unidades simples conectadas |
| 1958 | Rosenblatt presenta el perceptrón | La primera red que aprende de ejemplos |
| 1969 | Minsky y Papert publican *Perceptrons* | Muestran límites de las redes de una capa; el interés cae durante años |
| 1986 | Rumelhart, Hinton y Williams popularizan la retropropagación | Ya se pueden entrenar redes de varias capas |
| 1997 | Hochreiter y Schmidhuber proponen la LSTM | Redes recurrentes que recuerdan más tiempo |
| 2012 | AlexNet gana ImageNet con GPUs | Empieza el *deep learning* moderno |
| 2013 | word2vec (Mikolov y otros) | Palabras como vectores con significado |
| 2014 | Seq2seq y la primera atención (Bahdanau y otros) | Traducir mirando la frase de origen |
| 2017 | *Attention Is All You Need*: el Transformer | Solo atención, sin recurrencia: se paraleliza muy bien |
| 2018 | GPT (OpenAI) y BERT (Google) | Preentrenar con texto sin etiquetar y luego ajustar |
| 2020 | GPT-3 (175.000 millones de parámetros) y las leyes de escala | Más grande y más datos funciona de forma predecible |
| 2022 | Chinchilla, InstructGPT y ChatGPT (30 de noviembre) | Cuántos datos hacen falta; cómo convertir un modelo en asistente |
| 2023 | LLaMA y la ola de modelos abiertos | Cualquiera puede descargar pesos y experimentar |
| 2024 | Modelos de razonamiento (o1, septiembre) | Pensar más tiempo antes de contestar |
| 2025 | DeepSeek-R1 (enero) | Razonamiento con RL, publicado en abierto |

### Tres ideas que lo explican casi todo

**1. Aprender de los datos, no de reglas.** Desde el perceptrón, la idea es la misma: una función con parámetros que se ajustan para equivocarse menos (capítulos [[c1]] a [[c4]]).

**2. Representar con vectores.** word2vec mostró que si entrenas a predecir palabras vecinas, las palabras acaban colocadas en un espacio donde la distancia significa algo (capítulo [[c6]]).

**3. Escalar.** El Transformer se puede entrenar en paralelo en miles de GPUs. Al crecer en tamaño y datos, la pérdida baja de forma predecible (capítulo [[escala]]). Esa predecibilidad convenció a la industria de invertir en modelos cada vez mayores.

### Por qué el Transformer ganó

Las redes recurrentes leían el texto palabra a palabra: para procesar la palabra 1.000 había que pasar antes por las 999 anteriores. Eso no se puede repartir bien entre muchas unidades de cálculo. El Transformer procesa todas las posiciones a la vez durante el entrenamiento y deja que cada una mire a las demás con la atención (capítulo [[c8]]). Las GPUs, que son buenas haciendo muchas cosas iguales a la vez, encajan perfectamente.

!n Muchas «novedades» de hoy son ideas antiguas que se vuelven útiles al cambiar la escala o el hardware. Los modelos de estado (SSM), por ejemplo, retoman la idea de las redes recurrentes con trucos para entrenarlas en paralelo.

### Qué ha cambiado después de ChatGPT

- **Post-entrenamiento:** ya no basta con preentrenar. Ajustar con ejemplos, preferencias y refuerzo es lo que convierte un modelo en un asistente útil (capítulos [[lora]] y [[pref]]).
- **Modelos abiertos:** la diferencia con los cerrados se ha reducido mucho, y han aparecido modelos pequeños muy capaces.
- **Razonamiento:** entrenar con refuerzo para que el modelo escriba su razonamiento antes de responder mejora mucho en matemáticas y programación (capítulo [[razon]]).
- **Agentes:** modelos que usan herramientas en varios pasos (capítulo [[agentes]]).

?? ¿Por qué el Transformer se entrena mejor en GPUs que una red recurrente? || Porque procesa todas las posiciones del texto a la vez, mientras que la recurrente tiene que ir una tras otra.
?? ¿Qué aportaron las leyes de escala de 2020? || Mostraron que la pérdida baja de forma predecible al aumentar tamaño, datos y cómputo, lo que permitía planificar modelos más grandes.
=====EN=====
!! The underlying ideas are more than 80 years old. What changed in the last decade was scale: more data, more compute and an architecture, the Transformer, that makes use of both.

### The dates worth knowing

| Year | What happened | Why it matters |
|---|---|---|
| 1943 | McCulloch and Pitts describe a mathematical "neuron" | The idea of computing with simple connected units |
| 1958 | Rosenblatt introduces the perceptron | The first network that learns from examples |
| 1969 | Minsky and Papert publish *Perceptrons* | They show the limits of single-layer networks; interest drops for years |
| 1986 | Rumelhart, Hinton and Williams popularize backpropagation | Multi-layer networks can now be trained |
| 1997 | Hochreiter and Schmidhuber propose the LSTM | Recurrent networks that remember for longer |
| 2012 | AlexNet wins ImageNet using GPUs | Modern deep learning begins |
| 2013 | word2vec (Mikolov et al.) | Words as meaningful vectors |
| 2014 | Seq2seq and the first attention (Bahdanau et al.) | Translating by looking back at the source sentence |
| 2017 | *Attention Is All You Need*: the Transformer | Attention only, no recurrence: it parallelizes very well |
| 2018 | GPT (OpenAI) and BERT (Google) | Pretrain on unlabeled text, then fine-tune |
| 2020 | GPT-3 (175 billion parameters) and scaling laws | Bigger and more data works predictably |
| 2022 | Chinchilla, InstructGPT and ChatGPT (30 November) | How much data is needed; how to turn a model into an assistant |
| 2023 | LLaMA and the wave of open models | Anyone can download weights and experiment |
| 2024 | Reasoning models (o1, September) | Thinking longer before answering |
| 2025 | DeepSeek-R1 (January) | Reasoning with RL, released openly |

### Three ideas that explain almost everything

**1. Learn from data, not rules.** Since the perceptron, the idea has been the same: a function with parameters that are adjusted to make fewer mistakes (chapters [[c1]] to [[c4]]).

**2. Represent with vectors.** word2vec showed that if you train to predict neighbouring words, words end up placed in a space where distance means something (chapter [[c6]]).

**3. Scale.** The Transformer can be trained in parallel on thousands of GPUs. As size and data grow, the loss falls predictably (chapter [[escala]]). That predictability convinced the industry to invest in ever larger models.

### Why the Transformer won

Recurrent networks read text word by word: to process word 1,000 you first had to go through the previous 999. That can't be spread well across many compute units. The Transformer processes every position at once during training and lets each one look at the others through attention (chapter [[c8]]). GPUs, which are good at doing many identical things at once, are a perfect fit.

!n Many of today's "novelties" are old ideas that become useful when scale or hardware changes. State space models (SSMs), for example, revisit the idea of recurrent networks with tricks to train them in parallel.

### What changed after ChatGPT

- **Post-training:** pretraining is no longer enough. Tuning with examples, preferences and reinforcement is what turns a model into a useful assistant (chapters [[lora]] and [[pref]]).
- **Open models:** the gap with closed ones has narrowed a lot, and very capable small models have appeared.
- **Reasoning:** training with reinforcement so the model writes out its reasoning before answering greatly improves math and programming (chapter [[razon]]).
- **Agents:** models that use tools over several steps (chapter [[agentes]]).

?? Why does the Transformer train better on GPUs than a recurrent network? || Because it processes every position in the text at once, while the recurrent one has to go one after another.
?? What did the 2020 scaling laws contribute? || They showed that the loss falls predictably as size, data and compute increase, which made it possible to plan bigger models.
