!! La interpretabilidad intenta averiguar qué calcula un modelo por dentro, no solo qué responde. Hay herramientas útiles, como sondas, la lente de logits o los autoencoders dispersos, pero entender un modelo grande entero sigue siendo un problema abierto.

### Por qué es difícil

Un modelo tiene miles de millones de números y ninguno tiene un significado escrito. Además, cada neurona suele responder a varias cosas sin relación entre sí: es **polisemántica**. Elhage y otros (2022) propusieron una explicación, la **superposición**: el modelo representa más conceptos que dimensiones tiene, repartiéndolos como direcciones casi perpendiculares en un espacio enorme.

### Herramientas

**Sondas (probing).** Entrenas un clasificador lineal sencillo sobre las activaciones de una capa para predecir algo: si la frase es una pregunta, el género de un sustantivo. Si acierta, esa información **está** en esa capa. No demuestra que el modelo la **use**.

**Lente de logits (logit lens).** Aplicas la última capa del modelo, la que convierte vectores en puntuaciones de tokens, a las activaciones de capas intermedias. Así ves qué token «iba a decir» el modelo a mitad de camino. A menudo la respuesta aparece varias capas antes del final.

**Intervenciones.** Cambias una activación y miras qué pasa con la salida. Si borrar algo en una capa concreta hace olvidar un dato, hay una pista causal de dónde está.

**Circuitos.** Buscar el subconjunto pequeño de cabezas y neuronas que realiza una tarea concreta. El ejemplo más conocido son las **cabezas de inducción** (Olsson y otros, 2022): un par de cabezas que, si ve «A B … A», predice «B». Copian patrones del contexto, y su aparición durante el entrenamiento coincide con una mejora brusca en aprender del propio prompt.

**Autoencoders dispersos (SAE).** Entrenas una red que reescribe las activaciones como combinación de muchas más «características», con la condición de que solo unas pocas estén activas a la vez. Muchas características salen interpretables: una para el código en Python, otra para textos en francés, otra para un concepto concreto. Anthropic y otros grupos los han aplicado a modelos grandes desde 2023–2024.

!e Con un SAE se pueden encontrar características que se activan con un tema y, al amplificarlas artificialmente, el modelo habla de ese tema aunque no venga a cuento. Es una prueba de que la característica influye de verdad en la salida.

### Lo que no hay que concluir

- **Atención no es explicación.** Que una cabeza «mire» a una palabra no significa que esa palabra sea la razón de la respuesta.
- **El razonamiento escrito no es el cálculo interno.** Un modelo puede escribir un razonamiento correcto y haber llegado a la respuesta por otro camino, o al revés.
- **Una característica con nombre no es una certeza.** Las etiquetas las pone una persona o un modelo mirando ejemplos, y pueden ser engañosas.

### Por qué importa

- **Depurar:** entender por qué falla en un caso concreto.
- **Seguridad:** detectar comportamientos no deseados antes de que aparezcan en la salida.
- **Ciencia:** saber qué aprende realmente un modelo y cómo.

Para empezar: los tutoriales de TransformerLens, una librería pensada para inspeccionar modelos pequeños, y los artículos de *Transformer Circuits*.

?? ¿Qué demuestra una sonda que acierta? || Que la información está en las activaciones de esa capa. No demuestra que el modelo la use.
?? ¿Qué hace una cabeza de inducción? || Si ha visto «A B» y vuelve a aparecer «A», predice «B»: copia patrones del propio contexto.
=====EN=====
!! Interpretability tries to work out what a model computes inside, not just what it answers. There are useful tools, such as probes, the logit lens or sparse autoencoders, but understanding a whole large model is still an open problem.

### Why it's hard

A model has billions of numbers and none has a written meaning. On top of that, each neuron usually responds to several unrelated things: it is **polysemantic**. Elhage and colleagues (2022) proposed an explanation, **superposition**: the model represents more concepts than it has dimensions, spreading them out as almost perpendicular directions in a huge space.

### Tools

**Probes.** You train a simple linear classifier on the activations of a layer to predict something: whether the sentence is a question, the gender of a noun. If it succeeds, that information **is** in that layer. It doesn't show that the model **uses** it.

**Logit lens.** You apply the model's last layer, the one that turns vectors into token scores, to the activations of intermediate layers. That shows which token the model "was going to say" halfway through. The answer often appears several layers before the end.

**Interventions.** You change an activation and see what happens to the output. If erasing something in a particular layer makes the model forget a fact, that is a causal clue about where it lives.

**Circuits.** Finding the small subset of heads and neurons that carries out a specific task. The best-known example is **induction heads** (Olsson et al., 2022): a pair of heads that, having seen "A B … A", predicts "B". They copy patterns from the context, and their appearance during training coincides with a sharp improvement in learning from the prompt itself.

**Sparse autoencoders (SAEs).** You train a network that rewrites the activations as a combination of many more "features", with the constraint that only a few are active at once. Many features turn out to be interpretable: one for Python code, another for French text, another for a specific concept. Anthropic and other groups have applied them to large models since 2023–2024.

!e With an SAE you can find features that fire on a topic and, by artificially amplifying them, make the model talk about that topic even when it's irrelevant. That is evidence that the feature really influences the output.

### What not to conclude

- **Attention isn't explanation.** A head "looking" at a word doesn't mean that word is the reason for the answer.
- **Written reasoning isn't the internal computation.** A model can write a correct reasoning and have reached the answer by another route, or vice versa.
- **A named feature isn't a certainty.** The labels are assigned by a person or a model looking at examples, and they can be misleading.

### Why it matters

- **Debugging:** understanding why it fails in a specific case.
- **Safety:** detecting unwanted behaviour before it shows up in the output.
- **Science:** knowing what a model really learns and how.

To get started: the tutorials for TransformerLens, a library designed for inspecting small models, and the *Transformer Circuits* articles.

?? What does a successful probe show? || That the information is in that layer's activations. It doesn't show that the model uses it.
?? What does an induction head do? || If it has seen "A B" and "A" appears again, it predicts "B": it copies patterns from the context itself.
