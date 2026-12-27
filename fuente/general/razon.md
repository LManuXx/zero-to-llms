!! Un modelo de razonamiento escribe sus pasos antes de responder, y se entrena con refuerzo para que esos pasos lleven a respuestas correctas. Un modelo multimodal convierte imágenes o audio en vectores que el Transformer trata como si fueran tokens.

### Pensar en voz alta

En 2022, Wei y otros vieron que si en el prompt se muestran ejemplos resueltos paso a paso, los modelos grandes aciertan mucho más en problemas de varios pasos. Lo llamaron *chain of thought* (cadena de pensamiento). Poco después, Kojima y otros vieron que bastaba con añadir «pensemos paso a paso».

¿Por qué funciona? Un Transformer hace una cantidad fija de cálculo por cada token que genera. Si tiene que dar la respuesta de golpe, solo dispone de ese cálculo. Si escribe pasos intermedios, cada token nuevo puede apoyarse en los anteriores: **escribir es una forma de pensar más tiempo**.

### De truco de prompt a modelo entrenado

Los modelos de razonamiento (o1 de OpenAI en septiembre de 2024, DeepSeek-R1 en enero de 2025 y muchos abiertos después) no dependen de que se lo pidas: están entrenados para razonar. La receta de DeepSeek-R1, que es pública, tiene estas piezas:

1. **Problemas con respuesta comprobable:** matemáticas con resultado numérico, código con pruebas. No hace falta que una persona juzgue cada respuesta.
2. **Refuerzo con GRPO:** el modelo genera varias respuestas por problema. Las que aciertan se refuerzan y las que fallan se penalizan (capítulo [[pref]]).
3. **Premio por formato:** se pide que el razonamiento vaya entre etiquetas concretas, separado de la respuesta.

Su variante R1-Zero se entrenó **solo con refuerzo**, sin ejemplos previos de razonamiento. Aun así, las respuestas se fueron alargando y aparecieron comportamientos como revisar los propios pasos. La versión final, R1, añadió antes un poco de ajuste con ejemplos para que el razonamiento fuera más legible.

### Una segunda ley de escala

Más tiempo pensando suele dar mejores respuestas. Hay dos formas de gastarlo:

- **Más largo:** dejar que el modelo escriba un razonamiento más extenso.
- **Más intentos:** generar varias respuestas y quedarse con la más votada (*self-consistency*) o con la que mejor puntúe un verificador.

Esto cambia la economía: un modelo pequeño que piensa mucho puede igualar a uno mayor que responde rápido, a costa de más tokens por pregunta.

!n Razonar más no siempre es mejor. En preguntas sencillas gasta tokens sin ganar nada, y un razonamiento largo también puede equivocarse con mucha seguridad. Además, lo que el modelo escribe no tiene por qué ser lo que de verdad «calculó» por dentro (capítulo [[interp]]).

### Ver: imágenes como tokens

El Vision Transformer (ViT, 2020) trata una imagen como una frase: la corta en cuadrados de, por ejemplo, 16×16 píxeles. Una imagen de 224×224 da 14×14 = **196 trozos**. Cada trozo se convierte en un vector y entra en un Transformer normal.

@@html
<figure><svg viewBox="0 0 400 170" role="img" aria-label="Una imagen cortada en trozos pasa por un codificador de visión y un proyector y se une a los tokens de texto">
<rect x="10" y="30" width="80" height="80" rx="6" class="bx"/><path d="M30 30v80M50 30v80M70 30v80M10 50h80M10 70h80M10 90h80" class="lm"/>
<text x="50" y="130" text-anchor="middle" class="s">imagen</text>
<path d="M95 70h25" class="ls" marker-end="url(#a)"/>
<rect x="125" y="45" width="80" height="50" rx="8" class="sk"/><text x="165" y="68" text-anchor="middle" class="t b" style="fill:var(--bg)">visión</text><text x="165" y="85" text-anchor="middle" class="s b" style="fill:var(--bg)">(ViT)</text>
<path d="M208 70h20" class="ls" marker-end="url(#a)"/>
<rect x="232" y="50" width="60" height="40" rx="8" class="pk"/><text x="262" y="75" text-anchor="middle" class="s b" style="fill:var(--bg)">proyector</text>
<path d="M295 70h20" class="ls" marker-end="url(#a)"/>
<rect x="318" y="20" width="72" height="100" rx="8" class="bx"/><text x="354" y="60" text-anchor="middle" class="t b">LLM</text><text x="354" y="80" text-anchor="middle" class="s">+ texto</text>
<text x="200" y="160" text-anchor="middle" class="s">los trozos de imagen se convierten en «tokens» que el LLM lee junto al texto</text>
</svg><figcaption>El esquema de LLaVA y de muchos modelos de visión y lenguaje actuales.</figcaption></figure>
@@

La receta más común para que un LLM «vea» (LLaVA, 2023, y muchos sucesores):

1. Un **codificador de visión** ya entrenado, a menudo de la familia CLIP. CLIP aprendió a acercar en el mismo espacio de vectores cada imagen y su descripción, con cientos de millones de parejas sacadas de internet.
2. Un **proyector**, una capa pequeña que traduce esos vectores al espacio del LLM.
3. El **LLM**, que lee los vectores de imagen como si fueran tokens y después el texto.

Se suele entrenar primero solo el proyector, con parejas de imagen y descripción, y después todo junto con conversaciones sobre imágenes.

!e Una foto puede ocupar cientos o miles de tokens. Por eso muchos modelos reducen la resolución o agrupan trozos, y por eso preguntar por una imagen cuesta más que por una frase.

### Oír y hablar

El audio sigue la misma lógica: se convierte en un espectrograma (una «imagen» del sonido en el tiempo), se trocea y se codifica. Whisper (OpenAI, 2022) se entrenó con 680.000 horas de audio etiquetado para transcribir y traducir. Los modelos que conversan por voz en tiempo real añaden además tokens de audio en la salida.

### Generar imágenes es otra familia

Los modelos que **dibujan** imágenes suelen usar difusión: parten de ruido y lo van limpiando paso a paso, guiados por el texto. Es una técnica distinta a predecir el siguiente token, aunque cada vez hay más modelos que combinan las dos.

?? ¿Por qué escribir pasos intermedios ayuda a un Transformer? || Porque hace una cantidad fija de cálculo por token. Al escribir más tokens dispone de más cálculo, y cada paso puede apoyarse en los anteriores.
?? ¿Qué necesitan los problemas para entrenar razonamiento con la receta de DeepSeek-R1? || Una respuesta que se pueda comprobar automáticamente, como un número o unas pruebas de código.
?? Una imagen de 336×336 píxeles cortada en trozos de 14×14, ¿cuántos trozos da? || 336 / 14 = 24 por lado, así que 24 × 24 = 576 trozos.
=====EN=====
!! A reasoning model writes out its steps before answering, and it is trained with reinforcement so those steps lead to correct answers. A multimodal model turns images or audio into vectors that the Transformer treats as if they were tokens.

### Thinking out loud

In 2022, Wei and colleagues saw that if the prompt shows examples solved step by step, large models get multi-step problems right much more often. They called it *chain of thought*. Shortly after, Kojima and colleagues saw that just adding "let's think step by step" was enough.

Why does it work? A Transformer does a fixed amount of computation for each token it generates. If it has to give the answer in one go, that is all the computation it has. If it writes intermediate steps, each new token can build on the previous ones: **writing is a way of thinking longer**.

### From prompt trick to trained model

Reasoning models (OpenAI's o1 in September 2024, DeepSeek-R1 in January 2025 and many open ones since) don't depend on you asking: they are trained to reason. DeepSeek-R1's recipe, which is public, has these pieces:

1. **Problems with a checkable answer:** math with a numeric result, code with tests. No person needs to judge each answer.
2. **Reinforcement with GRPO:** the model generates several answers per problem. The ones that are right are reinforced and the ones that are wrong are penalized (chapter [[pref]]).
3. **A format reward:** the reasoning must go between specific tags, separate from the answer.

Its R1-Zero variant was trained **with reinforcement only**, with no prior reasoning examples. Even so, the answers grew longer and behaviours such as re-checking its own steps appeared. The final version, R1, first added a little fine-tuning on examples to make the reasoning more readable.

### A second scaling law

More time thinking usually gives better answers. There are two ways to spend it:

- **Longer:** let the model write a more extensive reasoning.
- **More attempts:** generate several answers and keep the most voted one (*self-consistency*) or the one a verifier scores best.

This changes the economics: a small model that thinks a lot can match a bigger one that answers quickly, at the cost of more tokens per question.

!n More reasoning isn't always better. On simple questions it spends tokens for nothing, and a long reasoning can also be wrong with great confidence. Besides, what the model writes need not be what it really "computed" inside (chapter [[interp]]).

### Seeing: images as tokens

The Vision Transformer (ViT, 2020) treats an image like a sentence: it cuts it into squares of, say, 16×16 pixels. A 224×224 image gives 14×14 = **196 patches**. Each patch becomes a vector and goes into a normal Transformer.

@@html
<figure><svg viewBox="0 0 400 170" role="img" aria-label="An image cut into patches goes through a vision encoder and a projector and joins the text tokens">
<rect x="10" y="30" width="80" height="80" rx="6" class="bx"/><path d="M30 30v80M50 30v80M70 30v80M10 50h80M10 70h80M10 90h80" class="lm"/>
<text x="50" y="130" text-anchor="middle" class="s">image</text>
<path d="M95 70h25" class="ls" marker-end="url(#a)"/>
<rect x="125" y="45" width="80" height="50" rx="8" class="sk"/><text x="165" y="68" text-anchor="middle" class="t b" style="fill:var(--bg)">vision</text><text x="165" y="85" text-anchor="middle" class="s b" style="fill:var(--bg)">(ViT)</text>
<path d="M208 70h20" class="ls" marker-end="url(#a)"/>
<rect x="232" y="50" width="60" height="40" rx="8" class="pk"/><text x="262" y="75" text-anchor="middle" class="s b" style="fill:var(--bg)">projector</text>
<path d="M295 70h20" class="ls" marker-end="url(#a)"/>
<rect x="318" y="20" width="72" height="100" rx="8" class="bx"/><text x="354" y="60" text-anchor="middle" class="t b">LLM</text><text x="354" y="80" text-anchor="middle" class="s">+ text</text>
<text x="200" y="160" text-anchor="middle" class="s">image patches become "tokens" that the LLM reads alongside the text</text>
</svg><figcaption>The layout of LLaVA and of many current vision-language models.</figcaption></figure>
@@

The most common recipe for making an LLM "see" (LLaVA, 2023, and many successors):

1. A pretrained **vision encoder**, often from the CLIP family. CLIP learned to place each image and its caption close together in the same vector space, using hundreds of millions of pairs taken from the internet.
2. A **projector**, a small layer that translates those vectors into the LLM's space.
3. The **LLM**, which reads the image vectors as if they were tokens, followed by the text.

Usually only the projector is trained first, on image–caption pairs, and then everything together on conversations about images.

!e A photo can take hundreds or thousands of tokens. That is why many models reduce the resolution or merge patches, and why asking about an image costs more than asking about a sentence.

### Hearing and speaking

Audio follows the same logic: it is turned into a spectrogram (an "image" of sound over time), chopped up and encoded. Whisper (OpenAI, 2022) was trained on 680,000 hours of labelled audio to transcribe and translate. Models that hold real-time voice conversations also add audio tokens on the output side.

### Generating images is another family

Models that **draw** images usually use diffusion: they start from noise and clean it up step by step, guided by the text. It is a different technique from predicting the next token, although more and more models combine the two.

?? Why does writing intermediate steps help a Transformer? || Because it does a fixed amount of computation per token. By writing more tokens it gets more computation, and each step can build on the previous ones.
?? What do the problems need in order to train reasoning with the DeepSeek-R1 recipe? || An answer that can be checked automatically, such as a number or a set of code tests.
?? A 336×336-pixel image cut into 14×14 patches: how many patches does it give? || 336 / 14 = 24 per side, so 24 × 24 = 576 patches.
