%f Revisado en diciembre de 2026 · tokenizers 0.23 · transformers 5.27 · Tokenizador de SmolLM3 (128.256 tokens).

!! El tokenizador decide en qué trozos ve el modelo el texto, y no se puede cambiar después sin mucho esfuerzo. Afecta al coste (más tokens por palabra es entrenar y servir más caro), a lo bien que trata cada idioma y a cómo maneja números y código. Se elige una vez, con cuidado, y con datos parecidos a los de entrenamiento.

### Los algoritmos

El capítulo [[c6]] explica la idea, y el laboratorio [[blabs]] programa BPE desde cero. Las variantes que se usan hoy:

| Algoritmo | Idea | Usado en |
|---|---|---|
| **BPE a nivel de bytes** | Parte de los 256 bytes y fusiona las parejas más frecuentes | GPT-2 en adelante, Llama 3, Qwen, la mayoría |
| **Unigram** (SentencePiece) | Parte de un vocabulario grande y quita los tokens que menos aportan a la probabilidad del texto | T5, mT5 |
| **WordPiece** | Como BPE, pero fusiona según cuánto mejora la probabilidad | BERT |

Trabajar a nivel de **bytes** garantiza que cualquier texto se puede codificar: no hay tokens «desconocidos», aunque un emoji o un idioma raro acaben en muchos bytes sueltos.

### La pre-tokenización

Antes de BPE, una **expresión regular** corta el texto en trozos, y las fusiones nunca cruzan sus fronteras. Ahí se deciden cosas importantes:

- Separar palabras, espacios y puntuación, para que «casa.» y «casa,» compartan el token «casa».
- **Números:** GPT-4 y Llama 3 agrupan los dígitos de tres en tres. Otros modelos los separan de uno en uno, lo que hace la aritmética más regular para el modelo.
- Respetar los espacios del código (sangría) o agruparlos.

### Tamaño del vocabulario

Un vocabulario más grande da secuencias más cortas, pero cuesta parámetros: la tabla de *embeddings* tiene vocabulario × dimensión. En SmolLM3, 128.256 × 2.048 ≈ 263 millones, un 8,5% de sus 3.000 millones. Además, los tokens raros se ven poco durante el entrenamiento y quedan mal aprendidos.

La tendencia ha sido subir: Llama 2 usaba 32.000 tokens; Llama 3, 128.256; Gemma 3, unos 262.000. Tao y otros (2024) estimaron que el vocabulario óptimo crece con el tamaño del modelo, y que muchos modelos usaban vocabularios más pequeños de lo ideal.

@@lab datos/tokenizadores.py

%ok Probado con tokenizers 0.23 y transformers 5.27. Necesita el Quijote y el tokenizador de SmolLM3 (se descarga de Hugging Face la primera vez).

@@out tokenizadores

Lo que enseña cada parte:

1. **Vocabulario propio:** pasar de 1.000 a 8.000 tokens reduce mucho los tokens por palabra (de 2,11 a 1,49), y de 8.000 a 32.000 mucho menos (1,35). Las primeras fusiones son las que más ahorran.
2. **El mismo contenido cuesta más en español:** este libro tiene casi las mismas palabras en los dos idiomas, pero en español necesita un 27% más de tokens con el tokenizador de SmolLM3, entrenado con más inglés. Un modelo pagado por token cuesta más en español, y le cabe menos texto español en la misma ventana de contexto. Petrov y otros (2023) midieron diferencias de hasta 15 veces entre idiomas.
3. **El Quijote con SmolLM3** sale a 1,73 tokens por palabra, peor que nuestro BPE de 8.000 tokens entrenado solo con el Quijote. Un tokenizador hecho para un dominio comprime ese dominio mucho mejor.
4. **Números y palabras largas:** los dígitos se agrupan de tres en tres; «anticonstitucionalmente» queda en trozos que no coinciden con su morfología (*ant-icon-stit-uc-ional-mente*).

### Diseñar un tokenizador

1. **Datos de entrenamiento** con la misma mezcla de idiomas, código y matemáticas que el modelo (capítulo [[ycal]]). Si un idioma está poco representado, sube su peso al entrenar el tokenizador.
2. **Pre-tokenización** y regla para los números.
3. **Tamaño:** entre 32.000 y 64.000 para modelos pequeños o un solo idioma; 128.000 o más para modelos multilingües grandes.
4. **Tokens especiales** desde el principio: inicio y fin de texto, los de la plantilla de chat (capítulo [[prompt]]), relleno, y algunos de reserva para el futuro.
5. **Mide** la fertilidad (tokens por palabra) en cada idioma y dominio, y compara con otros tokenizadores.

### Problemas conocidos

- **Tokens mal entrenados** (*glitch tokens*): tokens que existen en el vocabulario pero casi no aparecen en los datos de entrenamiento del modelo, como el famoso «SolidGoldMagikarp» de GPT-2/3. El modelo reacciona de forma extraña ante ellos. Land y Bartolo (2024) propusieron cómo detectarlos.
- **Contar letras:** el modelo ve tokens, no letras. Preguntas como «¿cuántas erres tiene esta palabra?» le cuestan por eso.
- **Espacios y mayúsculas:** «Casa», « casa» y «casa» pueden ser tokens distintos sin relación aparente para el modelo.

### Sin tokenizador

Hay investigación para trabajar directamente con bytes y agruparlos de forma dinámica. El **Byte Latent Transformer** (Pagnoni y otros, 2024) agrupa bytes en «parches» según lo predecible que sea el texto, e iguala a los modelos con tokenizador a la misma escala. De momento, los grandes modelos abiertos siguen usando BPE.

### Ejercicios

?? Tu modelo multilingüe usa 2,4 tokens por palabra en euskera y 1,3 en inglés. ¿Qué consecuencias tiene? || En euskera, el modelo ve menos texto por cada token de entrenamiento, le cabe menos en la ventana de contexto y es más caro de usar. Para un modelo nuevo, conviene dar más peso al euskera al entrenar el tokenizador.
?? ¿Por qué duplicar el vocabulario de 64.000 a 128.000 no reduce los tokens a la mitad? || Porque los tokens nuevos son cada vez menos frecuentes: las primeras fusiones ahorran mucho y las últimas, muy poco.
?? Un modelo de 1.000 millones de parámetros con dimensión 2.048 y vocabulario de 256.000. ¿Qué parte del modelo son los embeddings, si están compartidos con la salida? || 256.000 × 2.048 ≈ 524 millones: más de la mitad del modelo. Es demasiado para un modelo tan pequeño.

### Fuentes

- Sennrich y otros, [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) (2015): BPE.
- Kudo, [Subword Regularization](https://arxiv.org/abs/1804.10959) (2018): Unigram; Kudo y Richardson, [SentencePiece](https://arxiv.org/abs/1808.06226) (2018).
- Petrov y otros, [Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425) (2023).
- Tao y otros, [Scaling Laws with Vocabulary](https://arxiv.org/abs/2407.13623) (2024).
- Land y Bartolo, [Fishing for Magikarp](https://arxiv.org/abs/2405.05417) (2024).
- Pagnoni y otros, [Byte Latent Transformer](https://arxiv.org/abs/2412.09871) (2024).
- [Hugging Face tokenizers](https://github.com/huggingface/tokenizers).
=====EN=====
%f Reviewed in December 2026 · tokenizers 0.23 · transformers 5.27 · SmolLM3 tokenizer (128,256 tokens).

!! The tokenizer decides which pieces the model sees the text in, and it can't be changed afterwards without a lot of effort. It affects cost (more tokens per word means more expensive training and serving), how well each language is handled and how numbers and code are dealt with. It's chosen once, carefully, and with data similar to the training data.

### The algorithms

Chapter [[c6]] explains the idea, and lab [[blabs]] programs BPE from scratch. The variants used today:

| Algorithm | Idea | Used in |
|---|---|---|
| **Byte-level BPE** | Starts from the 256 bytes and merges the most frequent pairs | GPT-2 onwards, Llama 3, Qwen, most models |
| **Unigram** (SentencePiece) | Starts from a large vocabulary and removes the tokens that contribute least to the text's probability | T5, mT5 |
| **WordPiece** | Like BPE, but merges according to how much it improves the probability | BERT |

Working at **byte** level guarantees that any text can be encoded: there are no "unknown" tokens, although an emoji or a rare language end up as many separate bytes.

### Pre-tokenization

Before BPE, a **regular expression** cuts the text into pieces, and merges never cross their boundaries. Important things are decided there:

- Separating words, spaces and punctuation, so that "casa." and "casa," share the token "casa".
- **Numbers:** GPT-4 and Llama 3 group digits in threes. Other models split them one by one, which makes arithmetic more regular for the model.
- Respecting whitespace in code (indentation) or grouping it.

### Vocabulary size

A bigger vocabulary gives shorter sequences, but costs parameters: the *embedding* table is vocabulary × dimension. In SmolLM3, 128,256 × 2,048 ≈ 263 million, 8.5% of its 3 billion. Besides, rare tokens are seen little during training and end up poorly learned.

The trend has been upwards: Llama 2 used 32,000 tokens; Llama 3, 128,256; Gemma 3, about 262,000. Tao et al. (2024) estimated that the optimal vocabulary grows with model size, and that many models used smaller vocabularies than ideal.

@@lab datos/tokenizadores.py

%ok Tested with tokenizers 0.23 and transformers 5.27. It needs the Quijote and the SmolLM3 tokenizer (downloaded from Hugging Face the first time).

@@out tokenizadores

What each part shows:

1. **Own vocabulary:** going from 1,000 to 8,000 tokens greatly reduces tokens per word (from 2.11 to 1.49), and from 8,000 to 32,000 much less (1.35). The first merges save the most.
2. **The same content costs more in Spanish:** this book has almost the same number of words in both languages, but in Spanish it needs 27% more tokens with the SmolLM3 tokenizer, which was trained on more English. A model paid by the token costs more in Spanish, and less Spanish text fits in the same context window. Petrov et al. (2023) measured differences of up to 15 times between languages.
3. **The Quijote with SmolLM3** comes out at 1.73 tokens per word, worse than our 8,000-token BPE trained only on the Quijote. A tokenizer built for a domain compresses that domain much better.
4. **Numbers and long words:** digits are grouped in threes; "anticonstitucionalmente" ends up in pieces that don't match its morphology (*ant-icon-stit-uc-ional-mente*).

### Designing a tokenizer

1. **Training data** with the same mix of languages, code and maths as the model (chapter [[ycal]]). If a language is under-represented, raise its weight when training the tokenizer.
2. **Pre-tokenization** and a rule for numbers.
3. **Size:** between 32,000 and 64,000 for small or single-language models; 128,000 or more for large multilingual models.
4. **Special tokens** from the start: beginning and end of text, those of the chat template (chapter [[prompt]]), padding, and a few reserved for the future.
5. **Measure** fertility (tokens per word) in each language and domain, and compare with other tokenizers.

### Known problems

- **Under-trained tokens** (*glitch tokens*): tokens that exist in the vocabulary but hardly appear in the model's training data, such as the famous "SolidGoldMagikarp" of GPT-2/3. The model reacts strangely to them. Land and Bartolo (2024) proposed how to detect them.
- **Counting letters:** the model sees tokens, not letters. Questions like "how many r's are in this word?" are hard for it because of that.
- **Spaces and capitals:** "Casa", " casa" and "casa" can be different tokens with no obvious relation for the model.

### Without a tokenizer

There is research on working directly with bytes and grouping them dynamically. The **Byte Latent Transformer** (Pagnoni et al., 2024) groups bytes into "patches" according to how predictable the text is, and matches tokenizer-based models at the same scale. For now, the big open models still use BPE.

### Exercises

?? Your multilingual model uses 2.4 tokens per word in Basque and 1.3 in English. What are the consequences? || In Basque, the model sees less text per training token, fits less in the context window and is more expensive to use. For a new model, it's worth giving Basque more weight when training the tokenizer.
?? Why doesn't doubling the vocabulary from 64,000 to 128,000 halve the number of tokens? || Because the new tokens are less and less frequent: the first merges save a lot and the last ones very little.
?? A 1-billion-parameter model with dimension 2,048 and a 256,000-token vocabulary. What share of the model are the embeddings, if they are shared with the output? || 256,000 × 2,048 ≈ 524 million: more than half the model. Too much for such a small model.

### Sources

- Sennrich et al., [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) (2015): BPE.
- Kudo, [Subword Regularization](https://arxiv.org/abs/1804.10959) (2018): Unigram; Kudo and Richardson, [SentencePiece](https://arxiv.org/abs/1808.06226) (2018).
- Petrov et al., [Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425) (2023).
- Tao et al., [Scaling Laws with Vocabulary](https://arxiv.org/abs/2407.13623) (2024).
- Land and Bartolo, [Fishing for Magikarp](https://arxiv.org/abs/2405.05417) (2024).
- Pagnoni et al., [Byte Latent Transformer](https://arxiv.org/abs/2412.09871) (2024).
- [Hugging Face tokenizers](https://github.com/huggingface/tokenizers).
