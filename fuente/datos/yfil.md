%f Revisado en diciembre de 2026 · scikit-learn 1.10 · datatrove 0.11 · Referencias: FineWeb, FineWeb-Edu, DCLM, Nemotron-CC.

!! La web está llena de menús, spam, listas de palabras y texto roto. Filtrar es quedarse con lo que enseña algo al modelo. Primero van reglas sencillas y baratas; después, clasificadores entrenados para reconocer «texto bueno». Lo difícil no es filtrar, sino saber si el filtro mejora el modelo, y eso solo se sabe entrenando y evaluando.

### El embudo, en detalle

El capítulo [[i6]] presenta el embudo de limpieza. Aquí está cada paso a fondo, en el orden en que se aplica en FineWeb (Penedo y otros, 2024), uno de los conjuntos abiertos mejor documentados:

1. **Extraer el texto del HTML.** Common Crawl ofrece el HTML (ficheros WARC) y un texto ya extraído (WET). FineWeb comprobó que extraer el texto del HTML con **trafilatura** da mejores modelos que usar los WET, que arrastran menús y pies de página.
2. **Filtrar URLs:** listas de dominios para adultos o maliciosos.
3. **Identificar el idioma:** clasificadores fastText (lid.176) o, para muchos idiomas, **GlotLID**, que usó FineWeb2. Se descarta lo que no supera un umbral de confianza.
4. **Reglas de calidad:** las de Gopher y C4, y otras propias.
5. **Deduplicar** (capítulo [[yded]]).
6. **Clasificadores de calidad.**
7. **Datos personales:** anonimizar correos y direcciones IP con expresiones regulares.

### Reglas: baratas y transparentes

Las de **Gopher** (Rae y otros, 2021) siguen siendo la base. Un documento se descarta si:

- Tiene menos de 50 o más de 100.000 palabras.
- La longitud media de palabra no está entre 3 y 10 letras.
- Hay demasiados símbolos `#` o puntos suspensivos por palabra.
- Más del 90% de las líneas empiezan por una viñeta, o más del 30% terminan en «...».
- Menos del 80% de las palabras tienen alguna letra.
- No contiene al menos dos palabras funcionales comunes (en inglés: *the*, *be*, *to*, *of*, *and*, *that*, *have*, *with*).
- Además, reglas de **repetición**: proporción de líneas, párrafos o n-gramas repetidos.

**C4** (Raffel y otros, 2019) añade reglas por línea: quedarse con las que terminan en signo de puntuación, quitar las que mencionan *javascript* o la política de cookies, y descartar páginas con «lorem ipsum» o llaves `{`.

!n Las reglas pensadas para inglés hay que adaptarlas. Las palabras funcionales cambian, y la longitud media de palabra o la puntuación varían entre idiomas. FineWeb2 ajustó los umbrales idioma por idioma a partir de las estadísticas de cada uno.

### Clasificadores de calidad

La idea: definir ejemplos de «texto bueno», entrenar un clasificador y quedarse con lo que puntúa alto.

| Conjunto | Qué consideró «bueno» | Clasificador |
|---|---|---|
| GPT-3 (2020) | WebText, libros, Wikipedia | Regresión logística |
| **FineWeb-Edu** (2024) | Lo que Llama 3 70B puntuó como educativo, de 0 a 5, en unas 450.000 páginas | Regresión sobre *embeddings*; umbral 3 |
| **DCLM** (2024) | Instrucciones de OpenHermes 2.5 y preguntas de r/ExplainLikeImFive | fastText |
| **Nemotron-CC** (2024) | Varios clasificadores combinados | Conjunto, con cubos de calidad |

FineWeb-Edu con umbral 3 se queda con 1,3 billones de tokens de los 15 de FineWeb, y mejora mucho en pruebas de conocimiento como MMLU y ARC. Lo que funciona hoy es usar un LLM grande para anotar unos cientos de miles de ejemplos con una rúbrica clara, y entrenar un clasificador pequeño que procese miles de millones de páginas a bajo coste.

@@lab datos/filtrar.py

%ok Probado con scikit-learn 1.10. Necesita el Quijote (`labs/quijote.txt`, capítulo [[blabs]]).

@@out filtrar

Tres lecciones de esta salida:

- Las **reglas** dejan pasar casi todo lo bueno (99,5%), y quitan menús, listas de palabras clave y texto con símbolos. Pero dejan pasar un 26,5% de la basura: las palabras sueltas sin orden, que tienen longitudes y palabras funcionales normales.
- El **clasificador** acierta un 93,5%, pero se le escapa una parte de la basura por la misma razón.
- Un párrafo bueno con las palabras **desordenadas** pasa las reglas y deja al clasificador dudando (0,48). Un modelo de bolsa de palabras no ve el orden. Para eso hacen falta clasificadores sobre *embeddings* de un modelo de lenguaje, o filtrar por perplejidad con un modelo pequeño (como CCNet con KenLM).

### Calidad frente a cantidad

Filtrar mucho da los mejores modelos **para un número dado de tokens**. Pero si el entrenamiento es largo, te quedas sin datos y tienes que repetirlos (capítulo [[escala]]). Nemotron-CC lo abordó así: en vez de tirar lo mediocre, se reescribe con un LLM (capítulo [[ysin]]) y se combinan varios clasificadores para no perder demasiado. Consiguieron un conjunto de 6,3 billones de tokens que rinde bien en entrenamientos largos.

La pregunta no es «¿qué filtro es mejor?», sino «¿qué filtro es mejor para mi presupuesto de tokens?».

### Cómo saber si un filtro funciona

Mirar ejemplos ayuda, pero no basta. La forma establecida, la de FineWeb y DCLM, es la **ablación de datos**:

1. Entrena un modelo pequeño (de 1.000 a 2.000 millones de parámetros) con unos pocos miles de millones de tokens de cada versión de los datos.
2. Evalúa en pruebas que den señal pronto: HellaSwag, ARC, MMLU en formato de opciones, y otras equivalentes en tu idioma.
3. Usa varias semillas o mide el ruido, porque las diferencias suelen ser pequeñas (capítulo [[yest]]).

El capítulo [[zabl]] explica cómo diseñar estos experimentos.

### Herramientas

- **datatrove** (Hugging Face): las tuberías de FineWeb, con todos estos pasos listos para usar.
- **NeMo Curator** (NVIDIA): lo mismo, acelerado en GPU.
- **trafilatura** para extraer, **fastText** y **GlotLID** para el idioma.

### Ejercicios

?? Un filtro de calidad quita el 90% de tus datos y el modelo de prueba mejora en todo. ¿Lo aplicas sin más a tu entrenamiento de 10 billones de tokens? || Depende de cuántos tokens queden. Si el 10% restante obliga a repetir los datos muchas veces, la ventaja puede desaparecer. Prueba umbrales más suaves o reescribir lo descartado.
?? ¿Por qué la regla «al menos dos palabras funcionales» detecta tan bien las listas de palabras clave? || Porque el texto natural siempre tiene artículos, preposiciones y conjunciones, y las listas de palabras clave casi nunca.
?? Tu clasificador de «calidad» se entrenó con Wikipedia como ejemplo bueno. ¿Qué sesgo puede introducir? || Favorecerá el estilo enciclopédico y penalizará diálogos, foros, ficción o registros informales, que también son útiles. Conviene medir qué tipos de texto elimina.

### Fuentes

- Penedo y otros, [The FineWeb Datasets](https://arxiv.org/abs/2406.17557) (2024), incluida FineWeb-Edu.
- Li y otros, [DataComp-LM](https://arxiv.org/abs/2406.11794) (2024).
- Su y otros, [Nemotron-CC](https://arxiv.org/abs/2412.02595) (2024).
- Rae y otros, [Gopher](https://arxiv.org/abs/2112.11446) (2021), apéndice de filtros; Raffel y otros, [T5 y C4](https://arxiv.org/abs/1910.10683) (2019).
- Wenzek y otros, [CCNet](https://arxiv.org/abs/1911.00359) (2019).
- [datatrove](https://github.com/huggingface/datatrove), [NeMo Curator](https://github.com/NVIDIA-NeMo/Curator), [trafilatura](https://github.com/adbar/trafilatura) y [GlotLID](https://github.com/cisnlp/GlotLID).
=====EN=====
%f Reviewed in December 2026 · scikit-learn 1.10 · datatrove 0.11 · References: FineWeb, FineWeb-Edu, DCLM, Nemotron-CC.

!! The web is full of menus, spam, keyword lists and broken text. Filtering means keeping what teaches the model something. First come simple, cheap rules; then classifiers trained to recognize "good text". The hard part isn't filtering, but knowing whether the filter improves the model, and you only find that out by training and evaluating.

### The funnel, in detail

Chapter [[i6]] introduces the cleaning funnel. Here is each step in depth, in the order it is applied in FineWeb (Penedo et al., 2024), one of the best-documented open datasets:

1. **Extract the text from the HTML.** Common Crawl provides the HTML (WARC files) and an already-extracted text (WET). FineWeb found that extracting the text from the HTML with **trafilatura** gives better models than using the WET files, which drag along menus and footers.
2. **Filter URLs:** lists of adult or malicious domains.
3. **Identify the language:** fastText classifiers (lid.176) or, for many languages, **GlotLID**, which FineWeb2 used. Anything below a confidence threshold is dropped.
4. **Quality rules:** those from Gopher and C4, plus your own.
5. **Deduplicate** (chapter [[yded]]).
6. **Quality classifiers.**
7. **Personal data:** anonymize email and IP addresses with regular expressions.

### Rules: cheap and transparent

The **Gopher** rules (Rae et al., 2021) are still the foundation. A document is dropped if:

- It has fewer than 50 or more than 100,000 words.
- The mean word length isn't between 3 and 10 letters.
- There are too many `#` symbols or ellipses per word.
- More than 90% of lines start with a bullet, or more than 30% end with "...".
- Fewer than 80% of words contain a letter.
- It doesn't contain at least two common function words (in English: *the*, *be*, *to*, *of*, *and*, *that*, *have*, *with*).
- In addition, **repetition** rules: the share of repeated lines, paragraphs or n-grams.

**C4** (Raffel et al., 2019) adds line-level rules: keep the lines that end in punctuation, remove those that mention *javascript* or the cookie policy, and drop pages with "lorem ipsum" or curly braces `{`.

!n Rules designed for English need adapting. Function words change, and mean word length or punctuation vary between languages. FineWeb2 tuned the thresholds language by language from each one's statistics.

### Quality classifiers

The idea: define examples of "good text", train a classifier and keep whatever scores high.

| Dataset | What it considered "good" | Classifier |
|---|---|---|
| GPT-3 (2020) | WebText, books, Wikipedia | Logistic regression |
| **FineWeb-Edu** (2024) | What Llama 3 70B rated as educational, from 0 to 5, on about 450,000 pages | Regression on *embeddings*; threshold 3 |
| **DCLM** (2024) | OpenHermes 2.5 instructions and r/ExplainLikeImFive questions | fastText |
| **Nemotron-CC** (2024) | Several classifiers combined | Ensemble, with quality buckets |

FineWeb-Edu with threshold 3 keeps 1.3 trillion of FineWeb's 15 trillion tokens, and improves a lot on knowledge benchmarks such as MMLU and ARC. What works today is using a large LLM to annotate a few hundred thousand examples with a clear rubric, and training a small classifier that processes billions of pages cheaply.

@@lab datos/filtrar.py

%ok Tested with scikit-learn 1.10. It needs the Quijote (`labs/quijote.txt`, chapter [[blabs]]).

@@out filtrar

Three lessons from this output:

- The **rules** let almost all the good text through (99.5%), and remove menus, keyword lists and symbol-laden text. But they let 26.5% of the junk through: the words in random order, which have normal lengths and function words.
- The **classifier** gets 93.5% right, but part of the junk escapes it for the same reason.
- A good paragraph with its words **shuffled** passes the rules and leaves the classifier undecided (0.48). A bag-of-words model doesn't see order. For that you need classifiers on a language model's *embeddings*, or perplexity filtering with a small model (like CCNet with KenLM).

### Quality versus quantity

Heavy filtering gives the best models **for a given number of tokens**. But if training is long, you run out of data and have to repeat it (chapter [[escala]]). Nemotron-CC tackled this as follows: instead of throwing away the mediocre text, it is rewritten with an LLM (chapter [[ysin]]) and several classifiers are combined so as not to lose too much. They obtained a 6.3-trillion-token dataset that performs well in long training runs.

The question isn't "which filter is best?", but "which filter is best for my token budget?".

### How to know whether a filter works

Looking at examples helps, but isn't enough. The established method, the one used by FineWeb and DCLM, is the **data ablation**:

1. Train a small model (1 to 2 billion parameters) on a few billion tokens of each version of the data.
2. Evaluate on benchmarks that give an early signal: HellaSwag, ARC, MMLU in multiple-choice format, and equivalents in your language.
3. Use several seeds or measure the noise, because the differences are usually small (chapter [[yest]]).

Chapter [[zabl]] explains how to design these experiments.

### Tools

- **datatrove** (Hugging Face): the FineWeb pipelines, with all these steps ready to use.
- **NeMo Curator** (NVIDIA): the same, GPU-accelerated.
- **trafilatura** for extraction, **fastText** and **GlotLID** for language.

### Exercises

?? A quality filter removes 90% of your data and the test model improves on everything. Do you just apply it to your 10-trillion-token training run? || It depends on how many tokens remain. If the remaining 10% forces you to repeat the data many times, the advantage can vanish. Try softer thresholds or rewriting what was discarded.
?? Why does the "at least two function words" rule catch keyword lists so well? || Because natural text always has articles, prepositions and conjunctions, and keyword lists almost never do.
?? Your "quality" classifier was trained with Wikipedia as the good example. What bias can it introduce? || It will favour encyclopaedic style and penalize dialogue, forums, fiction or informal registers, which are also useful. It's worth measuring what kinds of text it removes.

### Sources

- Penedo et al., [The FineWeb Datasets](https://arxiv.org/abs/2406.17557) (2024), including FineWeb-Edu.
- Li et al., [DataComp-LM](https://arxiv.org/abs/2406.11794) (2024).
- Su et al., [Nemotron-CC](https://arxiv.org/abs/2412.02595) (2024).
- Rae et al., [Gopher](https://arxiv.org/abs/2112.11446) (2021), filters appendix; Raffel et al., [T5 and C4](https://arxiv.org/abs/1910.10683) (2019).
- Wenzek et al., [CCNet](https://arxiv.org/abs/1911.00359) (2019).
- [datatrove](https://github.com/huggingface/datatrove), [NeMo Curator](https://github.com/NVIDIA-NeMo/Curator), [trafilatura](https://github.com/adbar/trafilatura) and [GlotLID](https://github.com/cisnlp/GlotLID).
