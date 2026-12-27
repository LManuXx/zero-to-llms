%f Revisado en diciembre de 2026 · datasketch 2.1 · datatrove 0.11.

!! En la web, el mismo texto aparece muchas veces: copias, plantillas, avisos legales, páginas casi iguales. Repetirlo hace que el modelo memorice en vez de aprender, y gasta tokens. Deduplicar exacto es fácil; encontrar casi-duplicados entre miles de millones de documentos requiere un truco: MinHash con LSH.

### Por qué importa

Lee y otros (2021) encontraron en C4 una frase de 61 palabras repetida más de 60.000 veces. Al deduplicar, los modelos **memorizaban mucho menos** texto literal de los datos, y llegaban a la misma calidad con menos pasos. Desde entonces deduplicar es obligatorio en cualquier conjunto serio.

Hay tres niveles:

| Nivel | Qué detecta | Técnica |
|---|---|---|
| Exacto | Documentos idénticos | Hash (SHA-256 o similar) del texto normalizado |
| Casi-duplicado | Documentos que comparten casi todo | MinHash + LSH |
| Subcadenas | Trozos largos repetidos dentro de documentos distintos | Arrays de sufijos |

### MinHash: estimar la similitud sin comparar todo

La medida de parecido es la **similitud de Jaccard** entre los conjuntos de n-gramas (normalmente 5-gramas de palabras) de dos documentos:

$$ J(A, B) = |A ∩ B| / |A ∪ B|

Compararlo todo con todo es imposible: mil millones de documentos son 5 × 10¹⁷ parejas. **MinHash** resume cada documento en una firma de, por ejemplo, 112 números. Cada número es el mínimo de una función hash distinta sobre sus n-gramas. La probabilidad de que dos documentos tengan el mismo mínimo en una función es exactamente su similitud de Jaccard.

### LSH: buscar solo entre candidatos

La firma se corta en **b bandas** de **r** números. Dos documentos son candidatos si coinciden en **todos** los números de **alguna** banda. La probabilidad de que dos documentos con similitud s acaben juntos es:

$$ P = 1 − (1 − s^r)^b

Es una curva en S: casi cero por debajo de un umbral y casi uno por encima. Con b y r se mueve el umbral. FineWeb usó 5-gramas y 112 funciones hash en 14 bandas de 8.

@@lab datos/dedup.py

%ok Probado con datasketch 2.1. Necesita el Quijote (`labs/quijote.txt`).

@@out dedup

Lo que enseña:

- El hash exacto encuentra las 100 copias exactas y ninguna de las retocadas.
- Cambiar solo un 5% de las palabras baja la similitud de 5-gramas a unos 0,65 de media: cada palabra cambiada rompe cinco 5-gramas. Por eso, con umbral 0,7, MinHash solo encuentra 30 de las 100 copias retocadas; con 0,5 encuentra 98, y sin ningún falso positivo en este caso.
- La tabla final es la curva de FineWeb: un documento con similitud 0,8 se detecta el 92% de las veces; uno con 0,5, solo el 5%.

!n Elegir el umbral es elegir qué cuenta como «lo mismo». Con un umbral bajo se eliminan también textos distintos que comparten mucho (versiones de una ley, ediciones de un mismo libro, plantillas de tienda online con productos distintos). Revisa a mano parejas cercanas al umbral.

### Global o por partes

Lo intuitivo sería deduplicar todo el conjunto de una vez. FineWeb comprobó que, en Common Crawl, deduplicar **cada volcado por separado** daba mejores modelos que hacerlo de forma global. La deduplicación global eliminaba hasta el 90% de los volcados antiguos, y lo que sobrevivía era, de media, de peor calidad: lo bueno tendía a repetirse en volcados posteriores y se quedaba allí.

La lección general: deduplicar más no siempre es mejor. Lo que se repite mucho a veces es contenido valioso, y conviene medir con ablaciones (capítulo [[zabl]]).

### Subcadenas y contaminación

Con arrays de sufijos se encuentran trozos largos (por ejemplo, de 50 tokens o más) repetidos en cualquier parte del corpus: plantillas, avisos de cookies, licencias. Lee y otros eliminaron así los fragmentos repetidos dentro de documentos que, por lo demás, eran distintos.

Las mismas técnicas sirven para algo distinto: buscar en los datos de entrenamiento las preguntas de tus exámenes, y quitarlas (**descontaminar**). Lo habitual es buscar coincidencias de n-gramas largos (por ejemplo, de 13 palabras) entre los exámenes y el corpus. El capítulo [[yest]] explica por qué esto no basta.

### A escala

datatrove hace MinHash en cuatro etapas que se reparten entre muchas máquinas: calcular firmas, agrupar por bandas, unir las parejas en grupos de duplicados, y filtrar. Unir parejas en grupos es un problema de componentes conexos de un grafo, y se resuelve con *union-find*. En GPU, NeMo Curator hace lo mismo varias veces más rápido.

### Ejercicios

?? Con b = 20 bandas y r = 5, ¿qué probabilidad tienen de ser candidatos dos documentos con similitud 0,5? || 1 − (1 − 0,5⁵)²⁰ = 1 − (0,96875)²⁰ ≈ 0,47. Es un umbral más bajo que el de FineWeb.
?? Tu corpus tiene muchas páginas de producto con la misma plantilla y descripciones distintas. ¿Qué nivel de deduplicación las ataca mejor? || La deduplicación por subcadenas: elimina la plantilla repetida y conserva las descripciones, que son distintas. MinHash podría tirar páginas enteras.
?? ¿Por qué se normaliza el texto (minúsculas, espacios) antes del hash exacto? || Para que dos copias que solo difieren en mayúsculas o espacios cuenten como iguales.

### Fuentes

- Lee y otros, [Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499) (2021).
- Broder, *On the resemblance and containment of documents* (1997), el origen de MinHash.
- Leskovec, Rajaraman y Ullman, [Mining of Massive Datasets](http://www.mmds.org/), capítulo 3: MinHash y LSH.
- Penedo y otros, [The FineWeb Datasets](https://arxiv.org/abs/2406.17557) (2024).
- [datasketch](https://github.com/ekzhu/datasketch) y [datatrove](https://github.com/huggingface/datatrove).
=====EN=====
%f Reviewed in December 2026 · datasketch 2.1 · datatrove 0.11.

!! On the web, the same text appears many times: copies, templates, legal notices, near-identical pages. Repeating it makes the model memorize instead of learn, and wastes tokens. Exact deduplication is easy; finding near-duplicates among billions of documents needs a trick: MinHash with LSH.

### Why it matters

Lee et al. (2021) found in C4 a 61-word sentence repeated more than 60,000 times. After deduplication, models **memorized much less** literal text from the data, and reached the same quality in fewer steps. Since then, deduplication has been mandatory in any serious dataset.

There are three levels:

| Level | What it catches | Technique |
|---|---|---|
| Exact | Identical documents | A hash (SHA-256 or similar) of the normalized text |
| Near-duplicate | Documents that share almost everything | MinHash + LSH |
| Substrings | Long pieces repeated inside different documents | Suffix arrays |

### MinHash: estimating similarity without comparing everything

The measure of likeness is the **Jaccard similarity** between the sets of n-grams (usually word 5-grams) of two documents:

$$ J(A, B) = |A ∩ B| / |A ∪ B|

Comparing everything with everything is impossible: a billion documents means 5 × 10¹⁷ pairs. **MinHash** summarizes each document as a signature of, say, 112 numbers. Each number is the minimum of a different hash function over its n-grams. The probability that two documents have the same minimum for a function is exactly their Jaccard similarity.

### LSH: searching only among candidates

The signature is cut into **b bands** of **r** numbers. Two documents are candidates if they match on **all** the numbers of **some** band. The probability that two documents with similarity s end up together is:

$$ P = 1 − (1 − s^r)^b

It's an S-curve: almost zero below a threshold and almost one above it. b and r move the threshold. FineWeb used 5-grams and 112 hash functions in 14 bands of 8.

@@lab datos/dedup.py

%ok Tested with datasketch 2.1. It needs the Quijote (`labs/quijote.txt`).

@@out dedup

What it shows:

- The exact hash finds the 100 exact copies and none of the edited ones.
- Changing just 5% of the words lowers the 5-gram similarity to about 0.65 on average: each changed word breaks five 5-grams. That's why, with threshold 0.7, MinHash finds only 30 of the 100 edited copies; with 0.5 it finds 98, and with no false positives in this case.
- The final table is the FineWeb curve: a document with similarity 0.8 is caught 92% of the time; one with 0.5, only 5%.

!n Choosing the threshold means choosing what counts as "the same". With a low threshold you also remove different texts that share a lot (versions of a law, editions of the same book, online-shop templates with different products). Review pairs near the threshold by hand.

### Global or piece by piece

The intuitive thing would be to deduplicate the whole dataset at once. FineWeb found that, on Common Crawl, deduplicating **each dump separately** gave better models than doing it globally. Global deduplication removed up to 90% of the old dumps, and what survived was, on average, of lower quality: good content tended to be repeated in later dumps and stayed there.

The general lesson: more deduplication isn't always better. What is repeated a lot is sometimes valuable content, and it's worth measuring with ablations (chapter [[zabl]]).

### Substrings and contamination

Suffix arrays find long pieces (for example, 50 tokens or more) repeated anywhere in the corpus: templates, cookie notices, licences. Lee et al. used them to remove repeated fragments inside documents that were otherwise different.

The same techniques serve something else: finding your benchmark questions in the training data, and removing them (**decontamination**). The usual approach is to look for matches of long n-grams (for example, 13 words) between the benchmarks and the corpus. Chapter [[yest]] explains why that isn't enough.

### At scale

datatrove runs MinHash in four stages spread over many machines: compute signatures, group by bands, join pairs into duplicate clusters, and filter. Joining pairs into clusters is a graph connected-components problem, solved with *union-find*. On GPU, NeMo Curator does the same several times faster.

### Exercises

?? With b = 20 bands and r = 5, what probability do two documents with similarity 0.5 have of being candidates? || 1 − (1 − 0.5⁵)²⁰ = 1 − (0.96875)²⁰ ≈ 0.47. It's a lower threshold than FineWeb's.
?? Your corpus has many product pages with the same template and different descriptions. Which level of deduplication handles them best? || Substring deduplication: it removes the repeated template and keeps the descriptions, which are different. MinHash might throw away whole pages.
?? Why is the text normalized (lower case, spaces) before the exact hash? || So that two copies that differ only in capitalization or spacing count as equal.

### Sources

- Lee et al., [Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499) (2021).
- Broder, *On the resemblance and containment of documents* (1997), the origin of MinHash.
- Leskovec, Rajaraman and Ullman, [Mining of Massive Datasets](http://www.mmds.org/), chapter 3: MinHash and LSH.
- Penedo et al., [The FineWeb Datasets](https://arxiv.org/abs/2406.17557) (2024).
- [datasketch](https://github.com/ekzhu/datasketch) and [datatrove](https://github.com/huggingface/datatrove).
