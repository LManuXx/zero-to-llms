!! RAG (*retrieval-augmented generation*) es buscar primero los fragmentos de tus documentos que responden a la pregunta y dárselos al modelo junto con ella. Así responde con información que no estaba en su entrenamiento y puede citar de dónde la saca.

### Por qué hace falta

Un modelo solo sabe lo que vio al entrenar, hasta cierta fecha. No conoce tus documentos internos, y cuando no sabe algo puede inventarlo con seguridad. Volver a entrenarlo cada vez que cambia un documento sería caro y lento. Buscar y pegar el texto relevante es barato y se actualiza al instante.

La idea se publicó con ese nombre en 2020 (Lewis y otros) y hoy es la forma más común de conectar un LLM con información propia.

@@html
<figure><svg viewBox="0 0 400 190" role="img" aria-label="Flujo de RAG: documentos troceados e indexados; la pregunta busca los trozos más parecidos y se los pasa al LLM">
<rect x="10" y="15" width="90" height="40" rx="8" class="bx"/><text x="55" y="40" text-anchor="middle" class="t">documentos</text>
<path d="M105 35h25" class="ls" marker-end="url(#a)"/>
<rect x="135" y="15" width="80" height="40" rx="8" class="bx"/><text x="175" y="40" text-anchor="middle" class="t">trozos</text>
<path d="M220 35h25" class="ls" marker-end="url(#a)"/>
<rect x="250" y="15" width="140" height="40" rx="8" class="sk"/><text x="320" y="40" text-anchor="middle" class="t b" style="fill:var(--bg)">índice</text>
<rect x="10" y="110" width="90" height="40" rx="8" class="bx"/><text x="55" y="135" text-anchor="middle" class="t">pregunta</text>
<path d="M105 130h140" class="ls" marker-end="url(#a)"/><text x="175" y="122" text-anchor="middle" class="s">buscar</text>
<path d="M320 58v48" class="ls" marker-end="url(#a)"/>
<rect x="250" y="110" width="140" height="40" rx="8" class="pk"/><text x="320" y="135" text-anchor="middle" class="t b" style="fill:var(--bg)">k trozos + pregunta</text>
<path d="M320 153v18" class="lp" marker-end="url(#ap)"/>
<text x="320" y="186" text-anchor="middle" class="s">LLM → respuesta con citas</text>
</svg><figcaption>Indexar se hace una vez. Buscar y generar, en cada pregunta.</figcaption></figure>
@@

### Las piezas

**1. Trocear (chunking).** Los documentos se cortan en trozos de unos cientos de palabras. Si son muy pequeños, pierden contexto; si son muy grandes, mezclan temas y ocupan mucho del prompt. Cortar por secciones o párrafos suele funcionar mejor que cortar cada N caracteres.

**2. Buscar.** Hay dos familias, y lo mejor suele ser combinarlas:

- **Por palabras (léxica):** TF-IDF o BM25. Puntúa los trozos que comparten palabras con la pregunta, dando más peso a las palabras raras. Es rápida, explicable y muy buena con nombres propios y códigos.
- **Por significado (densa):** un modelo de *embeddings* convierte cada trozo y la pregunta en un vector; se buscan los vectores más cercanos. Encuentra «automóvil» aunque preguntes por «coche».

**3. Reordenar (reranking).** Se recuperan, por ejemplo, 50 candidatos rápidos y un modelo más preciso (un *cross-encoder*, que lee pregunta y trozo juntos) elige los 5 mejores.

**4. Generar.** El prompt incluye los trozos numerados y pide responder solo con ellos y citar el número.

### Laboratorio: un RAG por palabras

@@lab rag_tfidf.py

%ok Probado con scikit-learn 1.10 sobre el Quijote de Project Gutenberg.

@@out rag_tfidf

Con las palabras del propio libro («rocín», «nombre»), el primer fragmento es justo el que contiene la respuesta: el capítulo I, donde don Quijote decide llamarlo Rocinante. Pero con «caballo» y «se llama», la búsqueda por palabras falla: el libro dice «rocín», no «caballo». Es exactamente el caso en que una búsqueda por significado, o una combinación de ambas, ayuda.

### Medir antes de mejorar

Un RAG tiene dos partes que fallan por separado, y conviene medirlas por separado:

- **Recuperación:** ¿está el trozo correcto entre los k primeros? Se mide con *recall@k* sobre un conjunto de preguntas con su trozo correcto anotado.
- **Respuesta:** con el trozo correcto delante, ¿responde bien y cita bien? ¿Se inventa algo que no está en los trozos?

!n Si la recuperación falla, ningún modelo podrá responder bien. Muchos RAG malos se arreglan mejorando el troceado y la búsqueda, no cambiando el LLM.

### Problemas típicos

- **Preguntas que necesitan muchos trozos** («¿cuántas veces aparece…?», «resume todo el informe»). La búsqueda de k trozos no sirve; hace falta otro enfoque, como procesar todo el documento por partes.
- **Tablas y PDFs:** extraer bien el texto es la mitad del trabajo.
- **Permisos:** el buscador no debe devolver documentos que el usuario no puede ver.
- **Inyección:** un documento puede contener instrucciones maliciosas (capítulo [[riesgos]]).
- **Contexto largo frente a RAG:** con ventanas de cientos de miles de tokens, a veces cabe todo. Aun así, buscar sigue siendo más barato, más rápido y más fácil de citar.

?? ¿Por qué la búsqueda por palabras falló con «caballo»? || Porque el texto dice «rocín». TF-IDF solo puntúa palabras compartidas y no sabe que significan algo parecido.
?? ¿Qué mide recall@5? || La proporción de preguntas en las que el trozo correcto está entre los 5 primeros resultados.
=====EN=====
!! RAG (*retrieval-augmented generation*) means first searching your documents for the passages that answer the question, then giving them to the model along with it. That way it answers with information that wasn't in its training and can cite where it came from.

### Why it's needed

A model only knows what it saw during training, up to a certain date. It doesn't know your internal documents, and when it doesn't know something it may make it up confidently. Retraining it every time a document changes would be slow and expensive. Searching and pasting the relevant text is cheap and updates instantly.

The idea was published under that name in 2020 (Lewis et al.) and today it is the most common way to connect an LLM to your own information.

@@html
<figure><svg viewBox="0 0 400 190" role="img" aria-label="RAG flow: documents are chunked and indexed; the question retrieves the most similar chunks and passes them to the LLM">
<rect x="10" y="15" width="90" height="40" rx="8" class="bx"/><text x="55" y="40" text-anchor="middle" class="t">documents</text>
<path d="M105 35h25" class="ls" marker-end="url(#a)"/>
<rect x="135" y="15" width="80" height="40" rx="8" class="bx"/><text x="175" y="40" text-anchor="middle" class="t">chunks</text>
<path d="M220 35h25" class="ls" marker-end="url(#a)"/>
<rect x="250" y="15" width="140" height="40" rx="8" class="sk"/><text x="320" y="40" text-anchor="middle" class="t b" style="fill:var(--bg)">index</text>
<rect x="10" y="110" width="90" height="40" rx="8" class="bx"/><text x="55" y="135" text-anchor="middle" class="t">question</text>
<path d="M105 130h140" class="ls" marker-end="url(#a)"/><text x="175" y="122" text-anchor="middle" class="s">search</text>
<path d="M320 58v48" class="ls" marker-end="url(#a)"/>
<rect x="250" y="110" width="140" height="40" rx="8" class="pk"/><text x="320" y="135" text-anchor="middle" class="t b" style="fill:var(--bg)">k chunks + question</text>
<path d="M320 153v18" class="lp" marker-end="url(#ap)"/>
<text x="320" y="186" text-anchor="middle" class="s">LLM → answer with citations</text>
</svg><figcaption>Indexing is done once. Searching and generating, for every question.</figcaption></figure>
@@

### The pieces

**1. Chunking.** Documents are cut into pieces of a few hundred words. If they are too small, they lose context; if too large, they mix topics and take up much of the prompt. Cutting by sections or paragraphs usually works better than cutting every N characters.

**2. Search.** There are two families, and combining them is usually best:

- **By words (lexical):** TF-IDF or BM25. It scores the chunks that share words with the question, giving more weight to rare words. It is fast, explainable and very good with proper names and codes.
- **By meaning (dense):** an *embedding* model turns each chunk and the question into a vector; the nearest vectors are retrieved. It finds "automobile" even if you ask about "car".

**3. Reranking.** You retrieve, say, 50 quick candidates and a more accurate model (a *cross-encoder*, which reads the question and the chunk together) picks the best 5.

**4. Generate.** The prompt includes the numbered chunks and asks the model to answer only from them and cite the number.

### Lab: a word-based RAG

@@lab rag_tfidf.py

%ok Tested with scikit-learn 1.10 on the Project Gutenberg Don Quixote (in Spanish).

@@out rag_tfidf

With the book's own words ("rocín", "nombre"), the first passage is exactly the one with the answer: chapter I, where Don Quixote decides to call his horse Rocinante. But with "caballo" ("horse") and "se llama" ("is called"), word search fails: the book says "rocín" (nag), not "caballo". That is exactly the case where a meaning-based search, or a combination of both, helps.

### Measure before improving

A RAG system has two parts that fail separately, and it pays to measure them separately:

- **Retrieval:** is the right chunk among the top k? Measured with *recall@k* on a set of questions with their correct chunk labelled.
- **Answer:** with the right chunk in front of it, does it answer and cite correctly? Does it make up anything that isn't in the chunks?

!n If retrieval fails, no model can answer well. Many bad RAG systems are fixed by improving chunking and search, not by changing the LLM.

### Typical problems

- **Questions that need many chunks** ("how many times does… appear?", "summarize the whole report"). Retrieving k chunks doesn't work; another approach is needed, such as processing the whole document in parts.
- **Tables and PDFs:** extracting the text properly is half the work.
- **Permissions:** search must not return documents the user isn't allowed to see.
- **Injection:** a document may contain malicious instructions (chapter [[riesgos]]).
- **Long context versus RAG:** with windows of hundreds of thousands of tokens, sometimes everything fits. Even so, retrieval is still cheaper, faster and easier to cite.

?? Why did word search fail with "caballo"? || Because the text says "rocín". TF-IDF only scores shared words and doesn't know they mean something similar.
?? What does recall@5 measure? || The proportion of questions where the correct chunk is among the top 5 results.
