!! Tres laboratorios para hacer con tus manos lo que explica la base: un tokenizador, un GPT diminuto y medir el efecto de la temperatura. Funcionan en CPU, sin gráfica.

Necesitas el texto del Quijote de Project Gutenberg (dominio público), guardado como `quijote.txt` junto a los scripts:

```
curl -L https://www.gutenberg.org/cache/epub/2000/pg2000.txt -o quijote.txt
```

Los laboratorios de RAG, LoRA, DPO y GRPO están en sus capítulos ([[rag]], [[lora]] y [[pref]]).

### Lab 1 · Un tokenizador BPE desde cero

El capítulo [[c6]] explica BPE: empezar con bytes y fusionar una y otra vez la pareja más frecuente. Este script lo hace con 300.000 caracteres del Quijote y mide cuántos tokens hacen falta por palabra.

@@lab bpe.py

%ok Probado con Python 3.12. Tarda unos 20 segundos.

@@out bpe

Las primeras fusiones son las parejas más comunes del castellano: «ue», «de», «en», «os», y enseguida «que». Con 1.000 fusiones, cada palabra ocupa de media 1,7 tokens, frente a 4,6 bytes al empezar.

**Para seguir:**

1. Entrena el mismo BPE con un texto en inglés (por ejemplo, `pg1342.txt`, *Orgullo y prejuicio*) y aplica sus fusiones al Quijote. ¿Cuántos tokens por palabra salen?
2. Este script es lento a propósito: recalcula todo en cada fusión. Las librerías reales, como `tokenizers`, solo actualizan las parejas afectadas.

### Lab 2 · Un GPT diminuto

Un Transformer completo, con todo lo del capítulo [[c8]]: embeddings, atención causal, RMSNorm, MLP y conexiones residuales. Lee el Quijote letra a letra y aprende a imitarlo. También usa lo del capítulo [[c4]]: AdamW, calendario WSD y recorte del gradiente.

@@lab minigpt.py

%ok Probado con PyTorch 2.16 en CPU. Tarda entre 3 y 5 minutos en un procesador de 16 núcleos. Guarda el modelo en `minigpt.pt`.

@@out minigpt

En 1.500 pasos, la pérdida de validación baja de 4,88 a 1,77. Como referencia, adivinar al azar entre los 110 caracteres distintos del texto daría ln 110 ≈ 4,70: el modelo recién creado está incluso algo peor que eso. El texto ya tiene diálogos con rayas y palabras reales, aunque sin sentido. La pérdida de validación sube a veces porque se mide con un solo lote: es ruido, no un problema.

**Para seguir:**

1. Duplica `D` o `CAPAS`. ¿Baja más la pérdida? ¿Cuánto más tarda?
2. Quita la línea de `clip_grad_norm_` y sube el *learning rate* a 1e-2. ¿Qué pasa?
3. Cambia el calendario WSD por uno constante. Compara la pérdida final.

### Lab 3 · Temperatura

Con el modelo del lab 2 ya entrenado, genera el mismo comienzo con temperaturas 0,2, 0,8 y 1,5:

@@lab temperatura.py

%ok Probado con PyTorch 2.16 en CPU, después del lab 2.

@@out temperatura

- Con 0,2 se repiten «la caballería», «la mano»: siempre gana la opción favorita.
- Con 0,8, el texto es variado y suena a castellano.
- Con 1,5 aparecen palabras inventadas y signos sueltos.

Relaciónalo con el capítulo [[c7]]: la temperatura divide los logits antes del softmax. Valores bajos exageran las diferencias y valores altos las aplanan.

### Más laboratorios

Cada especialización tiene los suyos, más exigentes:

- [Infraestructura](infraestructura.html): medir tu gráfica, paralelismo con varios procesos, checkpoints y fallos.
- [Datos y evaluación](datos-evals.html): filtrar y deduplicar, entrenar un clasificador de calidad, intervalos de confianza.
- [Research y training](research.html): ajustar una ley de escala, comparar optimizadores y diseñar ablaciones.
=====EN=====
!! Three labs to do with your own hands what the core explains: a tokenizer, a tiny GPT and measuring the effect of temperature. They run on CPU, no graphics card needed.

You need the text of Don Quixote from Project Gutenberg (public domain), saved as `quijote.txt` next to the scripts:

```
curl -L https://www.gutenberg.org/cache/epub/2000/pg2000.txt -o quijote.txt
```

The RAG, LoRA, DPO and GRPO labs are in their own chapters ([[rag]], [[lora]] and [[pref]]).

### Lab 1 · A BPE tokenizer from scratch

Chapter [[c6]] explains BPE: start from bytes and repeatedly merge the most frequent pair. This script does it with 300,000 characters of Don Quixote and measures how many tokens each word needs.

@@lab bpe.py

%ok Tested with Python 3.12. It takes about 20 seconds.

@@out bpe

The first merges are the most common pairs in Spanish: "ue", "de", "en", "os", and soon "que". With 1,000 merges, each word takes 1.7 tokens on average, compared with 4.6 bytes at the start.

**Going further:**

1. Train the same BPE on an English text (for example `pg1342.txt`, *Pride and Prejudice*) and apply its merges to Don Quixote. How many tokens per word do you get?
2. This script is deliberately slow: it recomputes everything at each merge. Real libraries, such as `tokenizers`, only update the affected pairs.

### Lab 2 · A tiny GPT

A complete Transformer, with everything from chapter [[c8]]: embeddings, causal attention, RMSNorm, MLP and residual connections. It reads Don Quixote letter by letter and learns to imitate it. It also uses what chapter [[c4]] covers: AdamW, a WSD schedule and gradient clipping.

@@lab minigpt.py

%ok Tested with PyTorch 2.16 on CPU. It takes 3 to 5 minutes on a 16-core processor. It saves the model to `minigpt.pt`.

@@out minigpt

In 1,500 steps, the validation loss falls from 4.88 to 1.77. For reference, guessing at random among the text's 110 distinct characters would give ln 110 ≈ 4.70: the freshly created model is even a bit worse than that. The text already has dialogue dashes and real Spanish words, though it makes no sense. The validation loss sometimes goes up because it is measured on a single batch: that's noise, not a problem.

**Going further:**

1. Double `D` or `CAPAS`. Does the loss go down further? How much longer does it take?
2. Remove the `clip_grad_norm_` line and raise the learning rate to 1e-2. What happens?
3. Replace the WSD schedule with a constant one. Compare the final loss.

### Lab 3 · Temperature

With the model from lab 2 already trained, generate the same opening with temperatures 0.2, 0.8 and 1.5:

@@lab temperatura.py

%ok Tested with PyTorch 2.16 on CPU, after lab 2.

@@out temperatura

- At 0.2, "la caballería" and "la mano" repeat: the favourite option always wins.
- At 0.8 the text is varied and sounds like Spanish.
- At 1.5 made-up words and stray symbols appear.

Relate it to chapter [[c7]]: temperature divides the logits before the softmax. Low values exaggerate the differences and high values flatten them.

### More labs

Each specialization has its own, more demanding ones:

- [Infrastructure](infraestructura.html#en-portada): measuring your card, parallelism with several processes, checkpoints and failures.
- [Data and evaluation](datos-evals.html#en-portada): filtering and deduplicating, training a quality classifier, confidence intervals.
- [Research and training](research.html#en-portada): fitting a scaling law, comparing optimizers and designing ablations.
