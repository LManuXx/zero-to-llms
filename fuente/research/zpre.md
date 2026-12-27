%f Revisado en diciembre de 2026 · PyTorch 2.16 · Referencias: OLMo 2, SmolLM3, Llama 3, DeepSeek-V3, McCandlish y otros (2018), Zhang y otros (2024).

!! Preentrenar es juntar todo lo anterior en una receta: arquitectura, tokenizador, mezcla de datos, optimizador, tamaño de lote, programación del learning rate, precisión numérica y vigilancia. Casi ninguna decisión es nueva; lo difícil es que todas encajen y que el entrenamiento llegue al final sin divergir.

### Una receta de referencia

Los informes técnicos de los modelos abiertos describen recetas completas. SmolLM3 (Hugging Face, 2025) es un buen ejemplo a escala modesta:

| Decisión | SmolLM3 (3.000 millones) |
|---|---|
| Arquitectura | Transformer denso, GQA, RoPE, sin RoPE en 1 de cada 4 capas |
| Tokenizador | El de Llama 3.2 (128.256 tokens) |
| Datos | 11,2 billones de tokens en tres fases: web, código y matemáticas, con más calidad al final (capítulo [[ycal]]) |
| Optimizador | AdamW, learning rate 2 × 10⁻⁴, β₂ = 0,95, *weight decay* 0,1 (pero no en los embeddings), recorte de gradiente 1,0 |
| Lote | 2,36 millones de tokens (secuencias de 4.096) |
| Programador | WSD: 2.000 pasos de calentamiento y bajada a cero en el último 10% |
| Hardware | 384 H100 durante 24 días |
| Contexto | 4.096 tokens, ampliados después a 32.000 y a 64.000 subiendo la base de RoPE |

OLMo 2 publicó además todos sus checkpoints y registros, y es la mejor fuente para ver cómo evoluciona un entrenamiento real.

### Tamaño de lote

Un lote más grande da un gradiente menos ruidoso y aprovecha mejor más GPUs. Pero, a partir de cierto tamaño, **duplicar el lote ya no reduce a la mitad los pasos** necesarios: se gastan más tokens para llegar a la misma pérdida. Ese punto es el **tamaño de lote crítico**.

McCandlish y otros (2018) lo relacionaron con la «escala de ruido del gradiente»: crece a medida que la pérdida baja. Por eso tiene sentido empezar con lotes más pequeños y aumentarlos durante el entrenamiento (DeepSeek-V3 y otros lo hacen). Zhang y otros (2024) encontraron que el lote crítico crece sobre todo con la **cantidad de datos** de entrenamiento, no con el tamaño del modelo.

@@lab research/lote.py

%no No lo hemos ejecutado para este libro. Necesita `mini.py` y tarda unos minutos en CPU.

Al ejecutarlo verás qué tamaño de lote llega a menor pérdida con los mismos tokens. Lo esperable: los lotes pequeños dan muchos pasos y aprovechan bien los datos, y a partir de cierto tamaño la pérdida empeora porque hay demasiados pocos pasos. Ese punto es el lote crítico de este problema. Ten en cuenta que el script usa el mismo learning rate para todos los lotes; con lotes grandes conviene subirlo.

### Learning rate y calentamiento

- **Calentamiento:** unos cientos o pocos miles de pasos subiendo el learning rate desde cero. Sin él, Adam da pasos enormes al principio, cuando sus estimaciones de v aún no son buenas.
- **Valor máximo:** se busca con barridos en modelos pequeños y se transfiere con μP o con leyes de escala de hiperparámetros (capítulo [[zopt]]). Como referencia, con AdamW: 3 × 10⁻⁴ en Llama 3 8B y 2 × 10⁻⁴ en SmolLM3; los modelos más grandes usan valores más bajos (8 × 10⁻⁵ en Llama 3 405B).
- **Lote y learning rate van juntos:** si cambias uno, hay que reajustar el otro.

### Estabilidad

Los entrenamientos largos fallan sobre todo por **picos de pérdida** (capítulo [[xfal]]). Lo que hoy se incluye por defecto para evitarlos:

- **QK-norm** y, en algunos modelos, *z-loss* sobre los logits de salida (PaLM la introdujo).
- **Sin *weight decay* en embeddings ni normalizaciones,** en muchas recetas.
- **Inicialización cuidada:** desviación típica pequeña (por ejemplo, 0,02) y las proyecciones de salida de cada bloque escaladas según la profundidad.
- **Precisión:** BF16 con acumulación y copia maestra en FP32. FP8 (DeepSeek-V3 fue el primer gran modelo abierto entrenado así) necesita escalas por bloques y dejar en BF16 las partes delicadas (capítulo [[xgpu]]).

Wortsman y otros (2023) mostraron que muchas de estas inestabilidades se pueden reproducir en modelos pequeños con learning rates altos, lo que permite estudiarlas sin gastar mucho.

### Ampliar el contexto

Entrenar con secuencias largas desde el principio es caro: la atención crece con el cuadrado de la longitud. Lo habitual es preentrenar con 4.000 u 8.000 tokens y ampliar al final con una fase corta de documentos largos. Con RoPE, se **sube la base** de las frecuencias o se usan métodos como YaRN para que las posiciones nuevas no se salgan de lo visto. Y hay que evaluar que el modelo use de verdad el contexto largo, no solo que la pérdida no empeore.

### Lista de comprobación antes de lanzar

1. ¿Has reproducido la receta a pequeña escala y da lo esperado?
2. ¿El learning rate y el lote salen de barridos o de leyes de escala, no de una intuición?
3. ¿Cargan bien los checkpoints, y el cargador de datos reanuda donde lo dejó? (capítulo [[xalm]])
4. ¿Vigilas la pérdida, la norma del gradiente, los tokens por segundo y evaluaciones periódicas? (capítulos [[xfal]] y [[yest]])
5. ¿Está descontaminado el conjunto de datos? (capítulo [[yded]])
6. ¿Está apuntada toda la configuración? (capítulo [[zpap]])

### Ejercicios

?? Doblas el tamaño de lote y el modelo necesita el mismo número de pasos para llegar a la misma pérdida. ¿Qué significa? || Que estás por encima del lote crítico: cada paso usa el doble de tokens sin avanzar más, así que gastas el doble para llegar al mismo sitio. Por debajo del lote crítico, doblar el lote reduciría casi a la mitad los pasos.
?? Tu modelo de 1.000 millones diverge a los 20.000 pasos con un learning rate de 3 × 10⁻³. ¿Qué pruebas, de más barato a más caro? || Bajar el learning rate o alargar el calentamiento, recortar el gradiente si no lo hacías, añadir QK-norm o z-loss, y revisar los datos de los lotes previos al pico.
?? ¿Por qué se amplía el contexto al final y no al principio? || Porque la mayor parte del aprendizaje no necesita contextos largos, y entrenar con ellos cuesta mucho más. Una fase final corta basta para adaptar el modelo.

### Fuentes

- Hugging Face, [SmolLM3: smol, multilingual, long-context reasoner](https://huggingface.co/blog/smollm3) (2025).
- OLMo Team, [2 OLMo 2 Furious](https://arxiv.org/abs/2501.00656) (2025).
- McCandlish y otros, [An Empirical Model of Large-Batch Training](https://arxiv.org/abs/1812.06162) (2018); Zhang y otros, [How Does Critical Batch Size Scale in Pre-training?](https://arxiv.org/abs/2410.21676) (2024).
- Chowdhery y otros, [PaLM](https://arxiv.org/abs/2204.02311) (2022), sobre z-loss.
- Wortsman y otros, [Small-scale proxies for large-scale Transformer training instabilities](https://arxiv.org/abs/2309.14322) (2023).
- DeepSeek-AI, [DeepSeek-V3](https://arxiv.org/abs/2412.19437) (2024); Peng y otros, [YaRN](https://arxiv.org/abs/2309.00071) (2023).
=====EN=====
%f Reviewed in December 2026 · PyTorch 2.16 · References: OLMo 2, SmolLM3, Llama 3, DeepSeek-V3, McCandlish et al. (2018), Zhang et al. (2024).

!! Pre-training means putting everything before into a recipe: architecture, tokenizer, data mixture, optimizer, batch size, learning-rate schedule, numerical precision and monitoring. Hardly any decision is new; the hard part is making them all fit together and getting the run to the end without diverging.

### A reference recipe

The technical reports of open models describe complete recipes. SmolLM3 (Hugging Face, 2025) is a good example at modest scale:

| Decision | SmolLM3 (3 billion) |
|---|---|
| Architecture | Dense Transformer, GQA, RoPE, no RoPE in 1 of every 4 layers |
| Tokenizer | Llama 3.2's (128,256 tokens) |
| Data | 11.2 trillion tokens in three phases: web, code and maths, with more quality at the end (chapter [[ycal]]) |
| Optimizer | AdamW, learning rate 2 × 10⁻⁴, β₂ = 0.95, weight decay 0.1 (but not on the embeddings), gradient clipping 1.0 |
| Batch | 2.36 million tokens (4,096-token sequences) |
| Schedule | WSD: 2,000 warm-up steps and decay to zero over the last 10% |
| Hardware | 384 H100s for 24 days |
| Context | 4,096 tokens, later extended to 32,000 and 64,000 by raising the RoPE base |

OLMo 2 also published all its checkpoints and logs, and is the best source for seeing how a real training run evolves.

### Batch size

A larger batch gives a less noisy gradient and makes better use of more GPUs. But beyond a certain size, **doubling the batch no longer halves the steps** needed: more tokens are spent to reach the same loss. That point is the **critical batch size**.

McCandlish et al. (2018) related it to the "gradient noise scale": it grows as the loss goes down. That's why it makes sense to start with smaller batches and increase them during training (DeepSeek-V3 and others do this). Zhang et al. (2024) found that the critical batch grows mainly with the **amount of training data**, not with model size.

@@lab research/lote.py

%no We haven't run it for this book. It needs `mini.py` and takes a few minutes on CPU.

When you run it you'll see which batch size reaches the lowest loss with the same tokens. What to expect: small batches take many steps and use the data well, and beyond a certain size the loss gets worse because there are too few steps. That point is this problem's critical batch. Note that the script uses the same learning rate for every batch size; with large batches it's worth raising it.

### Learning rate and warm-up

- **Warm-up:** a few hundred or a few thousand steps raising the learning rate from zero. Without it, Adam takes huge steps at the start, when its estimates of v aren't good yet.
- **Peak value:** found with sweeps on small models and transferred with μP or with hyperparameter scaling laws (chapter [[zopt]]). As a reference, with AdamW: 3 × 10⁻⁴ for Llama 3 8B and 2 × 10⁻⁴ for SmolLM3; larger models use lower values (8 × 10⁻⁵ for Llama 3 405B).
- **Batch and learning rate go together:** if you change one, you have to retune the other.

### Stability

Long runs fail mainly because of **loss spikes** (chapter [[xfal]]). What is included by default today to avoid them:

- **QK-norm** and, in some models, *z-loss* on the output logits (introduced by PaLM).
- **No weight decay on embeddings or normalizations,** in many recipes.
- **Careful initialization:** a small standard deviation (for example, 0.02) and each block's output projections scaled according to depth.
- **Precision:** BF16 with FP32 accumulation and master copy. FP8 (DeepSeek-V3 was the first large open model trained this way) needs per-block scales and keeping the delicate parts in BF16 (chapter [[xgpu]]).

Wortsman et al. (2023) showed that many of these instabilities can be reproduced in small models with high learning rates, which lets you study them cheaply.

### Extending the context

Training with long sequences from the start is expensive: attention grows with the square of the length. The usual approach is to pre-train with 4,000 or 8,000 tokens and extend at the end with a short phase of long documents. With RoPE, the frequencies' **base is raised** or methods like YaRN are used so that the new positions don't fall outside what has been seen. And you have to evaluate that the model really uses the long context, not just that the loss doesn't get worse.

### Checklist before launching

1. Have you reproduced the recipe at small scale and does it give what's expected?
2. Do the learning rate and batch come from sweeps or scaling laws, not from a hunch?
3. Do checkpoints load properly, and does the data loader resume where it left off? (chapter [[xalm]])
4. Are you monitoring the loss, the gradient norm, tokens per second and periodic evaluations? (chapters [[xfal]] and [[yest]])
5. Is the dataset decontaminated? (chapter [[yded]])
6. Is the whole configuration recorded? (chapter [[zpap]])

### Exercises

?? You double the batch size and the model needs the same number of steps to reach the same loss. What does it mean? || That you're above the critical batch: each step uses twice the tokens without making more progress, so you spend twice as much to get to the same place. Below the critical batch, doubling the batch would almost halve the steps.
?? Your 1-billion-parameter model diverges at 20,000 steps with a learning rate of 3 × 10⁻³. What do you try, from cheapest to most expensive? || Lower the learning rate or lengthen the warm-up, clip the gradient if you weren't, add QK-norm or z-loss, and check the data in the batches before the spike.
?? Why is the context extended at the end and not at the start? || Because most of the learning doesn't need long contexts, and training with them costs much more. A short final phase is enough to adapt the model.

### Sources

- Hugging Face, [SmolLM3: smol, multilingual, long-context reasoner](https://huggingface.co/blog/smollm3) (2025).
- OLMo Team, [2 OLMo 2 Furious](https://arxiv.org/abs/2501.00656) (2025).
- McCandlish et al., [An Empirical Model of Large-Batch Training](https://arxiv.org/abs/1812.06162) (2018); Zhang et al., [How Does Critical Batch Size Scale in Pre-training?](https://arxiv.org/abs/2410.21676) (2024).
- Chowdhery et al., [PaLM](https://arxiv.org/abs/2204.02311) (2022), on z-loss.
- Wortsman et al., [Small-scale proxies for large-scale Transformer training instabilities](https://arxiv.org/abs/2309.14322) (2023).
- DeepSeek-AI, [DeepSeek-V3](https://arxiv.org/abs/2412.19437) (2024); Peng et al., [YaRN](https://arxiv.org/abs/2309.00071) (2023).
