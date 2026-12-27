%f Revisado en diciembre de 2026 · PyTorch 2.16 · Referencias: Llama 3, DeepSeek-V3, Gemma 3, Qwen3-Next, Kimi Linear, Step 3.5 Flash.

!! Desde 2017 el Transformer ha cambiado en muchos detalles pero no en lo esencial. La receta actual: normalización antes de cada bloque con RMSNorm, SwiGLU, RoPE, atención con pocas cabezas de claves y valores, QK-norm, y cada vez más mezcla de expertos y capas de atención baratas (ventana deslizante o atención lineal) intercaladas con unas pocas de atención completa.

### Del Transformer de 2017 al de hoy

| Pieza | 2017 | Hoy | Por qué |
|---|---|---|---|
| Normalización | LayerNorm después del bloque (*post-norm*) | RMSNorm antes del bloque (*pre-norm*) | Entrena estable sin calentamiento delicado (Xiong y otros, 2020); RMSNorm es más simple |
| Activación del MLP | ReLU | SwiGLU | Mejor calidad con los mismos parámetros (Shazeer, 2020) |
| Posiciones | Sinusoidales sumadas | RoPE: rotar consultas y claves | Codifica distancias relativas; se puede extender a contextos más largos |
| Cabezas de K y V | Una por cabeza | Compartidas (GQA) o comprimidas (MLA) | Caché KV mucho más pequeña (capítulo [[xinf]]) |
| Estabilidad | — | QK-norm, z-loss | Evita que los logits de la atención crezcan sin control |
| Sesgos (*bias*) | En todas las capas | Casi ninguno | No aportan y complican |

El capítulo [[c8]] explica el bloque básico y el [[c9]] las variantes. Aquí se prueban en un experimento.

### Laboratorio: comparar variantes

Este laboratorio usa un GPT de caracteres configurable, `mini.py`, que sirve para todos los experimentos de esta especialización. Todas las variantes tienen el mismo número de pasos, datos y learning rate, y se repiten con 3 semillas.

@@lab research/arquitectura.py

%ok Probado con PyTorch 2.16 en CPU (16 núcleos, unos 5 minutos). Necesita `mini.py` y el Quijote.

@@out arquitectura

Cómo leerlo:

- **RoPE es, con diferencia, lo que más ayuda** aquí: baja la pérdida de 1,97 a 1,70. Con solo 500 pasos, las posiciones aprendidas apenas tienen tiempo de aprender nada útil; RoPE trae la información de posición hecha.
- **SwiGLU** mejora un poco (1,97 → 1,93) con casi los mismos parámetros. La diferencia es mayor que la desviación entre semillas, así que es probable que sea real.
- **Todo junto** (SwiGLU, RoPE y QK-norm) da el mejor resultado, 1,65.
- **Post-norm gana a pre-norm** en este modelo de 3 capas, también subiendo el learning rate. No contradice la tabla: la ventaja de pre-norm es la *estabilidad* en modelos profundos, y con 3 capas no hay inestabilidad que evitar.
- Triplicar el learning rate mejora mucho a los dos: 3e-3 era demasiado bajo. Antes de comparar arquitecturas hay que ajustar el learning rate de cada una, o la comparación favorece a la que tuvo suerte con el valor elegido (capítulo [[zabl]]).

!n A esta escala (cientos de miles de parámetros, 1 millón de caracteres) algunas mejoras conocidas no se notan, y alguna sale al revés. Es una lección en sí misma: muchas decisiones de arquitectura solo se ven a escala, y lo que funciona en pequeño no siempre se mantiene (capítulo [[zesc]]).

### Mezcla de expertos (MoE)

En un MoE, el MLP de cada bloque se sustituye por muchos expertos (MLP más pequeños) y un **enrutador** que manda cada token a unos pocos. El modelo tiene muchos parámetros pero usa pocos por token. Los grandes modelos abiertos actuales son casi todos MoE: DeepSeek-V3 (671.000 millones de parámetros, 37.000 millones activos), Qwen3, Kimi K2, GLM o Step 3.5 Flash (196.000 millones, 11.000 millones activos).

Decisiones de diseño:

- **Muchos expertos pequeños** (*fine-grained*, como en DeepSeekMoE) mejor que pocos grandes, más uno o dos **expertos compartidos** que ven todos los tokens.
- **Equilibrar la carga:** si el enrutador manda casi todo a unos pocos expertos, el resto no aprende y las GPUs se desequilibran (capítulo [[xpar]]). Antes se añadía una pérdida auxiliar; DeepSeek-V3 la sustituyó por un sesgo por experto que se ajusta solo, sin pérdida extra.
- **Cuántos activos:** de 8 a 16 de entre 128 a 512 expertos es habitual hoy.

### Atención más barata para contextos largos

La atención completa cuesta en proporción al cuadrado de la longitud, y su caché KV crece con ella. Hay tres familias de soluciones, que hoy se combinan en **modelos híbridos**:

1. **Ventana deslizante** (*sliding window*): cada token solo mira los últimos W. Gemma 3 intercala 5 capas locales por cada capa global; Step 3.5 Flash, 3 por cada una.
2. **Atención lineal y modelos de estado** (Mamba, Mamba-2, Gated DeltaNet): un estado de tamaño fijo resume todo lo anterior. Coste lineal y memoria constante, pero recuerdan peor los detalles exactos.
3. **Comprimir la caché:** MLA (DeepSeek-V2 y V3) guarda una versión comprimida de K y V.

Ejemplos recientes de híbridos: Qwen3-Next combina capas Gated DeltaNet con capas de atención completa, y Kimi Linear (2025) mezcla capas de su propia atención lineal con MLA, y supera a un modelo de solo MLA entrenado igual, reduciendo mucho la caché KV.

### Predecir varios tokens

**MTP** (*multi-token prediction*): además del siguiente token, el modelo aprende a predecir los siguientes con cabezas extra. Gloeckle y otros (2024) vieron que mejora el aprendizaje en modelos grandes, y DeepSeek-V3 lo usa también para la decodificación especulativa (capítulo [[xinf]]).

### Ejercicios

?? Un MoE tiene 64 expertos, cada uno con 50 millones de parámetros, y activa 4 por token. ¿Cuántos parámetros de expertos tiene y cuántos usa por token? || 64 × 50 = 3.200 millones en total; 4 × 50 = 200 millones activos por token, más las partes compartidas (atención, embeddings).
?? ¿Por qué los modelos híbridos no quitan del todo la atención completa? || Porque las capas lineales o de ventana recuerdan peor los detalles exactos de muy atrás (copiar, buscar un dato concreto). Unas pocas capas completas recuperan esa capacidad.
?? En tu experimento, una variante mejora la pérdida un 0,3% con una semilla. ¿Qué te falta para creerlo? || Varias semillas para conocer la variación, y comprobar si la mejora se mantiene a otra escala o con otro learning rate (capítulo [[zabl]]).

### Fuentes

- Vaswani y otros, [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017); Xiong y otros, [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745) (2020).
- Zhang y Sennrich, [RMSNorm](https://arxiv.org/abs/1910.07467) (2019); Shazeer, [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) (2020); Su y otros, [RoFormer](https://arxiv.org/abs/2104.09864) (2021).
- Ainslie y otros, [GQA](https://arxiv.org/abs/2305.13245) (2023); Dehghani y otros, [ViT-22B](https://arxiv.org/abs/2302.05442) (2023), sobre QK-norm.
- Dai y otros, [DeepSeekMoE](https://arxiv.org/abs/2401.06066) (2024); DeepSeek-AI, [DeepSeek-V2](https://arxiv.org/abs/2405.04434) y [DeepSeek-V3](https://arxiv.org/abs/2412.19437) (2024).
- Gemma Team, [Gemma 3](https://arxiv.org/abs/2503.19786) (2025); Huang y otros, [Step 3.5 Flash](https://arxiv.org/abs/2602.10604) (2026).
- Gu y Dao, [Mamba](https://arxiv.org/abs/2312.00752) (2023); Dao y Gu, [Mamba-2](https://arxiv.org/abs/2405.21060) (2024); Yang y otros, [Gated Delta Networks](https://arxiv.org/abs/2412.06464) (2024); Kimi Team, [Kimi Linear](https://arxiv.org/abs/2510.26692) (2025).
- Gloeckle y otros, [Multi-token Prediction](https://arxiv.org/abs/2404.19737) (2024).
=====EN=====
%f Reviewed in December 2026 · PyTorch 2.16 · References: Llama 3, DeepSeek-V3, Gemma 3, Qwen3-Next, Kimi Linear, Step 3.5 Flash.

!! Since 2017 the Transformer has changed in many details but not in its essence. Today's recipe: normalization before each block with RMSNorm, SwiGLU, RoPE, attention with few key and value heads, QK-norm, and increasingly mixture of experts and cheap attention layers (sliding window or linear attention) interleaved with a few full-attention layers.

### From the 2017 Transformer to today's

| Part | 2017 | Today | Why |
|---|---|---|---|
| Normalization | LayerNorm after the block (*post-norm*) | RMSNorm before the block (*pre-norm*) | Trains stably without delicate warm-up (Xiong et al., 2020); RMSNorm is simpler |
| MLP activation | ReLU | SwiGLU | Better quality with the same parameters (Shazeer, 2020) |
| Positions | Added sinusoids | RoPE: rotating queries and keys | Encodes relative distances; can be extended to longer contexts |
| K and V heads | One per head | Shared (GQA) or compressed (MLA) | A much smaller KV cache (chapter [[xinf]]) |
| Stability | — | QK-norm, z-loss | Keeps attention logits from growing out of control |
| Biases | In every layer | Almost none | They add nothing and complicate things |

Chapter [[c8]] explains the basic block and [[c9]] the variants. Here they are tested in an experiment.

### Lab: comparing variants

This lab uses a configurable character GPT, `mini.py`, which serves for all the experiments in this specialization. All variants have the same number of steps, data and learning rate, and are repeated with 3 seeds.

@@lab research/arquitectura.py

%ok Tested with PyTorch 2.16 on CPU (16 cores, about 5 minutes). It needs `mini.py` and the Quijote.

@@out arquitectura

How to read it:

- **RoPE is by far what helps most** here: it lowers the loss from 1.97 to 1.70. With only 500 steps, learned positions barely have time to learn anything useful; RoPE brings position information ready-made.
- **SwiGLU** helps a little (1.97 → 1.93) with almost the same parameters. The difference is larger than the spread across seeds, so it's probably real.
- **Everything together** (SwiGLU, RoPE and QK-norm) gives the best result, 1.65.
- **Post-norm beats pre-norm** in this 3-layer model, also with a higher learning rate. That doesn't contradict the table: pre-norm's advantage is *stability* in deep models, and with 3 layers there is no instability to avoid.
- Tripling the learning rate helps both a lot: 3e-3 was too low. Before comparing architectures you have to tune each one's learning rate, or the comparison favours whichever was lucky with the chosen value (chapter [[zabl]]).

!n At this scale (hundreds of thousands of parameters, 1 million characters) some known improvements don't show, and one comes out backwards. That is a lesson in itself: many architecture decisions only show at scale, and what works small doesn't always hold up (chapter [[zesc]]).

### Mixture of experts (MoE)

In an MoE, each block's MLP is replaced by many experts (smaller MLPs) and a **router** that sends each token to a few of them. The model has many parameters but uses few per token. Today's large open models are almost all MoE: DeepSeek-V3 (671 billion parameters, 37 billion active), Qwen3, Kimi K2, GLM or Step 3.5 Flash (196 billion, 11 billion active).

Design decisions:

- **Many small experts** (*fine-grained*, as in DeepSeekMoE) rather than a few large ones, plus one or two **shared experts** that see every token.
- **Load balancing:** if the router sends almost everything to a few experts, the rest don't learn and the GPUs get unbalanced (chapter [[xpar]]). An auxiliary loss used to be added; DeepSeek-V3 replaced it with a per-expert bias that adjusts itself, with no extra loss.
- **How many active:** 8 to 16 out of 128 to 512 experts is common today.

### Cheaper attention for long contexts

Full attention costs in proportion to the square of the length, and its KV cache grows with it. There are three families of solutions, which today are combined in **hybrid models**:

1. **Sliding window:** each token only looks at the last W. Gemma 3 interleaves 5 local layers for every global one; Step 3.5 Flash, 3 for each.
2. **Linear attention and state-space models** (Mamba, Mamba-2, Gated DeltaNet): a fixed-size state summarizes everything before. Linear cost and constant memory, but they remember exact details less well.
3. **Compressing the cache:** MLA (DeepSeek-V2 and V3) stores a compressed version of K and V.

Recent examples of hybrids: Qwen3-Next combines Gated DeltaNet layers with full-attention layers, and Kimi Linear (2025) mixes layers of its own linear attention with MLA, and outperforms an MLA-only model trained the same way, while greatly reducing the KV cache.

### Predicting several tokens

**MTP** (*multi-token prediction*): besides the next token, the model learns to predict the following ones with extra heads. Gloeckle et al. (2024) found it improves learning in large models, and DeepSeek-V3 also uses it for speculative decoding (chapter [[xinf]]).

### Exercises

?? An MoE has 64 experts, each with 50 million parameters, and activates 4 per token. How many expert parameters does it have and how many does it use per token? || 64 × 50 = 3.2 billion in total; 4 × 50 = 200 million active per token, plus the shared parts (attention, embeddings).
?? Why don't hybrid models remove full attention altogether? || Because linear or window layers remember exact details from far back less well (copying, looking up a specific fact). A few full layers restore that ability.
?? In your experiment, a variant improves the loss by 0.3% with one seed. What do you need before believing it? || Several seeds to know the variation, and checking whether the improvement holds at another scale or with another learning rate (chapter [[zabl]]).

### Sources

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017); Xiong et al., [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745) (2020).
- Zhang and Sennrich, [RMSNorm](https://arxiv.org/abs/1910.07467) (2019); Shazeer, [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) (2020); Su et al., [RoFormer](https://arxiv.org/abs/2104.09864) (2021).
- Ainslie et al., [GQA](https://arxiv.org/abs/2305.13245) (2023); Dehghani et al., [ViT-22B](https://arxiv.org/abs/2302.05442) (2023), on QK-norm.
- Dai et al., [DeepSeekMoE](https://arxiv.org/abs/2401.06066) (2024); DeepSeek-AI, [DeepSeek-V2](https://arxiv.org/abs/2405.04434) and [DeepSeek-V3](https://arxiv.org/abs/2412.19437) (2024).
- Gemma Team, [Gemma 3](https://arxiv.org/abs/2503.19786) (2025); Huang et al., [Step 3.5 Flash](https://arxiv.org/abs/2602.10604) (2026).
- Gu and Dao, [Mamba](https://arxiv.org/abs/2312.00752) (2023); Dao and Gu, [Mamba-2](https://arxiv.org/abs/2405.21060) (2024); Yang et al., [Gated Delta Networks](https://arxiv.org/abs/2412.06464) (2024); Kimi Team, [Kimi Linear](https://arxiv.org/abs/2510.26692) (2025).
- Gloeckle et al., [Multi-token Prediction](https://arxiv.org/abs/2404.19737) (2024).
