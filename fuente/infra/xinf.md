%f Revisado en diciembre de 2026 · vLLM 0.36 · SGLang 1.0 · transformers 5.27.

!! Servir un modelo es otro problema que entrenarlo. Generar es casi siempre cuestión de memoria, no de cálculo. Los servidores modernos agrupan peticiones sin parar, guardan las claves y valores de la atención en páginas, reutilizan prefijos comunes y adivinan tokens por adelantado.

### Dos fases muy distintas

1. **Prefill:** se procesa el *prompt* entero de golpe. Muchos tokens a la vez, matrices grandes: limitado por cálculo (capítulo [[xgpu]]).
2. **Decode:** se genera un token cada vez. Para cada uno hay que leer **todos los pesos** del modelo y la caché KV: limitado por memoria.

!e Un modelo de 8.000 millones en BF16 ocupa 16 GB. Para generar un token hay que leerlos todos. Con los 3,35 TB/s de una H100, eso son unos 4,8 ms por token: como mucho unos **210 tokens por segundo** para una sola conversación, por mucho cálculo que sobre. La solución es procesar muchas conversaciones a la vez: los pesos se leen una vez y sirven para todas.

Las métricas que importan:

| Métrica | Qué mide |
|---|---|
| TTFT (*time to first token*) | Cuánto espera el usuario hasta ver algo; lo domina el prefill |
| ITL o TPOT (tiempo entre tokens) | La fluidez del texto; lo domina el decode |
| Rendimiento (tokens/s en total) | Cuántos usuarios atiendes con el mismo hardware |

Siempre hay un compromiso: lotes más grandes dan más rendimiento total pero empeoran la latencia de cada usuario.

### La caché KV

Al generar, cada token nuevo necesita las claves (K) y valores (V) de todos los anteriores. En vez de recalcularlos, se guardan: la **caché KV**.

$$ bytes por token = 2 · capas · cabezas KV · dimensión de cabeza · bytes por número

@@lab infra/kvcache.py

%ok Probado con transformers 5.27 y PyTorch 2.16 en CPU, con un modelo pequeño de pesos aleatorios.

@@out kvcache

Para un modelo con la forma de Llama 3 8B, cada token ocupa 128 KiB: una conversación de 8.192 tokens, 1 GiB. Sin GQA (capítulo [[c9]]) serían cuatro veces más. Con 100 usuarios simultáneos, la caché KV ocupa mucho más que el propio modelo. Por eso se inventaron GQA, MLA (DeepSeek) y la atención de ventana deslizante, y por eso cuantizar la caché a FP8 es habitual.

Generar con caché da los mismos tokens y es casi el doble de rápido aquí, con secuencias cortas y un modelo diminuto. La diferencia crece con la longitud: sin caché, cada token nuevo recalcula todos los anteriores.

### PagedAttention y continuous batching

Las dos ideas que hicieron posible vLLM:

- **PagedAttention** (Kwon y otros, 2023): la caché KV se guarda en bloques pequeños de tamaño fijo, como las páginas de la memoria virtual de un sistema operativo. No hace falta reservar de antemano el máximo de cada conversación, y se desperdicia muy poca memoria. Esa memoria libre se convierte en más usuarios a la vez.
- **Continuous batching** (Orca, Yu y otros, 2022): el lote se recompone en cada paso. Cuando una conversación termina, entra otra enseguida, sin esperar a que acaben todas las del lote.

Otras técnicas que hoy vienen activadas o son fáciles de activar:

- **Caché de prefijos:** si muchas peticiones empiezan igual (el mismo *system prompt*, el mismo documento), se reutiliza su caché KV. SGLang lo generalizó con **RadixAttention**, un árbol de prefijos.
- **Chunked prefill:** un prompt largo se trocea y se intercala con pasos de decode, para no congelar a los demás usuarios.
- **Prefill y decode separados** (*disaggregation*): unas GPUs hacen solo prefill y otras solo decode, y se pasan la caché KV por la red. Cada fase se ajusta por separado. Es habitual en despliegues grandes.

### Cuantizar para servir

Menos bytes por peso significa menos memoria que leer en cada token, y por tanto más velocidad en decode:

| Formato | Bytes por peso | Comentario |
|---|---|---|
| BF16 | 2 | Referencia |
| FP8 (pesos y activaciones) | 1 | Calidad casi idéntica; nativo en Hopper y Blackwell |
| INT4 solo pesos (AWQ, GPTQ) | ~0,5 | Muy usado; pérdida pequeña pero medible |
| NVFP4 | ~0,56 (con las escalas) | Blackwell; pesos y activaciones en 4 bits |

Mide siempre la calidad tras cuantizar con tus propias evaluaciones (capítulo [[yest]]): las pérdidas son desiguales según la tarea.

### Decodificación especulativa

Un modelo pequeño (o unas cabezas extra del propio modelo) propone k tokens, y el modelo grande los verifica todos en **una** pasada, que cuesta casi lo mismo que generar uno, porque el decode está limitado por memoria. Se aceptan los que coinciden con lo que el modelo grande habría elegido, y la salida tiene exactamente la misma distribución que sin especular.

Si cada borrador se acepta con probabilidad α, la media de tokens por pasada del modelo grande es (1 − α^(k+1)) / (1 − α). Con α = 0,8 y k = 4, son 3,36 tokens por pasada (salida de arriba). Variantes actuales: **EAGLE** (cabezas ligeras que predicen a partir de las representaciones internas) y **MTP** (*multi-token prediction*), cabezas entrenadas junto con el modelo, como en DeepSeek-V3.

### Servir con vLLM o SGLang

```bash
pip install vllm
vllm serve HuggingFaceTB/SmolLM3-3B --max-model-len 8192
# en otra terminal: API compatible con OpenAI en el puerto 8000
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "HuggingFaceTB/SmolLM3-3B", "messages": [{"role": "user", "content": "Hola"}]}'
```

%no No probado aquí: vLLM y SGLang necesitan una GPU, y este equipo no tiene una utilizable. Las órdenes son las de su documentación.

Para un modelo que no cabe en una GPU, `--tensor-parallel-size 2` lo reparte entre dos con paralelismo de tensor (capítulo [[xpar]]). SGLang se lanza con `python -m sglang.launch_server --model-path ...` y ofrece la misma API. En un portátil sin GPU, **llama.cpp** con modelos GGUF cuantizados (capítulo [[i9]]) es la opción práctica.

### Medir un servidor

Mide con carga realista, no con una sola petición: varias longitudes de prompt y de respuesta, y un número creciente de usuarios simultáneos. vLLM trae `vllm bench serve` para esto. Dibuja rendimiento total frente a latencia por usuario y elige el punto de trabajo que cumpla tu objetivo (por ejemplo, TTFT por debajo de 1 s en el 99% de las peticiones).

### Ejercicios

?? Un modelo de 70.000 millones en FP8 en una GPU con 3,35 TB/s. ¿Cuál es el máximo de tokens por segundo para un único usuario? || 70 GB / 3,35 TB/s ≈ 21 ms por token, unos 48 tokens por segundo como mucho, sin contar la caché KV.
?? Un modelo tiene 40 capas, 8 cabezas KV de dimensión 128 y la caché en FP8. ¿Cuánto ocupa una conversación de 32.000 tokens? || 2 × 40 × 8 × 128 × 1 = 81.920 bytes por token; × 32.000 ≈ 2,6 GB.
?? ¿Por qué la decodificación especulativa acelera aunque haga más cálculo? || Porque el decode está limitado por memoria: verificar k tokens en una pasada lee los pesos una sola vez, y sobraba cálculo.
?? Tus usuarios se quejan de que la primera palabra tarda mucho cuando hay documentos largos en el prompt. ¿Qué pruebas? || Caché de prefijos si los documentos se repiten, chunked prefill para no bloquear, y separar prefill y decode si la escala lo justifica.

### Fuentes

- Kwon y otros, [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) (2023), el artículo de vLLM.
- Yu y otros, *Orca: A Distributed Serving System for Transformer-Based Generative Models* (OSDI 2022).
- Zheng y otros, [SGLang](https://arxiv.org/abs/2312.07104) (2023).
- Zhong y otros, [DistServe](https://arxiv.org/abs/2401.09670) (2024): prefill y decode separados.
- Leviathan y otros, [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) (2022); Li y otros, [EAGLE](https://arxiv.org/abs/2401.15077) (2024).
- Lin y otros, [AWQ](https://arxiv.org/abs/2306.00978) (2023); Frantar y otros, [GPTQ](https://arxiv.org/abs/2210.17323) (2022).
- [vLLM](https://docs.vllm.ai/) y [SGLang](https://docs.sglang.ai/).
=====EN=====
%f Reviewed in December 2026 · vLLM 0.36 · SGLang 1.0 · transformers 5.27.

!! Serving a model is a different problem from training it. Generating is almost always a question of memory, not compute. Modern servers batch requests continuously, store the attention keys and values in pages, reuse common prefixes and guess tokens ahead of time.

### Two very different phases

1. **Prefill:** the whole *prompt* is processed in one go. Many tokens at once, large matrices: compute-bound (chapter [[xgpu]]).
2. **Decode:** one token is generated at a time. For each one you have to read **all the model's weights** and the KV cache: memory-bound.

!e An 8-billion-parameter model in BF16 takes 16 GB. To generate a token you have to read all of it. With an H100's 3.35 TB/s, that's about 4.8 ms per token: at most about **210 tokens per second** for a single conversation, however much compute is left over. The solution is to process many conversations at once: the weights are read once and serve them all.

The metrics that matter:

| Metric | What it measures |
|---|---|
| TTFT (*time to first token*) | How long the user waits before seeing anything; dominated by prefill |
| ITL or TPOT (time between tokens) | How smoothly the text flows; dominated by decode |
| Throughput (total tokens/s) | How many users you serve with the same hardware |

There is always a trade-off: bigger batches give more total throughput but worsen each user's latency.

### The KV cache

When generating, each new token needs the keys (K) and values (V) of all the previous ones. Instead of recomputing them, they are stored: the **KV cache**.

$$ bytes per token = 2 · layers · KV heads · head dimension · bytes per number

@@lab infra/kvcache.py

%ok Tested with transformers 5.27 and PyTorch 2.16 on CPU, with a small model with random weights.

@@out kvcache

For a model shaped like Llama 3 8B, each token takes 128 KiB: an 8,192-token conversation, 1 GiB. Without GQA (chapter [[c9]]) it would be four times as much. With 100 simultaneous users, the KV cache takes far more than the model itself. That's why GQA, MLA (DeepSeek) and sliding-window attention were invented, and why quantizing the cache to FP8 is common.

Generating with the cache gives the same tokens and is almost twice as fast here, with short sequences and a tiny model. The gap grows with length: without a cache, each new token recomputes all the previous ones.

### PagedAttention and continuous batching

The two ideas that made vLLM possible:

- **PagedAttention** (Kwon et al., 2023): the KV cache is stored in small fixed-size blocks, like the pages of an operating system's virtual memory. There's no need to reserve each conversation's maximum in advance, and very little memory is wasted. That freed memory turns into more users at once.
- **Continuous batching** (Orca, Yu et al., 2022): the batch is recomposed at every step. When a conversation finishes, another one comes in straight away, without waiting for all the ones in the batch to end.

Other techniques that are on by default today or easy to switch on:

- **Prefix caching:** if many requests start the same way (the same *system prompt*, the same document), their KV cache is reused. SGLang generalized this with **RadixAttention**, a prefix tree.
- **Chunked prefill:** a long prompt is split up and interleaved with decode steps, so the other users don't freeze.
- **Separate prefill and decode** (*disaggregation*): some GPUs do only prefill and others only decode, passing the KV cache over the network. Each phase is tuned separately. It's common in large deployments.

### Quantizing for serving

Fewer bytes per weight means less memory to read for each token, and so more speed in decode:

| Format | Bytes per weight | Comment |
|---|---|---|
| BF16 | 2 | Reference |
| FP8 (weights and activations) | 1 | Almost identical quality; native on Hopper and Blackwell |
| Weight-only INT4 (AWQ, GPTQ) | ~0.5 | Widely used; small but measurable loss |
| NVFP4 | ~0.56 (with the scales) | Blackwell; weights and activations in 4 bits |

Always measure quality after quantizing with your own evaluations (chapter [[yest]]): the losses vary by task.

### Speculative decoding

A small model (or a few extra heads of the model itself) proposes k tokens, and the big model verifies them all in **one** pass, which costs almost the same as generating one, because decode is memory-bound. The ones that match what the big model would have chosen are accepted, and the output has exactly the same distribution as without speculation.

If each draft is accepted with probability α, the average number of tokens per big-model pass is (1 − α^(k+1)) / (1 − α). With α = 0.8 and k = 4, that's 3.36 tokens per pass (output above). Current variants: **EAGLE** (light heads that predict from the internal representations) and **MTP** (*multi-token prediction*), heads trained together with the model, as in DeepSeek-V3.

### Serving with vLLM or SGLang

```bash
pip install vllm
vllm serve HuggingFaceTB/SmolLM3-3B --max-model-len 8192
# in another terminal: OpenAI-compatible API on port 8000
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "HuggingFaceTB/SmolLM3-3B", "messages": [{"role": "user", "content": "Hello"}]}'
```

%no Not tested here: vLLM and SGLang need a GPU, and this machine doesn't have a usable one. The commands are those in their documentation.

For a model that doesn't fit on one GPU, `--tensor-parallel-size 2` splits it across two with tensor parallelism (chapter [[xpar]]). SGLang is launched with `python -m sglang.launch_server --model-path ...` and offers the same API. On a laptop without a GPU, **llama.cpp** with quantized GGUF models (chapter [[i9]]) is the practical option.

### Measuring a server

Measure under realistic load, not with a single request: various prompt and response lengths, and a growing number of simultaneous users. vLLM ships `vllm bench serve` for this. Plot total throughput against per-user latency and pick the operating point that meets your goal (for example, TTFT under 1 s for 99% of requests).

### Exercises

?? A 70-billion-parameter model in FP8 on a GPU with 3.35 TB/s. What is the maximum tokens per second for a single user? || 70 GB / 3.35 TB/s ≈ 21 ms per token, about 48 tokens per second at most, not counting the KV cache.
?? A model has 40 layers, 8 KV heads of dimension 128 and the cache in FP8. How much does a 32,000-token conversation take? || 2 × 40 × 8 × 128 × 1 = 81,920 bytes per token; × 32,000 ≈ 2.6 GB.
?? Why does speculative decoding speed things up even though it does more computation? || Because decode is memory-bound: verifying k tokens in one pass reads the weights only once, and there was compute to spare.
?? Your users complain that the first word takes a long time when there are long documents in the prompt. What do you try? || Prefix caching if the documents repeat, chunked prefill so as not to block, and separating prefill and decode if the scale justifies it.

### Sources

- Kwon et al., [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) (2023), the vLLM paper.
- Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models* (OSDI 2022).
- Zheng et al., [SGLang](https://arxiv.org/abs/2312.07104) (2023).
- Zhong et al., [DistServe](https://arxiv.org/abs/2401.09670) (2024): separate prefill and decode.
- Leviathan et al., [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) (2022); Li et al., [EAGLE](https://arxiv.org/abs/2401.15077) (2024).
- Lin et al., [AWQ](https://arxiv.org/abs/2306.00978) (2023); Frantar et al., [GPTQ](https://arxiv.org/abs/2210.17323) (2022).
- [vLLM](https://docs.vllm.ai/) and [SGLang](https://docs.sglang.ai/).
