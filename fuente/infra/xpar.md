%f Revisado en diciembre de 2026 · PyTorch 2.16 (DDP, FSDP2, DTensor, torch.distributed.pipelining) · torchtitan 0.5.

!! Hay cinco formas de repartir un entrenamiento entre GPUs: los datos (DP), los pesos (FSDP/ZeRO), cada matriz (TP), las capas (PP) y la secuencia (CP); los modelos MoE añaden una sexta, los expertos (EP). Se combinan según cuánto habla cada una y qué red hay entre las GPUs.

### Por qué hace falta repartir

Del capítulo [[c5]]: entrenar con AdamW en precisión mixta gasta unos 16 bytes por parámetro, más las activaciones. Un modelo de 8.000 millones necesita 128 GB solo en pesos, gradientes y optimizador. No cabe en una GPU de 80 GB. Y aunque cupiera, entrenarlo con billones de tokens en una sola GPU llevaría años.

### 1. Paralelismo de datos (DP / DDP)

Cada GPU tiene una copia entera del modelo y procesa un trozo distinto del lote. Tras el *backward*, un all-reduce promedia los gradientes (capítulo [[xred]]) y todas aplican el mismo paso.

- **Comunicación:** un all-reduce del tamaño de los gradientes por paso, solapado con el *backward*.
- **Memoria:** no ahorra nada; cada GPU guarda todo.
- **Cuándo:** cuando el modelo cabe holgado en una GPU.

### 2. Repartir pesos y estado: ZeRO y FSDP

ZeRO (Rajbhandari y otros, 2019) observó que en DDP todas las GPUs guardan copias idénticas de algo que podrían repartirse:

| Etapa | Qué se reparte entre las N GPUs | Comunicación extra |
|---|---|---|
| ZeRO-1 | Estado del optimizador | Ninguna en la práctica |
| ZeRO-2 | + gradientes | Reduce-scatter en vez de all-reduce |
| ZeRO-3 / FSDP | + pesos | All-gather de los pesos de cada capa antes de usarla, en el *forward* y en el *backward* |

**FSDP2** es la versión actual en PyTorch (`fully_shard`). Cada parámetro es un **DTensor** repartido por la primera dimensión. Antes de cada capa se reúnen sus pesos con un all-gather, se calcula y se liberan. En el *backward*, los gradientes se reparten con un reduce-scatter. La comunicación total es aproximadamente 1,5 veces la de DDP, pero la memoria de pesos, gradientes y optimizador se divide entre N.

@@lab infra/memoria.py

%ok Probado con Python 3.12. No incluye activaciones ni los búferes temporales.

@@out memoria

Con 8 GPUs, un modelo de 8.000 millones pasa de 128 GB por GPU con DDP a 16 GB con FSDP. Pero las activaciones de una secuencia de 8.192 tokens ocupan otros ~36 GB si no se recalculan. Por eso se combinan FSDP y **recalcular activaciones** (*activation checkpointing*, capítulo [[c5]]).

### 3. Paralelismo de tensor (TP)

Se parte cada multiplicación entre varias GPUs. El esquema de Megatron-LM (Shoeybi y otros, 2019) para el MLP:

- La primera matriz se parte **por columnas**: cada GPU calcula una parte de la capa intermedia, sin comunicar.
- La segunda, **por filas**: cada GPU produce una suma parcial de la salida, y un all-reduce las junta.

Así, un MLP o una atención entera solo necesitan **una** comunicación en el *forward* y otra en el *backward*. En la atención se reparten las cabezas.

- **Comunicación:** en cada capa, varias veces por paso, y en el camino crítico. Necesita NVLink.
- **Memoria:** divide pesos y parte de las activaciones entre las GPUs de TP.
- **Cuándo:** modelos que no caben bien con FSDP o que necesitan bajar la memoria de activaciones. Normalmente TP ≤ 8, dentro de un servidor o de un dominio NVLink.

El **paralelismo de secuencia** (SP) complementa a TP: reparte por la dimensión de secuencia las partes que TP no reparte (normalizaciones, *dropout*), cambiando el all-reduce por un reduce-scatter más un all-gather, que mueven lo mismo.

### 4. Paralelismo de tuberías (PP)

Cada grupo de GPUs se queda con un tramo de capas, y el lote se divide en **microlotes** que pasan de etapa en etapa. Solo se envían activaciones entre etapas vecinas, que ocupan poco: funciona incluso entre servidores.

El problema es la **burbuja**: al principio y al final, algunas etapas esperan sin trabajo.

$$ burbuja = (p − 1) / (v · m + p − 1)

con p etapas, m microlotes y v etapas virtuales por GPU (en el esquema 1F1B intercalado, cada GPU tiene varios tramos de capas no contiguos).

@@lab infra/burbuja.py

%ok Probado con Python 3.12.

@@out burbuja

Con 4 etapas y solo 4 microlotes, casi la mitad del tiempo se desperdicia. Hacen falta muchos microlotes (m ≫ p), lo que obliga a lotes globales grandes, o esquemas intercalados. Esquemas más recientes, como **zero-bubble** o **DualPipe** (usado en DeepSeek-V3), reorganizan el *backward* para rellenar casi toda la burbuja.

### 5. Paralelismo de contexto (CP)

Con secuencias de cientos de miles de tokens, las activaciones de una sola secuencia no caben en una GPU. CP reparte la secuencia entre GPUs. La atención necesita que cada token vea a todos los anteriores, así que las claves y los valores circulan en anillo (**Ring Attention**) o se redistribuyen con all-to-all (**Ulysses**).

### 6. Paralelismo de expertos (EP)

En un MoE (capítulo [[c9]]), cada GPU guarda unos pocos expertos. Los tokens se envían con un **all-to-all** a la GPU de su experto y vuelven con otro. Es la comunicación más irregular: depende de a qué experto vaya cada token, y un experto muy popular sobrecarga su GPU. Por eso importa tanto el equilibrado de carga (capítulo [[zarq]]).

### Laboratorio: tres repartos, mismo resultado

@@lab infra/paralelos.py

%ok Probado con 4 procesos en CPU (Gloo). En GPU, cambia `"gloo"` por `"nccl"` y `"cpu"` por `"cuda"`.

@@out paralelos

Los tres dan la misma salida que el modelo sin repartir. DDP guarda en cada proceso los 2,1 millones de parámetros; FSDP2 y TP guardan una cuarta parte. La diferencia está en **cuándo** comunican: FSDP2 reúne los pesos antes de usarlos; TP nunca reúne los pesos, sino que combina las salidas parciales.

### Cómo combinarlos

Los grandes entrenamientos usan 3D, 4D o 5D: varios repartos a la vez, organizados en una **malla** de dispositivos (`DeviceMesh`). Una receta habitual, de dentro afuera:

1. **TP** (y SP) dentro del servidor o del dominio NVLink, porque es lo que más habla.
2. **CP** si las secuencias son muy largas.
3. **PP** entre servidores, si el modelo es tan grande que FSDP solo no basta.
4. **FSDP** (o DP con ZeRO-1) en la dimensión más externa, la de más GPUs.
5. **EP** para los expertos de un MoE, a menudo en el lugar de DP o TP en las capas MoE.

!e Llama 3 405B se entrenó en hasta 16.384 H100 con 4D: TP = 8 dentro del servidor, CP para la fase de contexto largo, PP = 16 entre servidores y FSDP en el resto. Meta informó de un MFU de entre el 38% y el 43% en BF16.

Para empezar: si cabe, **DDP**; si no, **FSDP2**; si aún no, **FSDP2 + TP** dentro del servidor; y solo después PP o CP. torchtitan permite combinarlos con opciones de configuración, y es una buena referencia de cómo se hace con las APIs nativas de PyTorch.

### Fallos típicos

- **Lote global demasiado grande:** cada dimensión de DP multiplica el lote. Más allá del *tamaño de lote crítico*, más lote no acelera el aprendizaje (capítulo [[zpre]]).
- **TP entre servidores:** funciona, pero muy despacio.
- **Desequilibrio en PP:** si una etapa tiene más capas (o los embeddings y la cabeza de salida), todas esperan por ella.
- **Semillas y *dropout*:** con TP, cada GPU debe generar el mismo ruido donde hay réplicas y distinto donde hay trozos. Las librerías lo gestionan; el código casero suele hacerlo mal.

### Ejercicios

?? Un modelo de 70.000 millones, 64 GPUs de 80 GB, FSDP puro. ¿Cuánto ocupan pesos, gradientes y optimizador por GPU? || 70 × 10⁹ × 16 bytes / 64 ≈ 17,5 GB. Cabe, y quedan unos 60 GB para activaciones y búferes.
?? Con PP = 8 y 32 microlotes sin intercalar, ¿qué burbuja hay? ¿Y con v = 2? || 7/(32 + 7) ≈ 18%. Con v = 2: 7/(64 + 7) ≈ 9,9%.
?? ¿Por qué FSDP comunica más que DDP pero puede ser igual de rápido? || Porque el all-gather de la capa siguiente se solapa con el cálculo de la actual. Si la red es lo bastante rápida, la comunicación queda escondida.
?? Tienes 2 servidores de 8 GPUs conectados por InfiniBand. ¿Dónde pondrías TP = 8 y dónde DP = 2? || TP = 8 dentro de cada servidor, por NVLink; DP = 2 (o FSDP) entre los dos servidores.

### Fuentes

- Rajbhandari y otros, [ZeRO](https://arxiv.org/abs/1910.02054) (2019).
- Shoeybi y otros, [Megatron-LM](https://arxiv.org/abs/1909.08053) (2019); Narayanan y otros, [Efficient Large-Scale Language Model Training on GPU Clusters](https://arxiv.org/abs/2104.04473) (2021), donde se describe el 1F1B intercalado.
- Korthikanti y otros, [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198) (2022).
- Liu y otros, [Ring Attention](https://arxiv.org/abs/2310.01889) (2023).
- Meta, [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) (2024).
- [torchtitan](https://github.com/pytorch/torchtitan) y la [documentación de FSDP2](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html).
=====EN=====
%f Reviewed in December 2026 · PyTorch 2.16 (DDP, FSDP2, DTensor, torch.distributed.pipelining) · torchtitan 0.5.

!! There are five ways to split a training run across GPUs: the data (DP), the weights (FSDP/ZeRO), each matrix (TP), the layers (PP) and the sequence (CP); MoE models add a sixth, the experts (EP). They are combined according to how much each one communicates and what network connects the GPUs.

### Why splitting is needed

From chapter [[c5]]: training with AdamW in mixed precision takes about 16 bytes per parameter, plus activations. An 8-billion-parameter model needs 128 GB for weights, gradients and optimizer alone. It doesn't fit on an 80 GB GPU. And even if it did, training it on trillions of tokens on a single GPU would take years.

### 1. Data parallelism (DP / DDP)

Each GPU has a full copy of the model and processes a different slice of the batch. After the backward pass, an all-reduce averages the gradients (chapter [[xred]]) and they all apply the same step.

- **Communication:** one all-reduce of the gradients' size per step, overlapped with the backward pass.
- **Memory:** saves nothing; every GPU stores everything.
- **When:** when the model fits comfortably on one GPU.

### 2. Splitting weights and state: ZeRO and FSDP

ZeRO (Rajbhandari et al., 2019) noticed that in DDP every GPU stores identical copies of things that could be shared out:

| Stage | What is split across the N GPUs | Extra communication |
|---|---|---|
| ZeRO-1 | Optimizer state | None in practice |
| ZeRO-2 | + gradients | Reduce-scatter instead of all-reduce |
| ZeRO-3 / FSDP | + weights | All-gather of each layer's weights before using it, in the forward and backward passes |

**FSDP2** is the current version in PyTorch (`fully_shard`). Each parameter is a **DTensor** split along its first dimension. Before each layer its weights are gathered with an all-gather, computed with and then freed. In the backward pass, gradients are split with a reduce-scatter. Total communication is about 1.5 times that of DDP, but the memory for weights, gradients and optimizer is divided by N.

@@lab infra/memoria.py

%ok Tested with Python 3.12. It doesn't include activations or temporary buffers.

@@out memoria

With 8 GPUs, an 8-billion-parameter model goes from 128 GB per GPU with DDP to 16 GB with FSDP. But the activations for an 8,192-token sequence take another ~36 GB if they aren't recomputed. That's why FSDP is combined with **activation checkpointing** (chapter [[c5]]).

### 3. Tensor parallelism (TP)

Each multiplication is split across several GPUs. The Megatron-LM scheme (Shoeybi et al., 2019) for the MLP:

- The first matrix is split **by columns**: each GPU computes part of the intermediate layer, with no communication.
- The second, **by rows**: each GPU produces a partial sum of the output, and an all-reduce combines them.

So a whole MLP or attention block needs only **one** communication in the forward pass and one in the backward pass. In attention, the heads are split.

- **Communication:** in every layer, several times per step, and on the critical path. It needs NVLink.
- **Memory:** divides the weights and part of the activations among the TP GPUs.
- **When:** models that don't fit well with FSDP or that need lower activation memory. Usually TP ≤ 8, inside one server or one NVLink domain.

**Sequence parallelism** (SP) complements TP: it splits along the sequence dimension the parts that TP doesn't split (normalizations, dropout), replacing the all-reduce with a reduce-scatter plus an all-gather, which move the same amount.

### 4. Pipeline parallelism (PP)

Each group of GPUs keeps a stretch of layers, and the batch is divided into **microbatches** that pass from stage to stage. Only activations are sent between neighbouring stages, and they are small: it works even across servers.

The problem is the **bubble**: at the beginning and end, some stages wait with no work.

$$ bubble = (p − 1) / (v · m + p − 1)

with p stages, m microbatches and v virtual stages per GPU (in the interleaved 1F1B scheme, each GPU holds several non-contiguous stretches of layers).

@@lab infra/burbuja.py

%ok Tested with Python 3.12.

@@out burbuja

With 4 stages and only 4 microbatches, almost half the time is wasted. You need many microbatches (m ≫ p), which forces large global batches, or interleaved schemes. More recent schemes, such as **zero-bubble** or **DualPipe** (used in DeepSeek-V3), rearrange the backward pass to fill almost the whole bubble.

### 5. Context parallelism (CP)

With sequences of hundreds of thousands of tokens, the activations of a single sequence don't fit on one GPU. CP splits the sequence across GPUs. Attention needs every token to see all the previous ones, so keys and values travel round a ring (**Ring Attention**) or are redistributed with all-to-all (**Ulysses**).

### 6. Expert parallelism (EP)

In an MoE (chapter [[c9]]), each GPU stores a few experts. Tokens are sent with an **all-to-all** to their expert's GPU and come back with another. It is the most irregular communication: it depends on which expert each token goes to, and a very popular expert overloads its GPU. That's why load balancing matters so much (chapter [[zarq]]).

### Lab: three splits, same result

@@lab infra/paralelos.py

%ok Tested with 4 processes on CPU (Gloo). On GPU, change `"gloo"` to `"nccl"` and `"cpu"` to `"cuda"`.

@@out paralelos

All three give the same output as the unsplit model. DDP stores all 2.1 million parameters in every process; FSDP2 and TP store a quarter. The difference is **when** they communicate: FSDP2 gathers the weights before using them; TP never gathers the weights, but combines the partial outputs.

### How to combine them

Large training runs use 3D, 4D or 5D: several splits at once, organized in a device **mesh** (`DeviceMesh`). A common recipe, from the inside out:

1. **TP** (and SP) inside the server or NVLink domain, because it communicates the most.
2. **CP** if the sequences are very long.
3. **PP** across servers, if the model is so large that FSDP alone isn't enough.
4. **FSDP** (or DP with ZeRO-1) in the outermost dimension, the one with the most GPUs.
5. **EP** for an MoE's experts, often in place of DP or TP in the MoE layers.

!e Llama 3 405B was trained on up to 16,384 H100s with 4D: TP = 8 inside the server, CP for the long-context phase, PP = 16 across servers and FSDP for the rest. Meta reported an MFU of 38–43% in BF16.

To get started: if it fits, **DDP**; if not, **FSDP2**; if still not, **FSDP2 + TP** inside the server; and only after that PP or CP. torchtitan lets you combine them through configuration options, and it's a good reference for how it's done with PyTorch's native APIs.

### Typical failures

- **Global batch too large:** every DP dimension multiplies the batch. Beyond the *critical batch size*, more batch doesn't speed up learning (chapter [[zpre]]).
- **TP across servers:** it works, but very slowly.
- **Imbalance in PP:** if one stage has more layers (or the embeddings and the output head), everyone waits for it.
- **Seeds and dropout:** with TP, each GPU must generate the same noise where there are replicas and different noise where there are shards. The libraries handle it; home-made code often gets it wrong.

### Exercises

?? A 70-billion-parameter model, 64 GPUs of 80 GB, pure FSDP. How much do weights, gradients and optimizer take per GPU? || 70 × 10⁹ × 16 bytes / 64 ≈ 17.5 GB. It fits, leaving about 60 GB for activations and buffers.
?? With PP = 8 and 32 microbatches without interleaving, what is the bubble? And with v = 2? || 7/(32 + 7) ≈ 18%. With v = 2: 7/(64 + 7) ≈ 9.9%.
?? Why does FSDP communicate more than DDP yet can be just as fast? || Because the next layer's all-gather overlaps with the current layer's computation. If the network is fast enough, the communication is hidden.
?? You have 2 servers of 8 GPUs connected by InfiniBand. Where would you put TP = 8 and where DP = 2? || TP = 8 inside each server, over NVLink; DP = 2 (or FSDP) between the two servers.

### Sources

- Rajbhandari et al., [ZeRO](https://arxiv.org/abs/1910.02054) (2019).
- Shoeybi et al., [Megatron-LM](https://arxiv.org/abs/1909.08053) (2019); Narayanan et al., [Efficient Large-Scale Language Model Training on GPU Clusters](https://arxiv.org/abs/2104.04473) (2021), which describes interleaved 1F1B.
- Korthikanti et al., [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198) (2022).
- Liu et al., [Ring Attention](https://arxiv.org/abs/2310.01889) (2023).
- Meta, [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) (2024).
- [torchtitan](https://github.com/pytorch/torchtitan) and the [FSDP2 documentation](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html).
