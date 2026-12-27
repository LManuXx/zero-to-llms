%f Revisado en diciembre de 2026 · PyTorch 2.16 · Cifras de hardware tomadas de las fichas técnicas de NVIDIA.

!! Una GPU es una máquina para hacer la misma operación sobre muchos datos a la vez. Casi nunca te quedas corto de cálculo: te quedas corto de memoria o de ancho de banda para traer los datos. Saber en qué caso estás es lo primero para optimizar.

### Lo que hay dentro

Una H100 SXM, la gráfica de centro de datos más extendida en 2024–2025, tiene:

| Pieza | H100 SXM | Para qué sirve |
|---|---|---|
| SM (*streaming multiprocessors*) | 132 | Las «fábricas» de cálculo; cada una ejecuta bloques de hilos |
| Tensor cores | 4 por SM | Multiplican bloques pequeños de matrices; dan casi toda la potencia |
| Registros y memoria compartida | hasta 228 KB de compartida por SM | Lo más rápido; lo gestiona el programador del kernel |
| Caché L2 | 50 MB | Compartida por todos los SM |
| HBM3 | 80 GB a 3,35 TB/s | La «VRAM»: grande pero lenta comparada con lo anterior |
| Pico BF16 denso | 989 TFLOPS | Solo con tensor cores y matrices grandes |

Las de consumo siguen el mismo esquema con menos de todo. Una RTX 4090 tiene 24 GB de GDDR6X a unos 1.008 GB/s y unos 165 TFLOPS en BF16 con acumulación en FP32.

**El modelo de ejecución.** Un programa para GPU se llama *kernel*. Se lanza con miles de hilos agrupados en bloques; cada bloque se asigna a un SM, y dentro del SM los hilos van en grupos de 32 llamados *warps*, que ejecutan la misma instrucción a la vez. Cada operación de PyTorch (`a @ b`, `x + y`, `softmax`) lanza uno o varios kernels.

### El roofline: ¿cálculo o memoria?

Cada operación tiene una **intensidad aritmética**: cuántas operaciones hace por cada byte que lee o escribe de la memoria principal.

$$ intensidad = operaciones / bytes movidos

Y cada GPU tiene un **punto de equilibrio**: su pico de cálculo dividido por su ancho de banda. Para la H100, 989 × 10¹² / 3,35 × 10¹² ≈ **295 operaciones por byte**.

- Si la intensidad de tu operación está **por debajo**, la limita la memoria: la GPU espera datos.
- Si está **por encima**, la limita el cálculo: es lo deseable.

@@html
<figure><svg viewBox="0 0 400 228" role="img" aria-label="Gráfico roofline: rendimiento frente a intensidad aritmética, con una rampa limitada por memoria y un techo plano limitado por cálculo">
<path d="M40 180H385M40 180V15" class="lm"/>
<path d="M40 170L200 50H380" class="ls" stroke-width="3"/>
<path d="M200 50V180" class="lp" stroke-dasharray="4 4"/>
<text x="200" y="196" text-anchor="middle" class="s">punto de equilibrio (~295 en H100)</text>
<text x="62" y="128" class="s" transform="rotate(-37 62 128)">limitado por memoria</text>
<text x="290" y="42" text-anchor="middle" class="s">limitado por cálculo</text>
<circle cx="70" cy="148" r="5" class="pk"/><text x="78" y="162" class="s">suma, softmax</text>
<circle cx="330" cy="50" r="5" class="pk"/><text x="330" y="72" text-anchor="middle" class="s">matmul grande</text>
<text x="212" y="222" text-anchor="middle" class="s">intensidad aritmética (escala log) →</text>
<text x="14" y="100" class="s" transform="rotate(-90 14 100)">rendimiento</text>
</svg><figcaption>Las operaciones elemento a elemento viven en la rampa; las multiplicaciones de matrices grandes, en el techo.</figcaption></figure>
@@

Las cuentas para dos casos típicos, en BF16 (2 bytes por número):

- **Multiplicar dos matrices n × n:** 2n³ operaciones y 3n² números movidos. Intensidad = n/3. Con n = 4.096 sale 1.365: limitada por cálculo.
- **Sumar dos vectores:** 1 operación por cada 3 números (leer 2, escribir 1), 6 bytes. Intensidad 0,17: totalmente limitada por memoria.

@@lab infra/roofline.py

%ok Probado con PyTorch 2.16. La salida de abajo es de una CPU de 16 núcleos; en una gráfica, las cifras son cientos de veces mayores, pero la conclusión es la misma.

@@out roofline

Fíjate en la última línea: sumar mueve 12 GB/s pero solo hace 1 GFLOP/s, cientos de veces menos que la multiplicación. La suma está atada a la memoria.

!n Por eso un Transformer no es solo multiplicaciones: las normalizaciones, las activaciones y los softmax son pocas operaciones, pero pueden llevarse una parte grande del tiempo porque cada una lee y escribe tensores enteros.

### Fusionar: leer una vez, hacer mucho

Si haces `y = gelu(x * w + b)` con tres operaciones separadas, el tensor viaja a la HBM y vuelve tres veces. Un kernel **fusionado** lo lee una vez, hace las tres cosas en registros y escribe una vez.

- **torch.compile** analiza tu modelo y genera kernels fusionados automáticamente (con Triton en GPU). Suele dar entre un 10% y un 2x más de velocidad sin tocar el modelo. Es lo primero que conviene probar.
- **FlashAttention** (Dao y otros, 2022; versiones 2 y 3 en 2023 y 2024) es una fusión hecha a mano de toda la atención. Nunca escribe en HBM la matriz de puntuaciones de tamaño secuencia × secuencia: la procesa por bloques en memoria compartida. No ahorra operaciones; ahorra viajes a memoria, y con ello pasa de cuadrática a lineal en memoria. En PyTorch la usas con `F.scaled_dot_product_attention`.

### Formatos numéricos actuales

| Formato | Bytes | Dónde se usa |
|---|---|---|
| FP32 | 4 | Copia maestra de los pesos, acumuladores |
| TF32 | 4 (19 bits útiles) | Matmuls en FP32 acelerados en Ampere y posteriores |
| BF16 | 2 | El estándar para entrenar |
| FP8 (E4M3 y E5M2) | 1 | Entrenar e inferir en Hopper (H100) y posteriores. Necesita factores de escala |
| MXFP8 | 1 + escala | Blackwell: cada bloque de 32 valores comparte un factor de escala |
| NVFP4 | 0,5 + escala | Blackwell: bloques de 16 valores con escala en FP8; sobre todo para inferir |

Con **FP8**, cada tensor se multiplica por un factor de escala para que sus valores quepan en el poco rango del formato. Al principio se usaba un factor por tensor entero; los formatos *microscaling* (MX) usan uno por bloque pequeño, lo que tolera mejor los valores extremos. En la práctica se usan librerías que lo gestionan, como torchao o Transformer Engine, y se deja en BF16 lo más delicado (embeddings, normalizaciones, la última capa).

### MFU: cuánto aprovechas

$$ MFU = (6 · N · tokens por segundo) / pico de la GPU

Para un modelo de 8.000 millones de parámetros en una H100 (989 TFLOPS), un MFU del 40% significa procesar 0,4 × 989 × 10¹² / (6 × 8 × 10⁹) ≈ **8.200 tokens por segundo** por GPU. Entrenamientos grandes bien ajustados en BF16 suelen estar entre el 35% y el 55%.

La fórmula 6·N ignora la atención, que añade cálculo proporcional a la longitud de secuencia. Con secuencias largas, conviene sumarla para no infravalorar el MFU.

### Perfilar: dónde se va el tiempo

Antes de optimizar, mide.

@@lab infra/perfil.py

%ok Probado con PyTorch 2.16 en CPU. En GPU añade automáticamente los tiempos de los kernels.

@@out perfil

En este caso sorprende: el paso del **optimizador** se lleva más tiempo que las multiplicaciones. En CPU, AdamW recorre los parámetros uno a uno. En GPU se evita con `torch.optim.AdamW(..., fused=True)`, que hace todo en un solo kernel.

Las herramientas, de más general a más detallada:

1. **torch.profiler** con la traza en Perfetto: ves la línea de tiempo de CPU y GPU, y si la GPU se queda parada esperando.
2. **Nsight Systems** (`nsys profile python train.py`): la línea de tiempo de todo el sistema, incluidas las comunicaciones NCCL.
3. **Nsight Compute** (`ncu`): un kernel concreto al detalle, como su ocupación o si está limitado por memoria.

### Fallos típicos

- **Huecos en la GPU:** la CPU no lanza kernels lo bastante rápido (modelo pequeño, mucho Python). Soluciones: lotes más grandes, `torch.compile` o CUDA Graphs.
- **Sincronizaciones ocultas:** `loss.item()`, `print(tensor)` o `.cpu()` en cada paso obligan a la CPU a esperar a la GPU. Regístralos cada N pasos.
- **El cargador de datos no llega:** la GPU espera al `DataLoader`. Sube `num_workers`, usa `pin_memory=True` y datos ya tokenizados (capítulo [[i6]]).
- **Sin memoria por fragmentación:** hay memoria libre en total, pero en trozos. Prueba `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **Dimensiones raras:** los tensor cores rinden mejor con dimensiones múltiplos de 64 o 128. Un vocabulario de 50.257 tokens es más lento que uno de 50.304.

### Ejercicios

?? Una RTX 4090 tiene un punto de equilibrio de unas 164 operaciones por byte. ¿A partir de qué tamaño n una matmul n × n en BF16 está limitada por cálculo? || Intensidad = n/3 > 164, así que n > ~490. Por debajo de unos 512, la limita la memoria.
?? Un modelo de 1.000 millones de parámetros entrena a 20.000 tokens/s en una gráfica de 165 TFLOPS. ¿Qué MFU tiene? || 6 × 10⁹ × 20.000 = 1,2 × 10¹⁴; 1,2 × 10¹⁴ / 1,65 × 10¹⁴ ≈ 73%. Es sospechosamente alto: revisa si el pico es el correcto o si cuentas bien los tokens.
?? ¿Por qué FlashAttention es más rápida si hace las mismas operaciones? || Porque no escribe ni lee en HBM la matriz de puntuaciones: trabaja por bloques en memoria compartida. Ahorra tráfico de memoria, que es lo que limita a la atención.
?? Tu perfil muestra la GPU parada un 40% del tiempo entre kernels pequeños. ¿Qué pruebas primero? || Lotes más grandes y torch.compile para fusionar kernels. Si sigue, CUDA Graphs para reducir el coste de lanzarlos.

### Fuentes

- NVIDIA, *H100 Tensor Core GPU Datasheet* y *Hopper Architecture In-Depth*.
- Dao y otros, [FlashAttention](https://arxiv.org/abs/2205.14135) (2022) y [FlashAttention-2](https://arxiv.org/abs/2307.08691) (2023).
- Micikevicius y otros, [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433) (2022).
- Open Compute Project, *OCP Microscaling Formats (MX) Specification* (2023).
- [Documentación de torch.compile](https://docs.pytorch.org/docs/stable/torch.compiler.html) y de [torch.profiler](https://docs.pytorch.org/docs/stable/profiler.html).
=====EN=====
%f Reviewed in December 2026 · PyTorch 2.16 · Hardware figures taken from NVIDIA datasheets.

!! A GPU is a machine for doing the same operation on lots of data at once. You almost never run short of compute: you run short of memory or of bandwidth to bring the data in. Knowing which case you're in is the first step in optimizing.

### What's inside

An H100 SXM, the most widespread data-centre GPU in 2024–2025, has:

| Part | H100 SXM | What it's for |
|---|---|---|
| SMs (*streaming multiprocessors*) | 132 | The compute "factories"; each runs blocks of threads |
| Tensor cores | 4 per SM | Multiply small blocks of matrices; provide almost all the power |
| Registers and shared memory | up to 228 KB of shared memory per SM | The fastest; managed by the kernel programmer |
| L2 cache | 50 MB | Shared by all SMs |
| HBM3 | 80 GB at 3.35 TB/s | The "VRAM": large but slow compared with the above |
| Dense BF16 peak | 989 TFLOPS | Only with tensor cores and large matrices |

Consumer cards follow the same layout with less of everything. An RTX 4090 has 24 GB of GDDR6X at about 1,008 GB/s and about 165 TFLOPS in BF16 with FP32 accumulation.

**The execution model.** A GPU program is called a *kernel*. It is launched with thousands of threads grouped into blocks; each block is assigned to an SM, and inside the SM the threads run in groups of 32 called *warps*, which execute the same instruction at the same time. Every PyTorch operation (`a @ b`, `x + y`, `softmax`) launches one or more kernels.

### The roofline: compute or memory?

Every operation has an **arithmetic intensity**: how many operations it does per byte it reads from or writes to main memory.

$$ intensity = operations / bytes moved

And every GPU has a **ridge point**: its peak compute divided by its bandwidth. For the H100, 989 × 10¹² / 3.35 × 10¹² ≈ **295 operations per byte**.

- If your operation's intensity is **below** it, memory limits it: the GPU waits for data.
- If it is **above**, compute limits it: that's what you want.

@@html
<figure><svg viewBox="0 0 400 228" role="img" aria-label="Roofline chart: performance versus arithmetic intensity, with a memory-bound slope and a flat compute-bound roof">
<path d="M40 180H385M40 180V15" class="lm"/>
<path d="M40 170L200 50H380" class="ls" stroke-width="3"/>
<path d="M200 50V180" class="lp" stroke-dasharray="4 4"/>
<text x="200" y="196" text-anchor="middle" class="s">ridge point (~295 on H100)</text>
<text x="62" y="128" class="s" transform="rotate(-37 62 128)">memory-bound</text>
<text x="290" y="42" text-anchor="middle" class="s">compute-bound</text>
<circle cx="70" cy="148" r="5" class="pk"/><text x="78" y="162" class="s">add, softmax</text>
<circle cx="330" cy="50" r="5" class="pk"/><text x="330" y="72" text-anchor="middle" class="s">large matmul</text>
<text x="212" y="222" text-anchor="middle" class="s">arithmetic intensity (log scale) →</text>
<text x="14" y="100" class="s" transform="rotate(-90 14 100)">performance</text>
</svg><figcaption>Elementwise operations live on the slope; large matrix multiplications, on the roof.</figcaption></figure>
@@

The numbers for two typical cases, in BF16 (2 bytes per number):

- **Multiplying two n × n matrices:** 2n³ operations and 3n² numbers moved. Intensity = n/3. With n = 4,096 it is 1,365: compute-bound.
- **Adding two vectors:** 1 operation per 3 numbers (read 2, write 1), 6 bytes. Intensity 0.17: completely memory-bound.

@@lab infra/roofline.py

%ok Tested with PyTorch 2.16. The output below is from a 16-core CPU; on a graphics card the figures are hundreds of times larger, but the conclusion is the same.

@@out roofline

Look at the last line: adding moves 12 GB/s but only does 1 GFLOP/s, hundreds of times less than the multiplication. Addition is tied to memory.

!n That's why a Transformer isn't just multiplications: normalizations, activations and softmaxes are few operations, but they can take a large share of the time because each one reads and writes whole tensors.

### Fusing: read once, do a lot

If you compute `y = gelu(x * w + b)` with three separate operations, the tensor travels to HBM and back three times. A **fused** kernel reads it once, does all three things in registers and writes once.

- **torch.compile** analyses your model and generates fused kernels automatically (with Triton on GPU). It usually gives between 10% and 2x more speed without touching the model. It's the first thing worth trying.
- **FlashAttention** (Dao et al., 2022; versions 2 and 3 in 2023 and 2024) is a hand-written fusion of the whole attention. It never writes the sequence × sequence score matrix to HBM: it processes it in blocks in shared memory. It saves no operations; it saves trips to memory, and with that it goes from quadratic to linear in memory. In PyTorch you use it through `F.scaled_dot_product_attention`.

### Current number formats

| Format | Bytes | Where it's used |
|---|---|---|
| FP32 | 4 | Master copy of the weights, accumulators |
| TF32 | 4 (19 useful bits) | Accelerated FP32 matmuls on Ampere and later |
| BF16 | 2 | The standard for training |
| FP8 (E4M3 and E5M2) | 1 | Training and inference on Hopper (H100) and later. Needs scaling factors |
| MXFP8 | 1 + scale | Blackwell: every block of 32 values shares a scaling factor |
| NVFP4 | 0.5 + scale | Blackwell: blocks of 16 values with an FP8 scale; mainly for inference |

With **FP8**, each tensor is multiplied by a scaling factor so its values fit into the format's narrow range. At first one factor per whole tensor was used; *microscaling* (MX) formats use one per small block, which copes better with outliers. In practice you use libraries that handle it, such as torchao or Transformer Engine, and keep the most delicate parts in BF16 (embeddings, normalizations, the last layer).

### MFU: how much you use

$$ MFU = (6 · N · tokens per second) / GPU peak

For an 8-billion-parameter model on an H100 (989 TFLOPS), an MFU of 40% means processing 0.4 × 989 × 10¹² / (6 × 8 × 10⁹) ≈ **8,200 tokens per second** per GPU. Well-tuned large training runs in BF16 are usually between 35% and 55%.

The 6·N formula ignores attention, which adds compute proportional to sequence length. With long sequences, add it so you don't underestimate MFU.

### Profiling: where the time goes

Before optimizing, measure.

@@lab infra/perfil.py

%ok Tested with PyTorch 2.16 on CPU. On a GPU it automatically adds the kernel times.

@@out perfil

The surprise here: the **optimizer** step takes longer than the multiplications. On CPU, AdamW walks through the parameters one by one. On a GPU this is avoided with `torch.optim.AdamW(..., fused=True)`, which does everything in a single kernel.

The tools, from most general to most detailed:

1. **torch.profiler** with the trace in Perfetto: you see the CPU and GPU timeline, and whether the GPU sits idle waiting.
2. **Nsight Systems** (`nsys profile python train.py`): the timeline of the whole system, including NCCL communication.
3. **Nsight Compute** (`ncu`): a single kernel in detail, such as its occupancy or whether it is memory-bound.

### Typical failures

- **Gaps on the GPU:** the CPU doesn't launch kernels fast enough (small model, lots of Python). Fixes: bigger batches, `torch.compile` or CUDA Graphs.
- **Hidden synchronizations:** `loss.item()`, `print(tensor)` or `.cpu()` on every step force the CPU to wait for the GPU. Log them every N steps.
- **The data loader can't keep up:** the GPU waits for the `DataLoader`. Raise `num_workers`, use `pin_memory=True` and pre-tokenized data (chapter [[i6]]).
- **Out of memory due to fragmentation:** there is enough free memory in total, but in pieces. Try `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **Odd dimensions:** tensor cores perform best with dimensions that are multiples of 64 or 128. A 50,257-token vocabulary is slower than a 50,304-token one.

### Exercises

?? An RTX 4090 has a ridge point of about 164 operations per byte. From what size n is an n × n BF16 matmul compute-bound? || Intensity = n/3 > 164, so n > ~490. Below about 512, memory limits it.
?? A 1-billion-parameter model trains at 20,000 tokens/s on a 165-TFLOPS card. What is its MFU? || 6 × 10⁹ × 20,000 = 1.2 × 10¹⁴; 1.2 × 10¹⁴ / 1.65 × 10¹⁴ ≈ 73%. Suspiciously high: check whether the peak is right or whether you are counting tokens correctly.
?? Why is FlashAttention faster if it does the same operations? || Because it doesn't write or read the score matrix in HBM: it works in blocks in shared memory. It saves memory traffic, which is what limits attention.
?? Your profile shows the GPU idle 40% of the time between small kernels. What do you try first? || Bigger batches and torch.compile to fuse kernels. If that's not enough, CUDA Graphs to reduce launch overhead.

### Sources

- NVIDIA, *H100 Tensor Core GPU Datasheet* and *Hopper Architecture In-Depth*.
- Dao et al., [FlashAttention](https://arxiv.org/abs/2205.14135) (2022) and [FlashAttention-2](https://arxiv.org/abs/2307.08691) (2023).
- Micikevicius et al., [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433) (2022).
- Open Compute Project, *OCP Microscaling Formats (MX) Specification* (2023).
- [torch.compile documentation](https://docs.pytorch.org/docs/stable/torch.compiler.html) and [torch.profiler documentation](https://docs.pytorch.org/docs/stable/profiler.html).
