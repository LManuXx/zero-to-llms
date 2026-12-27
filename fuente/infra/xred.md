%f Revisado en diciembre de 2026 · PyTorch 2.16 · NCCL y nccl-tests como referencia.

!! Entrenar en muchas GPUs es, sobre todo, mover datos entre ellas. Hay que saber qué red las une, cuánto cuesta cada operación colectiva y cómo esconder la comunicación detrás del cálculo.

### Tres niveles de red

| Nivel | Tecnología típica | Ancho de banda por GPU (orden de magnitud) |
|---|---|---|
| Dentro del servidor | NVLink + NVSwitch | H100: 900 GB/s; Blackwell: 1,8 TB/s |
| Entre servidores | InfiniBand o Ethernet con RDMA (RoCE) | 400 Gb/s = 50 GB/s por puerto, normalmente uno por GPU |
| Hacia el almacenamiento | Ethernet o InfiniBand aparte | Depende del sistema |

Entre el primer nivel y el segundo hay casi **20 veces** de diferencia. Por eso la regla de oro es: lo que más habla, dentro del servidor; lo que menos, entre servidores.

**NVLink y NVSwitch.** Las 8 GPUs de un servidor HGX H100 se conectan todas con todas a través de conmutadores NVSwitch. Los sistemas GB200/GB300 NVL72 llevan esa idea a un rack entero: 72 GPUs en el mismo dominio NVLink. Esto cambia qué paralelismos son viables, porque el paralelismo de tensor o de expertos puede abarcar más GPUs (capítulo [[xpar]]).

**Entre servidores.** Cada GPU suele tener su propia tarjeta de red de 400 Gb/s (InfiniBand NDR o Ethernet equivalente), con **GPUDirect RDMA**: la tarjeta lee y escribe directamente en la memoria de la GPU, sin pasar por la CPU. En topologías **rail-optimized**, la GPU 0 de cada servidor se conecta al mismo conmutador (el «raíl» 0), la GPU 1 al raíl 1, y así sucesivamente, para que las comunicaciones entre GPUs del mismo índice den el menor número de saltos.

### Las operaciones colectivas

| Operación | Qué hace | Dónde aparece |
|---|---|---|
| **all-reduce** | Todos suman sus tensores y todos reciben la suma | Gradientes en paralelismo de datos (DDP) |
| **reduce-scatter** | Se suma y cada uno recibe solo un trozo de la suma | Gradientes en FSDP/ZeRO |
| **all-gather** | Cada uno aporta un trozo y todos reciben el tensor entero | Pesos en FSDP/ZeRO-3, paralelismo de secuencia |
| **all-to-all** | Cada uno envía un trozo distinto a cada uno de los demás | Enrutar tokens a expertos en MoE |
| **broadcast** | Uno envía y todos reciben | Repartir pesos iniciales |

Un all-reduce es exactamente un reduce-scatter seguido de un all-gather. Así lo implementa el algoritmo en anillo.

### Cuánto cuestan

El modelo más útil es el **alfa-beta**: enviar un mensaje de S bytes cuesta

$$ t ≈ α + S / β

donde α es la latencia fija (microsegundos) y β el ancho de banda. Con mensajes pequeños manda α; con mensajes grandes, β.

Con el algoritmo en anillo entre N GPUs, cada GPU envía:

| Operación | Bytes enviados por GPU |
|---|---|
| all-reduce | 2 · (N − 1) / N · S |
| reduce-scatter o all-gather | (N − 1) / N · S |

Con N grande, un all-reduce envía casi **el doble** del tamaño del tensor, haya 8 o 8.000 GPUs. Lo que crece con N es la latencia: el anillo tiene 2·(N − 1) pasos. Por eso, con miles de GPUs, NCCL usa también **árboles** (menos pasos) y, si el hardware lo permite, **reducción dentro de la red** (NVLink SHARP en NVSwitch, SHARP en InfiniBand), donde los conmutadores suman por el camino.

!e Gradientes de un modelo de 8.000 millones en BF16: 16 GB. Un all-reduce en anillo envía unos 32 GB por GPU. A 50 GB/s entre servidores, son 0,64 s por paso. Si el paso de cálculo dura 2 s y no se solapa nada, pierdes un 24% del tiempo. Por eso hay que solapar.

### Medir como nccl-tests

La herramienta estándar es **nccl-tests** (`all_reduce_perf`, `all_gather_perf`…). Da dos números:

- **algbw** (ancho de banda del algoritmo): tamaño / tiempo.
- **busbw** (ancho de banda del bus): algbw × un factor que depende de la operación: 2·(N − 1)/N para all-reduce, (N − 1)/N para all-gather y reduce-scatter. Se puede comparar directamente con el ancho de banda del hardware, sin importar N.

Este laboratorio reproduce esa medida con PyTorch. Con GPUs usa NCCL; sin ellas, Gloo por CPU:

@@lab infra/colectivas.py

%ok Probado con 4 procesos en CPU (Gloo) en una sola máquina. En un servidor de 8 H100 con NCCL, el busbw de un all-reduce grande ronda los cientos de GB/s.

@@out colectivas

La última línea comprueba que la suma sale bien (0 + 1 + 2 + 3 = 6). Con Gloo por CPU el ancho de banda es de unos pocos GB/s, cientos de veces menos que NVLink: por eso nadie entrena modelos grandes por CPU.

### Solapar comunicación y cálculo

- **DDP** agrupa los gradientes en «cubos» (25 MB por defecto) y lanza el all-reduce de cada cubo en cuanto está listo, mientras el *backward* sigue con las capas anteriores.
- **FSDP** pide por adelantado (*prefetch*) los pesos de la siguiente capa mientras calcula la actual.
- **Paralelismo de tensor** puede solapar las comunicaciones de una capa con las multiplicaciones de otra (*async TP*).

En la traza de Nsight Systems, lo ideal es ver las comunicaciones NCCL en paralelo con los kernels de cálculo, no en huecos donde la GPU espera.

### Diagnosticar

- `NCCL_DEBUG=INFO`: muestra qué red, qué algoritmo y qué protocolo ha elegido NCCL. Lo primero que hay que mirar si va lento: a veces usa TCP por la red equivocada en vez de InfiniBand.
- **Cuelgues:** si un proceso no llega a una colectiva, los demás esperan hasta el *timeout*. PyTorch puede guardar un registro de las últimas colectivas de cada proceso (el *flight recorder* de NCCL) para ver quién se quedó atrás.
- **Una GPU o un enlace lentos** frenan a todos: en un anillo, el más lento marca el ritmo. Mide el busbw por servidor antes de lanzar un trabajo grande.

### Ejercicios

?? 16 GPUs hacen un all-reduce de 4 GB en anillo. ¿Cuántos bytes envía cada GPU? || 2 × 15/16 × 4 GB = 7,5 GB.
?? nccl-tests mide algbw = 200 GB/s en un all-reduce entre 8 GPUs. ¿Cuál es el busbw? || 200 × 2 × 7/8 = 350 GB/s.
?? ¿Por qué el paralelismo de tensor se suele limitar a las GPUs de un mismo servidor, o de un mismo dominio NVLink? || Porque comunica en cada capa, varias veces por paso, y necesita el ancho de banda de NVLink. Entre servidores, la red es mucho más lenta.
?? Con mensajes de 8 KB, el ancho de banda medido es bajísimo. ¿Por qué? || Porque manda la latencia α: el tiempo fijo por mensaje es mucho mayor que el de transmitir 8 KB. Conviene juntar mensajes pequeños en uno grande.

### Fuentes

- [NCCL](https://github.com/NVIDIA/nccl) y [nccl-tests](https://github.com/NVIDIA/nccl-tests), con la explicación de algbw y busbw en su documentación.
- [PyTorch distributed](https://docs.pytorch.org/docs/stable/distributed.html) y el tutorial de DDP.
- Thakur, Rabenseifner y Gropp, *Optimization of Collective Communication Operations in MPICH* (2005): el análisis clásico de anillos y árboles.
- [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) (Hugging Face): comunicación y paralelismo con medidas reales.
=====EN=====
%f Reviewed in December 2026 · PyTorch 2.16 · NCCL and nccl-tests as the reference.

!! Training on many GPUs is, above all, moving data between them. You need to know what network connects them, how much each collective operation costs and how to hide communication behind computation.

### Three levels of network

| Level | Typical technology | Bandwidth per GPU (order of magnitude) |
|---|---|---|
| Inside the server | NVLink + NVSwitch | H100: 900 GB/s; Blackwell: 1.8 TB/s |
| Between servers | InfiniBand or Ethernet with RDMA (RoCE) | 400 Gb/s = 50 GB/s per port, usually one per GPU |
| To storage | Separate Ethernet or InfiniBand | Depends on the system |

Between the first and second levels there is almost a **20x** difference. Hence the golden rule: whatever talks most stays inside the server; whatever talks least goes between servers.

**NVLink and NVSwitch.** The 8 GPUs of an HGX H100 server are all connected to each other through NVSwitch chips. GB200/GB300 NVL72 systems take that idea to a whole rack: 72 GPUs in the same NVLink domain. This changes which parallelisms are viable, because tensor or expert parallelism can span more GPUs (chapter [[xpar]]).

**Between servers.** Each GPU usually has its own 400 Gb/s network card (InfiniBand NDR or equivalent Ethernet), with **GPUDirect RDMA**: the card reads and writes directly into GPU memory without going through the CPU. In **rail-optimized** topologies, GPU 0 of every server connects to the same switch ("rail" 0), GPU 1 to rail 1, and so on, so that communication between GPUs with the same index takes the fewest hops.

### Collective operations

| Operation | What it does | Where it shows up |
|---|---|---|
| **all-reduce** | Everyone sums their tensors and everyone receives the sum | Gradients in data parallelism (DDP) |
| **reduce-scatter** | It sums, and each one receives only a slice of the sum | Gradients in FSDP/ZeRO |
| **all-gather** | Each one contributes a slice and everyone receives the whole tensor | Weights in FSDP/ZeRO-3, sequence parallelism |
| **all-to-all** | Each one sends a different slice to each of the others | Routing tokens to experts in MoE |
| **broadcast** | One sends and everyone receives | Distributing initial weights |

An all-reduce is exactly a reduce-scatter followed by an all-gather. That is how the ring algorithm implements it.

### What they cost

The most useful model is **alpha-beta**: sending a message of S bytes costs

$$ t ≈ α + S / β

where α is the fixed latency (microseconds) and β the bandwidth. For small messages α dominates; for large ones, β.

With the ring algorithm across N GPUs, each GPU sends:

| Operation | Bytes sent per GPU |
|---|---|
| all-reduce | 2 · (N − 1) / N · S |
| reduce-scatter or all-gather | (N − 1) / N · S |

With large N, an all-reduce sends almost **twice** the tensor size, whether there are 8 or 8,000 GPUs. What grows with N is latency: the ring has 2·(N − 1) steps. That's why, with thousands of GPUs, NCCL also uses **trees** (fewer steps) and, where the hardware allows, **in-network reduction** (NVLink SHARP on NVSwitch, SHARP on InfiniBand), where the switches add along the way.

!e Gradients of an 8-billion-parameter model in BF16: 16 GB. A ring all-reduce sends about 32 GB per GPU. At 50 GB/s between servers, that's 0.64 s per step. If the compute step takes 2 s and nothing overlaps, you lose 24% of the time. That's why you overlap.

### Measuring like nccl-tests

The standard tool is **nccl-tests** (`all_reduce_perf`, `all_gather_perf`…). It gives two numbers:

- **algbw** (algorithm bandwidth): size / time.
- **busbw** (bus bandwidth): algbw × a factor that depends on the operation: 2·(N − 1)/N for all-reduce, (N − 1)/N for all-gather and reduce-scatter. It can be compared directly with the hardware bandwidth, regardless of N.

This lab reproduces that measurement with PyTorch. With GPUs it uses NCCL; without them, Gloo on CPU:

@@lab infra/colectivas.py

%ok Tested with 4 processes on CPU (Gloo) on a single machine. On an 8×H100 server with NCCL, the busbw of a large all-reduce is in the hundreds of GB/s.

@@out colectivas

The last line checks that the sum is right (0 + 1 + 2 + 3 = 6). With Gloo on CPU the bandwidth is a few GB/s, hundreds of times less than NVLink: that's why nobody trains large models on CPU.

### Overlapping communication and computation

- **DDP** groups gradients into "buckets" (25 MB by default) and launches each bucket's all-reduce as soon as it is ready, while the backward pass carries on with earlier layers.
- **FSDP** fetches the next layer's weights ahead of time (*prefetch*) while computing the current one.
- **Tensor parallelism** can overlap one layer's communication with another's multiplications (*async TP*).

In the Nsight Systems trace, ideally you see the NCCL communication running in parallel with the compute kernels, not in gaps where the GPU waits.

### Diagnosing

- `NCCL_DEBUG=INFO`: shows which network, algorithm and protocol NCCL has chosen. The first thing to check if it's slow: sometimes it uses TCP over the wrong network instead of InfiniBand.
- **Hangs:** if one process doesn't reach a collective, the others wait until the *timeout*. PyTorch can keep a log of each process's latest collectives (the NCCL *flight recorder*) to see who fell behind.
- **A slow GPU or link** holds everyone back: in a ring, the slowest sets the pace. Measure busbw per server before launching a big job.

### Exercises

?? 16 GPUs do a 4 GB ring all-reduce. How many bytes does each GPU send? || 2 × 15/16 × 4 GB = 7.5 GB.
?? nccl-tests measures algbw = 200 GB/s for an all-reduce across 8 GPUs. What is the busbw? || 200 × 2 × 7/8 = 350 GB/s.
?? Why is tensor parallelism usually limited to the GPUs in one server, or one NVLink domain? || Because it communicates in every layer, several times per step, and needs NVLink bandwidth. Between servers, the network is much slower.
?? With 8 KB messages, the measured bandwidth is extremely low. Why? || Because latency α dominates: the fixed per-message time is much greater than the time to transmit 8 KB. It pays to merge small messages into a big one.

### Sources

- [NCCL](https://github.com/NVIDIA/nccl) and [nccl-tests](https://github.com/NVIDIA/nccl-tests), with the explanation of algbw and busbw in their documentation.
- [PyTorch distributed](https://docs.pytorch.org/docs/stable/distributed.html) and the DDP tutorial.
- Thakur, Rabenseifner and Gropp, *Optimization of Collective Communication Operations in MPICH* (2005): the classic analysis of rings and trees.
- [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) (Hugging Face): communication and parallelism with real measurements.
