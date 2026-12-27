%f Revisado en diciembre de 2026 · PyTorch 2.16 (torch.distributed.checkpoint).

!! Un entrenamiento lee datos sin parar y guarda checkpoints enormes de vez en cuando. Si el almacenamiento no da abasto, las GPUs esperan. Y si un checkpoint se corrompe o no se puede reanudar exactamente, pierdes días de trabajo.

### Tres tipos de almacenamiento

| Tipo | Ejemplos | Bueno para | Cuidado con |
|---|---|---|---|
| NVMe local en cada nodo | Discos del servidor | Caché de datos, checkpoints temporales | Se pierde si el nodo muere; no lo ven los demás |
| Sistema de ficheros paralelo | Lustre, GPFS (IBM Storage Scale), WEKA, VAST | Checkpoints compartidos, datos | Muchos ficheros pequeños lo saturan |
| Almacenamiento de objetos | S3, GCS, MinIO | Datos y checkpoints a largo plazo; barato | Mayor latencia; se lee por HTTP, no como un disco |

Lo habitual: los datos y los checkpoints definitivos en almacenamiento de objetos o en el sistema paralelo, y una copia de trabajo en NVMe local.

### Cargar datos sin que las GPUs esperen

Un modelo de 8.000 millones a 8.000 tokens por segundo por GPU (capítulo [[xgpu]]), en 1.024 GPUs, consume unos 8 millones de tokens por segundo. A 2 bytes por token ya tokenizado, son 16 MB/s: poco. El problema no es el volumen, sino:

- **Tokenizar al vuelo:** cuesta CPU y puede no llegar. Tokeniza antes y guarda en ficheros binarios (capítulo [[i6]]).
- **Millones de ficheros pequeños:** el sistema de metadatos del sistema de ficheros se convierte en el cuello de botella. Agrupa en ficheros grandes (*shards*) de cientos de MB.
- **Orden reproducible:** al reanudar, el cargador debe seguir exactamente donde lo dejó, sin repetir ni saltarse datos. Guarda su estado en el checkpoint: qué shard, qué posición, qué semilla.

Herramientas: `np.memmap` sobre ficheros de tokens, como en el capítulo [[i6]]; formatos de *streaming* como MosaicML Streaming o WebDataset para leer de almacenamiento de objetos; y el `StatefulDataLoader` de torchdata para guardar el estado del cargador.

### Qué hay en un checkpoint

Para reanudar exactamente no basta con los pesos:

| Parte | Bytes por parámetro (típico) |
|---|---|
| Pesos en BF16 | 2 |
| Copia maestra en FP32 | 4 |
| Momentos de Adam (m y v) en FP32 | 8 |
| **Total** | **14** |

Más el paso actual, el estado del programador de learning rate, las semillas de los generadores aleatorios y el estado del cargador de datos. Para un modelo de 8.000 millones son unos **112 GB**; para 70.000 millones, casi 1 TB.

### Checkpoints distribuidos

Con FSDP o TP, ningún proceso tiene el modelo entero. Juntarlo todo en un proceso para guardarlo es lento y puede no caber en su memoria. **torch.distributed.checkpoint** (DCP) hace que cada proceso escriba su trozo en paralelo, más un fichero de metadatos que describe cómo encajan.

La ventaja clave es el **cambio de reparto** (*resharding*): un checkpoint guardado con 512 GPUs se puede cargar con 256 o con 1.024. DCP lee de cada fichero los trozos que el nuevo reparto necesita.

@@lab infra/checkpoint.py

%ok Probado con PyTorch 2.16 en CPU: guardado con 4 procesos y cargado con 2.

@@out checkpoint

La huella del modelo cargado con 2 procesos es idéntica a la del guardado con 4, y el optimizador recuerda que iba por el paso 3.

Tres buenas prácticas que incluye el laboratorio:

1. **Escribir en un directorio temporal y renombrar al final.** El renombrado es atómico: si el trabajo muere a mitad de escritura, no queda un checkpoint a medias con el nombre bueno.
2. **Un manifiesto con sumas SHA-256** de cada fichero, para detectar corrupción antes de cargar.
3. **Comprobar que se puede reanudar.** Un checkpoint que nunca has cargado no es un checkpoint. Prueba a reanudar desde él en las primeras horas del entrenamiento, no el día que lo necesites.

### Guardar sin parar

Escribir 1 TB a 10 GB/s lleva 100 s, con todas las GPUs paradas. Dos técnicas:

- **Guardado asíncrono** (`dcp.async_save`): se copia el estado a la memoria de la CPU (unos segundos) y se escribe al disco en segundo plano mientras el entrenamiento sigue.
- **Por niveles:** checkpoints frecuentes en NVMe local o en la memoria de otro nodo, y menos frecuentes en el almacenamiento compartido.

### ¿Cada cuánto guardar?

Guardar a menudo cuesta tiempo; guardar poco hace que cada fallo te haga repetir más trabajo. La aproximación de Young (1974) da el intervalo óptimo:

$$ intervalo ≈ √(2 · C · M)

con C el tiempo que cuesta guardar y M el tiempo medio entre fallos del trabajo entero (capítulo [[xfal]]).

@@lab infra/intervalo.py

%ok Probado con Python 3.12.

@@out intervalo

Con fallos cada 3 horas y 60 s por guardado, conviene guardar cada 19 minutos, y aun así se pierde un 10,5% del tiempo. Si guardar costara 10 minutos, se perdería un tercio. Por eso compensa tanto el guardado asíncrono: baja C, y con ello el intervalo y el desperdicio. A esta cifra aún hay que sumar el tiempo de reiniciar el trabajo tras cada fallo.

### Fallos típicos

- **Reanudar y que la pérdida salte:** casi siempre falta algo en el checkpoint (el estado del optimizador, el del programador de LR) o el cargador repite datos.
- **Llenar el disco:** guarda los últimos N checkpoints y algunos hitos; borra el resto automáticamente.
- **Un checkpoint que solo se puede leer con el mismo reparto:** usa DCP o guarda también una versión consolidada para evaluación y publicación (por ejemplo en safetensors).
- **Nadie probó a cargar:** descubrir el error el día que hay que reanudar.

### Ejercicios

?? ¿Cuánto ocupa el checkpoint completo de un modelo de 3.000 millones con AdamW en precisión mixta? || 3 × 10⁹ × 14 bytes ≈ 42 GB, más el estado del cargador y de los generadores aleatorios, que ocupa muy poco.
?? Con fallos cada 12 horas y guardado de 30 s, ¿cada cuánto conviene guardar? || √(2 × 30 × 43.200) ≈ 1.610 s, unos 27 minutos.
?? Reanudas un entrenamiento y la pérdida sube de golpe y luego vuelve a bajar. ¿Qué sospechas? || Que no se ha restaurado el estado del optimizador (Adam empieza con momentos a cero) o el del programador de learning rate (vuelve al calentamiento o a un LR alto).

### Fuentes

- [torch.distributed.checkpoint](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html), con guardado asíncrono y cambio de reparto.
- Young, *A first order approximation to the optimum checkpoint interval* (Communications of the ACM, 1974).
- [torchdata StatefulDataLoader](https://docs.pytorch.org/data/), [MosaicML Streaming](https://github.com/mosaicml/streaming) y [WebDataset](https://github.com/webdataset/webdataset).
- [safetensors](https://github.com/huggingface/safetensors).
=====EN=====
%f Reviewed in December 2026 · PyTorch 2.16 (torch.distributed.checkpoint).

!! A training run reads data non-stop and saves huge checkpoints every so often. If storage can't keep up, the GPUs wait. And if a checkpoint gets corrupted or can't be resumed exactly, you lose days of work.

### Three kinds of storage

| Kind | Examples | Good for | Watch out for |
|---|---|---|---|
| Local NVMe on each node | The server's disks | Data cache, temporary checkpoints | Lost if the node dies; the others can't see it |
| Parallel file system | Lustre, GPFS (IBM Storage Scale), WEKA, VAST | Shared checkpoints, data | Lots of small files overwhelm it |
| Object storage | S3, GCS, MinIO | Long-term data and checkpoints; cheap | Higher latency; read over HTTP, not like a disk |

The usual setup: data and final checkpoints in object storage or the parallel system, and a working copy on local NVMe.

### Loading data without the GPUs waiting

An 8-billion-parameter model at 8,000 tokens per second per GPU (chapter [[xgpu]]), on 1,024 GPUs, consumes about 8 million tokens per second. At 2 bytes per pre-tokenized token, that's 16 MB/s: not much. The problem isn't the volume, but:

- **Tokenizing on the fly:** it costs CPU and may not keep up. Tokenize beforehand and store in binary files (chapter [[i6]]).
- **Millions of small files:** the file system's metadata service becomes the bottleneck. Group them into large files (*shards*) of hundreds of MB.
- **Reproducible order:** on resuming, the loader must carry on exactly where it left off, without repeating or skipping data. Save its state in the checkpoint: which shard, which position, which seed.

Tools: `np.memmap` over token files, as in chapter [[i6]]; *streaming* formats such as MosaicML Streaming or WebDataset to read from object storage; and torchdata's `StatefulDataLoader` to save the loader's state.

### What's in a checkpoint

To resume exactly, the weights are not enough:

| Part | Bytes per parameter (typical) |
|---|---|
| Weights in BF16 | 2 |
| FP32 master copy | 4 |
| Adam moments (m and v) in FP32 | 8 |
| **Total** | **14** |

Plus the current step, the learning-rate scheduler state, the random generators' seeds and the data loader's state. For an 8-billion-parameter model that's about **112 GB**; for 70 billion, almost 1 TB.

### Distributed checkpoints

With FSDP or TP, no process has the whole model. Gathering it all in one process to save it is slow and may not fit in its memory. **torch.distributed.checkpoint** (DCP) has each process write its shard in parallel, plus a metadata file describing how they fit together.

The key advantage is **resharding**: a checkpoint saved with 512 GPUs can be loaded with 256 or with 1,024. DCP reads from each file the pieces the new split needs.

@@lab infra/checkpoint.py

%ok Tested with PyTorch 2.16 on CPU: saved with 4 processes and loaded with 2.

@@out checkpoint

The fingerprint of the model loaded with 2 processes is identical to the one saved with 4, and the optimizer remembers it was at step 3.

Three good practices the lab includes:

1. **Write to a temporary directory and rename at the end.** Renaming is atomic: if the job dies halfway through writing, no half-written checkpoint is left under the real name.
2. **A manifest with SHA-256 checksums** of every file, to detect corruption before loading.
3. **Check that you can resume.** A checkpoint you've never loaded isn't a checkpoint. Try resuming from it in the first hours of training, not on the day you need it.

### Saving without stopping

Writing 1 TB at 10 GB/s takes 100 s, with all the GPUs idle. Two techniques:

- **Asynchronous saving** (`dcp.async_save`): the state is copied to CPU memory (a few seconds) and written to disk in the background while training continues.
- **Tiered:** frequent checkpoints on local NVMe or in another node's memory, and less frequent ones in shared storage.

### How often to save?

Saving often costs time; saving rarely means each failure makes you redo more work. Young's approximation (1974) gives the optimal interval:

$$ interval ≈ √(2 · C · M)

with C the time it takes to save and M the mean time between failures of the whole job (chapter [[xfal]]).

@@lab infra/intervalo.py

%ok Tested with Python 3.12.

@@out intervalo

With failures every 3 hours and 60 s per save, it's best to save every 19 minutes, and even so 10.5% of the time is lost. If saving took 10 minutes, a third would be lost. That's why asynchronous saving pays off so much: it lowers C, and with it the interval and the waste. On top of this figure you still have to add the time to restart the job after each failure.

### Typical failures

- **Resuming and the loss jumps:** almost always something is missing from the checkpoint (the optimizer state, the LR scheduler state) or the loader repeats data.
- **Filling the disk:** keep the last N checkpoints and a few milestones; delete the rest automatically.
- **A checkpoint that can only be read with the same split:** use DCP, or also save a consolidated version for evaluation and release (for example in safetensors).
- **Nobody tried loading:** finding the bug on the day you have to resume.

### Exercises

?? How much does the full checkpoint of a 3-billion-parameter model with AdamW in mixed precision take? || 3 × 10⁹ × 14 bytes ≈ 42 GB, plus the loader and random-generator state, which take very little.
?? With failures every 12 hours and 30 s saves, how often should you save? || √(2 × 30 × 43,200) ≈ 1,610 s, about 27 minutes.
?? You resume a training run and the loss jumps up and then comes back down. What do you suspect? || That the optimizer state wasn't restored (Adam starts with zero moments) or the learning-rate scheduler's (it goes back to warm-up or to a high LR).

### Sources

- [torch.distributed.checkpoint](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html), with asynchronous saving and resharding.
- Young, *A first order approximation to the optimum checkpoint interval* (Communications of the ACM, 1974).
- [torchdata StatefulDataLoader](https://docs.pytorch.org/data/), [MosaicML Streaming](https://github.com/mosaicml/streaming) and [WebDataset](https://github.com/webdataset/webdataset).
- [safetensors](https://github.com/huggingface/safetensors).
