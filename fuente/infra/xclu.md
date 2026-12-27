%f Revisado en diciembre de 2026 · PyTorch 2.16 (torchrun) · Slurm y Kubernetes como gestores de referencia.

!! Un clúster es un montón de servidores con GPUs, una red rápida y un sistema que decide quién usa qué. Tu trabajo es pedir los recursos, arrancar un proceso por GPU que se encuentren entre sí y vigilar que todo esté sano antes y durante el entrenamiento.

### Las piezas

- **Nodos de cálculo:** servidores con 8 GPUs (o bandejas de un rack NVL72), su red de cálculo (capítulo [[xred]]) y discos locales NVMe.
- **Nodos de acceso:** donde entras por SSH, editas y lanzas trabajos. No se entrena en ellos.
- **Almacenamiento compartido:** un sistema de ficheros paralelo o almacenamiento de objetos para datos y checkpoints (capítulo [[xalm]]).
- **Gestor de trabajos:** Slurm en la mayoría de centros de supercomputación y laboratorios; Kubernetes en muchas nubes y empresas.

### Slurm

Pides recursos con un script y Slurm te los da cuando estén libres.

@@lab infra/entrenar.sbatch

%no No probado en un clúster real: este equipo no tiene Slurm. La sintaxis de bash está comprobada, y las opciones y variables son las de la documentación de Slurm.

Lo esencial:

| Orden | Para qué |
|---|---|
| `sbatch script.sbatch` | Enviar un trabajo a la cola |
| `squeue --me` | Ver tus trabajos y su estado |
| `scancel ID` | Cancelar |
| `sinfo` | Ver particiones y nodos libres |
| `srun --pty bash` | Sesión interactiva en un nodo de cálculo, para depurar |
| `sacct -j ID` | Historial: cuánto duró, cómo terminó |

- `--exclusive`: no compartir el nodo. Al entrenar con todas las GPUs, compartir CPU o red con otro trabajo crea ruido.
- `--requeue`: si un nodo falla, Slurm puede volver a poner el trabajo en la cola. Tu código debe saber reanudar desde el último checkpoint (`--resume-from latest`).
- `--time`: muchos clústeres limitan los trabajos a 24–72 horas. Un entrenamiento largo es una cadena de trabajos que se reanudan.

### torchrun y el encuentro

`torchrun` lanza un proceso por GPU y les pone las variables que necesitan: `RANK` (posición global), `LOCAL_RANK` (qué GPU del nodo), `WORLD_SIZE` (cuántos hay). El **rendezvous** (`--rdzv_backend=c10d`) es el punto de encuentro: un nodo escucha en un puerto y los demás se presentan.

Puedes practicarlo en tu ordenador, simulando dos nodos con dos procesos cada uno:

@@lab infra/hola_dist.py

```bash
for nodo in 0 1; do
  torchrun --nnodes=2 --nproc_per_node=2 --node_rank=$nodo \
    --rdzv_backend=c10d --rdzv_endpoint=127.0.0.1:29500 --rdzv_id=prueba hola_dist.py &
done; wait
```

%ok Probado con PyTorch 2.16 en CPU (Gloo), dos «nodos» en la misma máquina.

@@out hola_dist

Los cuatro procesos se han encontrado, y la suma de un 1 de cada uno da 4. Este es el primer programa que conviene lanzar en un clúster nuevo, antes de entrenar nada.

### Kubernetes

En Kubernetes cada proceso (o cada nodo) es un *pod*. Para entrenar en varios nodos hace falta que todos los pods arranquen a la vez (*gang scheduling*), algo que Kubernetes no hace por defecto. Se usa una capa encima:

- **Kueue:** colas y cuotas por equipo, y admite trabajos solo cuando caben enteros.
- **JobSet** o el **Kubeflow Trainer:** describen un trabajo de varios pods con su configuración de PyTorch.
- El **GPU Operator** de NVIDIA instala drivers, el plugin de dispositivos y la monitorización (DCGM) en los nodos.

La idea es la misma que en Slurm: pedir N nodos enteros, arrancar torchrun en cada uno y apuntar todos al mismo punto de encuentro.

### Contenedores

El mismo contenedor en tu portátil y en el clúster evita el «en mi máquina funciona». El capítulo [[i3]] explica cómo construirlo. En clústeres de HPC es habitual **Apptainer** (antes Singularity) o **Enroot + Pyxis** con Slurm, porque no necesitan permisos de administrador. Fija versiones de CUDA, NCCL, PyTorch y del driver, y anótalas en cada experimento.

### Comprobar antes de entrenar

Un nodo defectuoso puede frenar a cientos de GPUs o colgar el trabajo. Antes de un trabajo grande:

1. **GPUs:** `nvidia-smi` muestra todas, sin errores ECC pendientes. `dcgmi diag -r 2` (o `-r 3`, más largo) pasa las pruebas de diagnóstico de NVIDIA.
2. **Red:** `ibstat` muestra los puertos activos a la velocidad esperada. nccl-tests entre pares de nodos da el busbw esperado.
3. **Rendimiento:** un paso de entrenamiento corto en cada nodo da los mismos tokens por segundo. Un nodo un 10% más lento es sospechoso.
4. **El programa de prueba** (`hola_dist.py`) termina en todos los nodos.

Durante el entrenamiento, registra por nodo la temperatura, el reloj de las GPUs, los errores ECC y XID (los códigos de error del driver de NVIDIA) y los contadores de la red. Las GPUs que bajan su reloj por calor (*throttling*) son una causa clásica de lentitud que no da ningún error.

### Fallos típicos

- **El trabajo se cuelga al arrancar:** un nodo no llega al encuentro, o un cortafuegos bloquea el puerto. Prueba primero con 2 nodos.
- **NCCL elige la red equivocada:** fija la interfaz con `NCCL_SOCKET_IFNAME` y mira el registro con `NCCL_DEBUG=INFO`.
- **Rendimiento distinto según qué nodos te toquen:** hay nodos lentos o enlaces degradados. Mantén una lista de nodos excluidos (`--exclude` en Slurm).
- **Se acaba el tiempo del trabajo a mitad de un checkpoint:** guarda con margen antes del límite. Slurm puede enviar una señal antes de terminar (`--signal`).

### Ejercicios

?? Tienes 4 nodos de 8 GPUs. ¿Qué valores toman WORLD_SIZE y LOCAL_RANK, y qué RANK tiene la GPU 3 del nodo 2 (contando desde 0)? || WORLD_SIZE = 32; LOCAL_RANK va de 0 a 7; RANK = 2 × 8 + 3 = 19.
?? Tu trabajo de 64 nodos es un 15% más lento hoy que ayer, con el mismo código. ¿Por dónde empiezas? || Por los tokens por segundo de cada nodo: buscar uno lento (calor, reloj bajo, enlace degradado). Luego, nccl-tests por pares de nodos.
?? ¿Por qué Kubernetes necesita gang scheduling para entrenar en varios nodos? || Porque los procesos se esperan entre sí en el encuentro: si solo arrancan algunos pods, ocupan GPUs sin poder hacer nada, y pueden bloquear a otros trabajos.

### Fuentes

- [Documentación de Slurm](https://slurm.schedmd.com/documentation.html) (`sbatch`, `srun`).
- [torchrun (Elastic Launch)](https://docs.pytorch.org/docs/stable/elastic/run.html).
- [Kueue](https://kueue.sigs.k8s.io/), [JobSet](https://github.com/kubernetes-sigs/jobset) y [Kubeflow Trainer](https://github.com/kubeflow/trainer).
- NVIDIA, [DCGM Diagnostics](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html) y la lista de [errores XID](https://docs.nvidia.com/deploy/xid-errors/).
- [Apptainer](https://apptainer.org/docs/user/latest/).
=====EN=====
%f Reviewed in December 2026 · PyTorch 2.16 (torchrun) · Slurm and Kubernetes as the reference schedulers.

!! A cluster is a bunch of servers with GPUs, a fast network and a system that decides who uses what. Your job is to request the resources, start one process per GPU so that they find each other, and check that everything is healthy before and during training.

### The pieces

- **Compute nodes:** servers with 8 GPUs (or trays in an NVL72 rack), their compute network (chapter [[xred]]) and local NVMe disks.
- **Login nodes:** where you SSH in, edit and submit jobs. You don't train on them.
- **Shared storage:** a parallel file system or object storage for data and checkpoints (chapter [[xalm]]).
- **Job scheduler:** Slurm in most supercomputing centres and labs; Kubernetes in many clouds and companies.

### Slurm

You request resources with a script and Slurm gives them to you when they're free.

@@lab infra/entrenar.sbatch

%no Not tested on a real cluster: this machine has no Slurm. The bash syntax has been checked, and the options and variables are those in the Slurm documentation.

The essentials:

| Command | What for |
|---|---|
| `sbatch script.sbatch` | Submit a job to the queue |
| `squeue --me` | See your jobs and their state |
| `scancel ID` | Cancel |
| `sinfo` | See partitions and free nodes |
| `srun --pty bash` | Interactive session on a compute node, for debugging |
| `sacct -j ID` | History: how long it ran, how it ended |

- `--exclusive`: don't share the node. When training on all the GPUs, sharing CPU or network with another job creates noise.
- `--requeue`: if a node fails, Slurm can put the job back in the queue. Your code must know how to resume from the latest checkpoint (`--resume-from latest`).
- `--time`: many clusters limit jobs to 24–72 hours. A long training run is a chain of jobs that resume one another.

### torchrun and the rendezvous

`torchrun` launches one process per GPU and sets the variables they need: `RANK` (global position), `LOCAL_RANK` (which GPU of the node), `WORLD_SIZE` (how many there are). The **rendezvous** (`--rdzv_backend=c10d`) is the meeting point: one node listens on a port and the others check in.

You can practise it on your computer, simulating two nodes with two processes each:

@@lab infra/hola_dist.py

```bash
for nodo in 0 1; do
  torchrun --nnodes=2 --nproc_per_node=2 --node_rank=$nodo \
    --rdzv_backend=c10d --rdzv_endpoint=127.0.0.1:29500 --rdzv_id=prueba hola_dist.py &
done; wait
```

%ok Tested with PyTorch 2.16 on CPU (Gloo), two "nodes" on the same machine.

@@out hola_dist

The four processes have found each other, and adding up a 1 from each gives 4. This is the first program worth running on a new cluster, before training anything.

### Kubernetes

In Kubernetes each process (or each node) is a *pod*. Training on several nodes needs all the pods to start together (*gang scheduling*), which Kubernetes doesn't do by default. A layer on top is used:

- **Kueue:** queues and quotas per team, and admits jobs only when they fit whole.
- **JobSet** or the **Kubeflow Trainer:** describe a multi-pod job with its PyTorch configuration.
- NVIDIA's **GPU Operator** installs drivers, the device plugin and monitoring (DCGM) on the nodes.

The idea is the same as with Slurm: request N whole nodes, start torchrun on each and point them all at the same rendezvous.

### Containers

The same container on your laptop and on the cluster avoids "it works on my machine". Chapter [[i3]] explains how to build it. On HPC clusters, **Apptainer** (formerly Singularity) or **Enroot + Pyxis** with Slurm are common, because they don't need administrator rights. Pin the versions of CUDA, NCCL, PyTorch and the driver, and record them with every experiment.

### Checking before training

One faulty node can slow down hundreds of GPUs or hang the job. Before a big job:

1. **GPUs:** `nvidia-smi` shows all of them, with no pending ECC errors. `dcgmi diag -r 2` (or `-r 3`, longer) passes NVIDIA's diagnostic tests.
2. **Network:** `ibstat` shows the ports active at the expected speed. nccl-tests between pairs of nodes gives the expected busbw.
3. **Performance:** a short training step on each node gives the same tokens per second. A node 10% slower is suspect.
4. **The test program** (`hola_dist.py`) completes on every node.

During training, log per node the temperature, GPU clocks, ECC and XID errors (the NVIDIA driver's error codes) and network counters. GPUs that lower their clocks because of heat (*throttling*) are a classic cause of slowness that raises no error.

### Typical failures

- **The job hangs at start-up:** a node doesn't reach the rendezvous, or a firewall blocks the port. Try with 2 nodes first.
- **NCCL picks the wrong network:** pin the interface with `NCCL_SOCKET_IFNAME` and look at the log with `NCCL_DEBUG=INFO`.
- **Performance varies depending on which nodes you get:** there are slow nodes or degraded links. Keep a list of excluded nodes (`--exclude` in Slurm).
- **The job's time runs out in the middle of a checkpoint:** save with a margin before the limit. Slurm can send a signal before ending (`--signal`).

### Exercises

?? You have 4 nodes of 8 GPUs. What values do WORLD_SIZE and LOCAL_RANK take, and what RANK does GPU 3 of node 2 have (counting from 0)? || WORLD_SIZE = 32; LOCAL_RANK goes from 0 to 7; RANK = 2 × 8 + 3 = 19.
?? Your 64-node job is 15% slower today than yesterday, with the same code. Where do you start? || With the tokens per second of each node: look for a slow one (heat, low clock, degraded link). Then nccl-tests between pairs of nodes.
?? Why does Kubernetes need gang scheduling to train on several nodes? || Because the processes wait for each other at the rendezvous: if only some pods start, they hold GPUs without being able to do anything, and can block other jobs.

### Sources

- [Slurm documentation](https://slurm.schedmd.com/documentation.html) (`sbatch`, `srun`).
- [torchrun (Elastic Launch)](https://docs.pytorch.org/docs/stable/elastic/run.html).
- [Kueue](https://kueue.sigs.k8s.io/), [JobSet](https://github.com/kubernetes-sigs/jobset) and [Kubeflow Trainer](https://github.com/kubeflow/trainer).
- NVIDIA, [DCGM Diagnostics](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html) and the list of [XID errors](https://docs.nvidia.com/deploy/xid-errors/).
- [Apptainer](https://apptainer.org/docs/user/latest/).
