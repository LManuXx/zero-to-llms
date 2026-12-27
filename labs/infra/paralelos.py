# El mismo MLP repartido de tres formas: DDP, FSDP2 y paralelismo de tensor | The same MLP split three ways: DDP, FSDP2 and tensor parallelism
# Ejecutar: torchrun --nproc_per_node=4 paralelos.py | Run: torchrun --nproc_per_node=4 paralelos.py
import copy, torch, torch.nn as nn, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.fsdp import fully_shard
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module

dist.init_process_group("gloo")  # con GPUs: "nccl" y device_type="cuda" | with GPUs: "nccl" and device_type="cuda"
r, n = dist.get_rank(), dist.get_world_size()
torch.manual_seed(0)
base = nn.Sequential(nn.Linear(512, 2048, bias=False), nn.GELU(), nn.Linear(2048, 512, bias=False))
x = torch.randn(8, 512)  # la misma entrada en todos | the same input everywhere
referencia = base(x).sum().item()

def locales(m):  # números que guarda este proceso | numbers this process stores
    return sum(p.to_local().numel() if hasattr(p, "to_local") else p.numel() for p in m.parameters())

ddp = DDP(copy.deepcopy(base))
fsdp = copy.deepcopy(base); [fully_shard(c) for c in fsdp if isinstance(c, nn.Linear)]; fully_shard(fsdp)
mesh = init_device_mesh("cpu", (n,))
tp = parallelize_module(copy.deepcopy(base), mesh, {"0": ColwiseParallel(), "2": RowwiseParallel()})

for nombre, m in (("DDP", ddp), ("FSDP2", fsdp), ("TP", tp)):
    salida = m(x).sum().item()
    if r == 0:
        print("%-5s params/rank = %8d  output ok = %s" % (nombre, locales(m), abs(salida - referencia) < 1e-3))
if r == 0:
    print("total params      = %8d" % sum(p.numel() for p in base.parameters()))
dist.destroy_process_group()
