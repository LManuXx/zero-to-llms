# Medir all-reduce y all-gather como hace nccl-tests | Measure all-reduce and all-gather the way nccl-tests does
# Ejecutar: torchrun --nproc_per_node=4 colectivas.py | Run: torchrun --nproc_per_node=4 colectivas.py
import time, torch, torch.distributed as dist
backend = "nccl" if torch.cuda.is_available() else "gloo"
dist.init_process_group(backend)
r, n = dist.get_rank(), dist.get_world_size()
dev = torch.device("cuda", r % torch.cuda.device_count()) if backend == "nccl" else torch.device("cpu")

def medir(f, reps=5):
    f(); dist.barrier()
    t = time.perf_counter()
    for _ in range(reps): f()
    dist.barrier()
    return (time.perf_counter() - t) / reps

for mb in (1, 16, 64):
    x = torch.ones(mb * 2**20 // 4, device=dev)  # mb MiB de float32 | mb MiB of float32
    s = medir(lambda: dist.all_reduce(x))
    alg = x.numel() * 4 / s / 1e9
    bus = alg * 2 * (n - 1) / n  # factor de bus del all-reduce | all-reduce bus factor
    trozo = torch.ones(x.numel() // n, device=dev); salida = torch.empty(x.numel(), device=dev)
    s2 = medir(lambda: dist.all_gather_into_tensor(salida, trozo))
    alg2 = salida.numel() * 4 / s2 / 1e9
    if r == 0:
        print("%3d MiB  all_reduce algbw %5.2f busbw %5.2f GB/s | all_gather algbw %5.2f busbw %5.2f GB/s"
              % (mb, alg, bus, alg2, alg2 * (n - 1) / n))
x = torch.full((4,), float(r)); dist.all_reduce(x)
if r == 0: print("check: sum of ranks =", x[0].item(), "expected", sum(range(n)))
dist.destroy_process_group()
