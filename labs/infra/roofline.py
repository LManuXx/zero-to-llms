# Roofline: ¿una operación está limitada por cálculo o por memoria? | Roofline: is an operation limited by compute or by memory?
import time, torch

def intensidad_matmul(n, bytes_por_num=2):
    # C = A·B con matrices n×n: 2n³ operaciones; leer A y B y escribir C: 3n² números | C = A·B with n×n matrices: 2n³ ops; read A and B, write C: 3n² numbers
    return 2 * n**3 / (3 * n**2 * bytes_por_num)

# Picos de catálogo (denso, sin dispersión) | Datasheet peaks (dense, no sparsity)
GPUS = {"H100 SXM": (989e12, 3.35e12), "RTX 4090": (165e12, 1.008e12)}  # (BF16 FLOP/s, bytes/s)
for nombre, (flops, bw) in GPUS.items():
    print("%-9s ridge = %4.0f FLOP/byte" % (nombre, flops / bw))
for n in (256, 1024, 4096):
    print("matmul n=%-5d intensity = %5.0f FLOP/byte" % (n, intensidad_matmul(n)))
print("elementwise add: intensity = %.2f FLOP/byte" % (1 / (3 * 2)))  # 1 suma, leer 2 y escribir 1 | 1 add, read 2 and write 1

# Medirlo en tu máquina | Measure it on your machine
dev = "cuda" if torch.cuda.is_available() else "cpu"
dt = torch.bfloat16 if dev == "cuda" else torch.float32
def medir(f, reps=10):
    f(); torch.cuda.synchronize() if dev == "cuda" else None
    t = time.perf_counter()
    for _ in range(reps): f()
    torch.cuda.synchronize() if dev == "cuda" else None
    return (time.perf_counter() - t) / reps
for n in (256, 1024, 2048):
    a = torch.randn(n, n, device=dev, dtype=dt); b = torch.randn_like(a)
    s = medir(lambda: a @ b)
    print("%s n=%-5d %.1f GFLOP/s" % (dev, n, 2 * n**3 / s / 1e9))
x = torch.randn(32_000_000, device=dev, dtype=dt); y = torch.randn_like(x)
s = medir(lambda: x + y)
print("%s add: %.1f GB/s moved, %.1f GFLOP/s" % (dev, 3 * x.numel() * x.element_size() / s / 1e9, x.numel() / s / 1e9))
