# Perfilar un paso de entrenamiento con torch.profiler | Profile a training step with torch.profiler
import torch, torch.nn as nn
from torch.profiler import profile, ProfilerActivity
dev = "cuda" if torch.cuda.is_available() else "cpu"
m = nn.Sequential(nn.Linear(1024, 4096), nn.GELU(), nn.Linear(4096, 1024)).to(dev)
opt = torch.optim.AdamW(m.parameters())
x = torch.randn(64, 1024, device=dev)
act = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if dev == "cuda" else [])
with profile(activities=act, record_shapes=True) as prof:
    for _ in range(5):
        loss = m(x).pow(2).mean(); loss.backward(); opt.step(); opt.zero_grad()
orden = "cuda_time_total" if dev == "cuda" else "cpu_time_total"
print(prof.key_averages().table(sort_by=orden, row_limit=6, max_name_column_width=28))
prof.export_chrome_trace("traza.json")  # ábrela en https://ui.perfetto.dev | open it at https://ui.perfetto.dev
