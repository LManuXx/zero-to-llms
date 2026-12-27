# LoRA desde cero: adaptar una capa congelada entrenando dos matrices pequeñas | LoRA from scratch: adapt a frozen layer by training two small matrices
import torch, torch.nn as nn
torch.manual_seed(0)
d, r, alpha = 512, 8, 16

class LoRA(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base = base.requires_grad_(False)  # pesos originales congelados | original weights frozen
        self.A = nn.Parameter(torch.randn(r, base.in_features) / r)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))  # B=0: al principio no cambia nada | B=0: nothing changes at first
        self.escala = alpha / r
    def forward(self, x):
        return self.base(x) + self.escala * (x @ self.A.T @ self.B.T)

base = nn.Linear(d, d, bias=False)
# La "tarea nueva": la capa ideal difiere de la original en un cambio de rango 4 | The "new task": the ideal layer differs from the original by a rank-4 change
cambio = torch.randn(d, 4) @ torch.randn(4, d) / d
objetivo = lambda x: base(x) + x @ cambio.T

capa = LoRA(base, r, alpha)
entrenables = sum(p.numel() for p in capa.parameters() if p.requires_grad)
print("total=%d  trainable=%d  (%.2f%%)" % (d * d + entrenables, entrenables, 100 * entrenables / (d * d)))

opt = torch.optim.AdamW([capa.A, capa.B], lr=1e-2)
for paso in range(801):
    x = torch.randn(256, d)
    loss = ((capa(x) - objetivo(x)) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if paso % 200 == 0:
        print("step %3d  loss %.6f" % (paso, loss.item()))

# Fusionar: W' = W + escala·B·A, y la capa vuelve a costar lo mismo | Merge: W' = W + scale·B·A, and the layer costs the same again
with torch.no_grad():
    fusionada = nn.Linear(d, d, bias=False); fusionada.weight.copy_(base.weight + capa.escala * capa.B @ capa.A)
    x = torch.randn(4, d); print("max diff after merge: %.1e" % (fusionada(x) - capa(x)).abs().max().item())
