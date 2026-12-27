# Un GPT diminuto que aprende a escribir como el Quijote (CPU, unos minutos) | A tiny GPT that learns to write like Don Quixote (CPU, a few minutes)
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
texto = open("quijote.txt", encoding="utf-8").read()
letras = sorted(set(texto)); V = len(letras)
num = {c: i for i, c in enumerate(letras)}
datos = torch.tensor([num[c] for c in texto])
n = int(0.95 * len(datos)); entreno, valid = datos[:n], datos[n:]  # 5% para validar | 5% held out for validation
T, D, H, CAPAS = 128, 128, 4, 4  # contexto, anchura, cabezas, bloques | context, width, heads, blocks

def lote(d, B=32):
    i = torch.randint(len(d) - T - 1, (B,))
    return torch.stack([d[j:j + T] for j in i]), torch.stack([d[j + 1:j + T + 1] for j in i])

class Bloque(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.n2 = nn.RMSNorm(D), nn.RMSNorm(D)
        self.qkv, self.o = nn.Linear(D, 3 * D, bias=False), nn.Linear(D, D, bias=False)
        self.mlp = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))
    def forward(self, x):
        B, t, _ = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, t, 3, H, D // H).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(y.transpose(1, 2).reshape(B, t, D))  # autopista residual | residual highway
        return x + self.mlp(self.n2(x))

class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V, D), nn.Embedding(T, D)
        self.bloques = nn.Sequential(*[Bloque() for _ in range(CAPAS)])
        self.fin = nn.RMSNorm(D); self.cabeza = nn.Linear(D, V, bias=False)
    def forward(self, x):
        h = self.tok(x) + self.pos(torch.arange(x.shape[1]))
        return self.cabeza(self.fin(self.bloques(h)))

m = GPT()
print("params=%.2fM" % (sum(p.numel() for p in m.parameters()) / 1e6))
opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.1)
PASOS = 1500
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 100) * (1 if s < 0.8 * PASOS else (PASOS - s) / (0.2 * PASOS)))  # WSD

@torch.no_grad()
def val():
    m.eval(); x, y = lote(valid, 128); l = F.cross_entropy(m(x).view(-1, V), y.view(-1)); m.train(); return l.item()

for paso in range(PASOS + 1):
    x, y = lote(entreno)
    loss = F.cross_entropy(m(x).view(-1, V), y.view(-1))
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)  # recortar picos | clip spikes
    opt.step(); sched.step()
    if paso % 300 == 0:
        print("step %4d  train %.3f  val %.3f" % (paso, loss.item(), val()))

torch.save(m.state_dict(), "minigpt.pt")  # para el lab de temperatura | for the temperature lab
m.eval(); x = torch.tensor([[num[c] for c in "En un lugar"]])
with torch.no_grad():
    for _ in range(150):
        p = F.softmax(m(x[:, -T:])[0, -1] / 0.8, -1)  # temperatura 0,8 | temperature 0.8
        x = torch.cat([x, torch.multinomial(p, 1)[None]], 1)
print("".join(letras[i] for i in x[0].tolist()))
