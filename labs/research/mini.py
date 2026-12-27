# Un GPT de caracteres configurable, para hacer experimentos de investigación en CPU | A configurable character GPT, for running research experiments on CPU
import math, os, time, torch, torch.nn as nn, torch.nn.functional as F

AQUI = os.path.dirname(os.path.abspath(__file__))
_txt = open(os.path.join(AQUI, "..", "quijote.txt"), encoding="utf-8").read()
_txt = _txt.split("*** START")[1].split("*** END")[0]  # sin la licencia de Gutenberg | without the Gutenberg licence
LETRAS = sorted(set(_txt)); V = len(LETRAS)
NUM = {c: i for i, c in enumerate(LETRAS)}
DATOS = torch.tensor([NUM[c] for c in _txt])
_n = int(0.95 * len(DATOS)); ENTRENO, VALID = DATOS[:_n], DATOS[_n:]

BASE = dict(D=64, L=3, H=4, T=64, B=32, pasos=500, lr=3e-3, wd=0.1, opt="adamw", sched="wsd",
            warmup=50, semilla=0, norm="pre", mlp="gelu", pos="learned", qknorm=False, clip=1.0)

def rope(x):  # posiciones rotatorias | rotary positions
    B, H, T, d = x.shape
    f = 1.0 / (10000 ** (torch.arange(0, d, 2) / d))
    a = torch.arange(T)[:, None] * f[None]
    c, s = a.cos(), a.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)

class Bloque(nn.Module):
    def __init__(s, c):
        super().__init__(); s.c = c; D = c["D"]
        s.n1, s.n2 = nn.RMSNorm(D), nn.RMSNorm(D)
        s.qkv, s.o = nn.Linear(D, 3 * D, bias=False), nn.Linear(D, D, bias=False)
        if c["qknorm"]: s.nq, s.nk = nn.RMSNorm(D // c["H"]), nn.RMSNorm(D // c["H"])
        if c["mlp"] == "swiglu":  # mismo número de parámetros que GELU con 4·D | same parameter count as GELU with 4·D
            h = int(8 * D / 3); s.w1, s.w3, s.w2 = nn.Linear(D, h, bias=False), nn.Linear(D, h, bias=False), nn.Linear(h, D, bias=False)
        else:
            s.w1, s.w2 = nn.Linear(D, 4 * D, bias=False), nn.Linear(4 * D, D, bias=False)
    def atencion(s, x):
        B, T, D = x.shape; H = s.c["H"]
        q, k, v = s.qkv(x).view(B, T, 3, H, D // H).permute(2, 0, 3, 1, 4)
        if s.c["qknorm"]: q, k = s.nq(q), s.nk(k)
        if s.c["pos"] == "rope": q, k = rope(q), rope(k)
        return s.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D))
    def mlp(s, x):
        return s.w2(F.silu(s.w1(x)) * s.w3(x)) if s.c["mlp"] == "swiglu" else s.w2(F.gelu(s.w1(x)))
    def forward(s, x):
        if s.c["norm"] == "post":  # el Transformer original | the original Transformer
            x = s.n1(x + s.atencion(x)); return s.n2(x + s.mlp(x))
        x = x + s.atencion(s.n1(x)); return x + s.mlp(s.n2(x))

class GPT(nn.Module):
    def __init__(s, c):
        super().__init__(); s.c = c
        s.tok = nn.Embedding(V, c["D"])
        if c["pos"] == "learned": s.pos = nn.Embedding(c["T"], c["D"])
        s.bloques = nn.ModuleList(Bloque(c) for _ in range(c["L"]))
        s.fin = nn.RMSNorm(c["D"]); s.cabeza = nn.Linear(c["D"], V, bias=False)
    def forward(s, x):
        h = s.tok(x)
        if s.c["pos"] == "learned": h = h + s.pos(torch.arange(x.shape[1]))
        for b in s.bloques: h = b(h)
        return s.cabeza(s.fin(h))

def lote(d, B, T, g):
    i = torch.randint(len(d) - T - 1, (B,), generator=g)
    return torch.stack([d[j:j + T] for j in i]), torch.stack([d[j + 1:j + T + 1] for j in i])

class Muon(torch.optim.Optimizer):
    # Muon (Jordan y otros, 2024): momento + ortogonalizar la actualización con Newton-Schulz | Muon (Jordan et al., 2024): momentum + orthogonalize the update with Newton-Schulz
    def __init__(s, params, lr=3e-3, momentum=0.95, weight_decay=0.0, pasos_ns=5):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay, pasos_ns=pasos_ns))
    @staticmethod
    def ortogonalizar(G, pasos):
        a, b, c = 3.4445, -4.7750, 2.0315  # coeficientes del polinomio de Newton-Schulz | Newton-Schulz polynomial coefficients
        X = G / (G.norm() + 1e-7); alto = X.shape[0] > X.shape[1]
        if alto: X = X.T
        for _ in range(pasos):
            A = X @ X.T; X = a * X + (b * A + c * A @ A) @ X
        return X.T if alto else X
    @torch.no_grad()
    def step(s):
        for g in s.param_groups:
            for p in g["params"]:
                if p.grad is None: continue
                buf = s.state[p].setdefault("m", torch.zeros_like(p))
                buf.mul_(g["momentum"]).add_(p.grad)
                u = s.ortogonalizar(p.grad + g["momentum"] * buf, g["pasos_ns"])  # Nesterov
                u *= 0.2 * max(p.shape) ** 0.5  # mismo tamaño de paso que AdamW (Moonshot, 2025) | same step size as AdamW (Moonshot, 2025)
                p.mul_(1 - g["lr"] * g["weight_decay"]).add_(u, alpha=-g["lr"])

def optimizador(m, c):
    if c["opt"] == "muon":  # Muon para matrices ocultas, AdamW para el resto | Muon for hidden matrices, AdamW for the rest
        mats = [p for n, p in m.named_parameters() if p.ndim == 2 and "bloques" in n]
        resto = [p for n, p in m.named_parameters() if not (p.ndim == 2 and "bloques" in n)]
        return [Muon(mats, lr=c["lr"], weight_decay=c["wd"]),
                torch.optim.AdamW(resto, lr=c.get("lr_adam", 3e-3), weight_decay=c["wd"])]
    if c["opt"] == "sgd":
        return [torch.optim.SGD(m.parameters(), lr=c["lr"], momentum=0.9, weight_decay=c["wd"])]
    return [torch.optim.AdamW(m.parameters(), lr=c["lr"], weight_decay=c["wd"], betas=(0.9, 0.95))]

def factor_lr(paso, c):
    if paso < c["warmup"]: return (paso + 1) / c["warmup"]
    if c["sched"] == "const": return 1.0
    if c["sched"] == "cos": return 0.5 * (1 + math.cos(math.pi * (paso - c["warmup"]) / (c["pasos"] - c["warmup"])))
    return 1.0 if paso < 0.8 * c["pasos"] else (c["pasos"] - paso) / (0.2 * c["pasos"])  # WSD

@torch.no_grad()
def evaluar(m, c, lotes=20):  # siempre los mismos lotes de validación | always the same validation batches
    m.eval(); g = torch.Generator().manual_seed(1234); t = 0.0
    for _ in range(lotes):
        x, y = lote(VALID, 64, c["T"], g); t += F.cross_entropy(m(x).view(-1, V), y.view(-1)).item()
    m.train(); return t / lotes

def entrenar(**cambios):
    c = dict(BASE, **cambios)
    torch.manual_seed(c["semilla"]); g = torch.Generator().manual_seed(c["semilla"])
    m = GPT(c); opts = optimizador(m, c)
    bases = [[gr["lr"] for gr in o.param_groups] for o in opts]
    N = sum(p.numel() for n, p in m.named_parameters() if "tok" not in n and "pos" not in n)  # sin embeddings | non-embedding
    curva, t0 = [], time.time()
    for paso in range(c["pasos"]):
        for o, b in zip(opts, bases):
            for gr, lr in zip(o.param_groups, b): gr["lr"] = lr * factor_lr(paso, c)
        x, y = lote(ENTRENO, c["B"], c["T"], g)
        loss = F.cross_entropy(m(x).view(-1, V), y.view(-1))
        for o in opts: o.zero_grad()
        loss.backward()
        if c["clip"]: torch.nn.utils.clip_grad_norm_(m.parameters(), c["clip"])
        for o in opts: o.step()
        if not math.isfinite(loss.item()): return dict(c, val=float("nan"), N=N, curva=curva)
        if c.get("curva") and (paso + 1) % c["curva"] == 0: curva.append((paso + 1, evaluar(m, c, 5)))
    tokens = c["pasos"] * c["B"] * c["T"]
    return dict(c, val=evaluar(m, c), N=N, tokens=tokens, flops=6 * N * tokens, segundos=time.time() - t0, curva=curva, modelo=m)

def en_paralelo(lista, procesos=8):  # varias ejecuciones a la vez, 2 hilos cada una | several runs at once, 2 threads each
    import multiprocessing as mp
    with mp.get_context("fork").Pool(procesos, initializer=torch.set_num_threads, initargs=(2,)) as p:
        return [{k: v for k, v in r.items() if k != "modelo"} for r in p.starmap(_uno, [(c,) for c in lista])]
def _uno(c):
    r = entrenar(**c); r.pop("modelo"); return r
