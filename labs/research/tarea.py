# Tarea de juguete para post-entrenar: escribir palabras al revés | Toy task for post-training: writing words backwards
import random, re, torch, torch.nn.functional as F
from mini import _txt, NUM, LETRAS, V

palabras = sorted({w for w in re.findall(r"[a-zñáéíóú]+", _txt.lower()) if 3 <= len(w) <= 6 and all(c in NUM for c in w)})
random.Random(0).shuffle(palabras)
PRUEBA, ENTRENO = palabras[:300], palabras[300:]  # palabras que nunca ve al entrenar | words never seen in training

def ejemplo(w): return "P: %s\nR: " % w, w[::-1] + "\n"
def codificar(s): return [NUM[c] for c in s]

def lote_sft(ws, T=24, enmascarar=True):
    x, y = [], []
    for w in ws:
        p, r = ejemplo(w); ids = codificar(p + r); n = len(ids)
        ids = ids + [NUM["\n"]] * (T + 1 - n)
        obj = ids[1:T + 1]
        for i in range(T):
            if i >= n - 1: obj[i] = -100                            # relleno: sin pérdida | padding: no loss
            if enmascarar and i < len(p) - 1: obj[i] = -100         # la pregunta: sin pérdida | the prompt: no loss
        x.append(ids[:T]); y.append(obj)
    return torch.tensor(x), torch.tensor(y)

@torch.no_grad()
def generar(m, ws, temperatura=0.0, n=1, maximo=10):
    salidas = []
    for w in ws:
        p, _ = ejemplo(w)
        x = torch.tensor([codificar(p)] * n)
        for _ in range(maximo):
            logits = m(x)[:, -1]
            sig = logits.argmax(-1, keepdim=True) if temperatura == 0 else torch.multinomial(F.softmax(logits / temperatura, -1), 1)
            x = torch.cat([x, sig], 1)
        for fila in x[:, len(p):].tolist():
            s = "".join(LETRAS[i] for i in fila); salidas.append((w, s.split("\n")[0], fila))
    return salidas

def precision(m, ws=PRUEBA):
    return sum(r == w[::-1] for w, r, _ in generar(m, ws)) / len(ws)
