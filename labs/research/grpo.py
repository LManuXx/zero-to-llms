# GRPO con recompensa verificable, desde el modelo de sft.py | GRPO with a verifiable reward, starting from the sft.py model
import random, torch, torch.nn.functional as F
torch.set_num_threads(8)
from mini import GPT, BASE, NUM
from tarea import ENTRENO, PRUEBA, ejemplo, codificar, generar, precision

torch.manual_seed(0); random.seed(0)
m = GPT(dict(BASE, D=96, pos="rope", mlp="swiglu")); m.load_state_dict(torch.load("sft_300.pt"))
opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.0)
G, PREGUNTAS = 8, 16  # 8 respuestas por pregunta, 16 preguntas por paso | 8 answers per question, 16 questions per step

def pass_at(m, k=8, ws=PRUEBA[:100]):
    s = generar(m, ws, temperatura=1.0, n=k)
    return sum(any(r == w[::-1] for w2, r, _ in s[i * k:(i + 1) * k]) for i, w in enumerate(ws)) / len(ws)

print("step   0  greedy accuracy %.1f%%  pass@8 %.1f%%" % (100 * precision(m), 100 * pass_at(m)))
for paso in range(1, 201):
    perdidas, recompensas = [], []
    for w in random.sample(ENTRENO, PREGUNTAS):
        muestras = generar(m, [w], temperatura=1.0, n=G)              # generar G respuestas | generate G answers
        r = torch.tensor([float(s == w[::-1]) for _, s, _ in muestras])  # recompensa: 1 si es exacta | reward: 1 if exact
        recompensas.append(r.mean().item())
        if r.std() == 0: continue                                     # todas iguales: no hay señal | all equal: no signal
        A = (r - r.mean()) / (r.std() + 1e-6)                         # ventaja relativa al grupo | advantage relative to the group
        p = codificar(ejemplo(w)[0])
        for a, (_, s, fila) in zip(A, muestras):
            fin = fila.index(NUM["\n"]) + 1 if NUM["\n"] in fila else len(fila)
            x = torch.tensor([p + fila[:fin]])
            logp = F.log_softmax(m(x[:, :-1])[0, len(p) - 1:], -1)
            lp = logp.gather(1, x[0, len(p):, None]).sum()
            perdidas.append(-a * lp / fin)
    if perdidas:
        opt.zero_grad(); torch.stack(perdidas).mean().backward(); opt.step()
    if paso % 50 == 0:
        print("step %3d  mean train reward %.2f  greedy accuracy %.1f%%  pass@8 %.1f%%" % (paso, sum(recompensas) / len(recompensas), 100 * precision(m), 100 * pass_at(m)))
