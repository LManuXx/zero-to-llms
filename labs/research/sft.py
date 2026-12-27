# Ajuste supervisado (SFT) de un modelo preentrenado: con y sin enmascarar la pregunta | Supervised fine-tuning (SFT) of a pretrained model: with and without masking the prompt
import copy, random, torch, torch.nn.functional as F
torch.set_num_threads(8)
from mini import entrenar, V, GPT, BASE
MODERNO = dict(D=96, pos="rope", mlp="swiglu")  # RoPE ayuda mucho en esta tarea | RoPE helps a lot on this task
from tarea import ENTRENO, PRUEBA, lote_sft, precision

base = entrenar(pasos=1000, **MODERNO)["modelo"]  # 1. preentrenar con el Quijote | 1. pretrain on the Quijote
print("pretrained, accuracy before SFT: %.1f%%" % (100 * precision(base)))

def sft(m, pasos=300, enmascarar=True, lr=1e-3, semilla=0):
    m = copy.deepcopy(m); random.seed(semilla); torch.manual_seed(semilla)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0)
    for paso in range(pasos):
        x, y = lote_sft(random.sample(ENTRENO, 64), enmascarar=enmascarar)
        loss = F.cross_entropy(m(x).view(-1, V), y.view(-1), ignore_index=-100)
        opt.zero_grad(); loss.backward(); opt.step()
    return m

for pasos, enm in ((100, True), (300, True), (300, False), (1000, True)):
    m = sft(base, pasos, enm)
    if (pasos, enm) == (300, True): torch.save(m.state_dict(), "sft_300.pt")  # punto de partida del capítulo de RL | starting point for the RL chapter
    print("SFT %4d steps, %-16s accuracy on unseen words %.1f%%" % (pasos, "masked prompt," if enm else "loss on everything,", 100 * precision(m)))
desde_cero = sft(GPT(dict(BASE, **MODERNO)), 300, True)
print("SFT 300 steps from a random model (no pretraining): %.1f%%" % (100 * precision(desde_cero)))
