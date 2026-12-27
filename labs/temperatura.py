# El mismo modelo, tres temperaturas (ejecuta antes minigpt.py) | The same model, three temperatures (run minigpt.py first)
import torch, torch.nn.functional as F
import sys
sys.argv = ["x"]
fuente = open("minigpt.py", encoding="utf-8").read().split("m = GPT()")[0]  # solo las definiciones | definitions only
exec(fuente)
m = GPT(); m.load_state_dict(torch.load("minigpt.pt")); m.eval()

for temp in (0.2, 0.8, 1.5):
    torch.manual_seed(1)
    x = torch.tensor([[num[c] for c in "En un lugar"]])
    with torch.no_grad():
        for _ in range(100):
            p = F.softmax(m(x[:, -T:])[0, -1] / temp, -1)
            x = torch.cat([x, torch.multinomial(p, 1)[None]], 1)
    print("T=%.1f: %s" % (temp, "".join(letras[i] for i in x[0].tolist()).replace("\n", " ")))
