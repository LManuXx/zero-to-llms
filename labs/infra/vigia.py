# Vigilar la pérdida: saltarse los pasos raros en vez de estropear el modelo | Watch the loss: skip odd steps instead of ruining the model
import math, torch, torch.nn as nn
torch.manual_seed(0)
m = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 1))
opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
w = torch.randn(32, 1)
historial, saltados = [], []

def lote(paso):
    x = torch.randn(64, 32); y = x @ w
    if paso == 120: x = x * 1e4          # un lote corrupto | a corrupted batch
    if paso == 160: y[0] = float("nan")  # un NaN en los datos | a NaN in the data
    return x, y

for paso in range(200):
    x, y = lote(paso)
    loss = (m(x) - y).pow(2).mean()
    reciente = historial[-50:]
    if len(reciente) >= 20:
        media = sum(reciente) / len(reciente)
        sd = math.sqrt(sum((v - media) ** 2 for v in reciente) / len(reciente))
        raro = not math.isfinite(loss.item()) or loss.item() > media + 6 * sd + 1.0
    else:
        raro = not math.isfinite(loss.item())
    if raro:
        saltados.append((paso, loss.item())); opt.zero_grad(); continue  # no actualizar | don't update
    loss.backward()
    norma = nn.utils.clip_grad_norm_(m.parameters(), 1.0)  # recortar también ayuda | clipping helps too
    opt.step(); opt.zero_grad(); historial.append(loss.item())
    if paso % 50 == 0: print("step %3d loss %8.4f grad norm %6.2f" % (paso, loss.item(), norma))
for p, v in saltados: print("skipped step %d (loss %s)" % (p, "%.3g" % v if math.isfinite(v) else v))
print("final loss %.4f, all weights finite = %s" % (historial[-1], all(torch.isfinite(p).all() for p in m.parameters())))

# Tiempo medio entre fallos de todo el trabajo | Mean time between failures of the whole job
for gpus in (8, 1024, 16384):
    print("%5d GPUs, each failing once every 5 years on average -> one failure every %6.1f h" % (gpus, 5 * 365 * 24 / gpus))
