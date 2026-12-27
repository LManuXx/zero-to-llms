# AdamW frente a Muon, con barrido de learning rate, y tres programadores | AdamW versus Muon, with a learning-rate sweep, and three schedules
from mini import en_paralelo
lrs = [1e-3, 3e-3, 1e-2, 3e-2]
trabajos = [dict(opt=o, lr=lr, semilla=s) for o in ("adamw", "muon") for lr in lrs for s in (0, 1)]
trabajos += [dict(sched=sc, semilla=s) for sc in ("const", "cos") for s in (0, 1)]
res = en_paralelo(trabajos)
media = lambda f: sum(r["val"] for r in res if f(r)) / sum(1 for r in res if f(r))
print("lr       " + "  ".join("%7g" % lr for lr in lrs))
for o in ("adamw", "muon"):
    print("%-7s  " % o + "  ".join("%7.3f" % media(lambda r: r["opt"] == o and r["lr"] == lr and r["sched"] == "wsd") for lr in lrs))
print("AdamW lr=3e-3 schedules: const %.3f   cosine %.3f   WSD %.3f" % (
    media(lambda r: r["opt"] == "adamw" and r["lr"] == 3e-3 and r["sched"] == "const"),
    media(lambda r: r["opt"] == "adamw" and r["lr"] == 3e-3 and r["sched"] == "cos"),
    media(lambda r: r["opt"] == "adamw" and r["lr"] == 3e-3 and r["sched"] == "wsd")))
