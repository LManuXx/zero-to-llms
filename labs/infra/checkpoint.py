# Guardar con 4 procesos y cargar con 2: checkpoints distribuidos que cambian de reparto | Save with 4 processes and load with 2: distributed checkpoints that reshard
# Ejecutar: torchrun --nproc_per_node=4 checkpoint.py guardar && torchrun --nproc_per_node=2 checkpoint.py cargar | Run: torchrun --nproc_per_node=4 checkpoint.py guardar && torchrun --nproc_per_node=2 checkpoint.py cargar
import hashlib, json, os, shutil, sys, torch, torch.nn as nn, torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.fsdp import fully_shard
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

dist.init_process_group("gloo")
r, n = dist.get_rank(), dist.get_world_size()
DIR = "ckpt/paso_100"

def modelo():
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(256, 1024), nn.GELU(), nn.Linear(1024, 256))
    for c in m:
        if isinstance(c, nn.Linear): fully_shard(c)
    fully_shard(m)
    return m, torch.optim.AdamW(m.parameters(), lr=1e-3)

def huella(m):  # suma de control del modelo completo | checksum of the whole model
    sd = {k: v.full_tensor() for k, v in m.state_dict().items()}
    return hashlib.sha256(b"".join(sd[k].numpy().tobytes() for k in sorted(sd))).hexdigest()[:16]

m, opt = modelo()
if sys.argv[1] == "guardar":
    for _ in range(3):  # entrenar un poco para que el optimizador tenga estado | train a bit so the optimizer has state
        m(torch.randn(4, 256)).pow(2).mean().backward(); opt.step(); opt.zero_grad()
    tmp = DIR + ".tmp"
    if r == 0: shutil.rmtree(tmp, ignore_errors=True)
    dist.barrier()
    msd, osd = get_state_dict(m, opt)
    dcp.save({"model": msd, "optim": osd}, checkpoint_id=tmp)  # cada proceso escribe su trozo | each process writes its shard
    h = huella(m)
    dist.barrier()
    if r == 0:
        sumas = {f: hashlib.sha256(open(os.path.join(tmp, f), "rb").read()).hexdigest() for f in sorted(os.listdir(tmp))}
        json.dump({"paso": 100, "procesos": n, "sha256": sumas}, open(os.path.join(tmp, "MANIFIESTO.json"), "w"), indent=1)
        shutil.rmtree(DIR, ignore_errors=True); os.rename(tmp, DIR)  # renombrar es atómico: o está entero o no está | rename is atomic: it is either complete or absent
        print("saved with %d processes, files: %s" % (n, ", ".join(sumas)))
        print("model fingerprint:", h)
else:
    if r == 0:  # verificar antes de cargar | verify before loading
        man = json.load(open(os.path.join(DIR, "MANIFIESTO.json")))
        ok = all(hashlib.sha256(open(os.path.join(DIR, f), "rb").read()).hexdigest() == s for f, s in man["sha256"].items())
        print("manifest written by %d processes, checksums ok = %s" % (man["procesos"], ok))
    msd, osd = get_state_dict(m, opt)
    estado = {"model": msd, "optim": osd}
    dcp.load(estado, checkpoint_id=DIR)  # se reparte solo al nuevo número de procesos | reshards automatically to the new process count
    set_state_dict(m, opt, model_state_dict=estado["model"], optim_state_dict=estado["optim"])
    h = huella(m)
    pasos = opt.state[next(iter(opt.state))]["step"]
    if r == 0: print("loaded with %d processes, model fingerprint: %s, optimizer step = %d" % (n, h, int(pasos)))
dist.destroy_process_group()
