# Apuntar todo lo necesario para repetir un experimento | Record everything needed to repeat an experiment
import hashlib, json, platform, subprocess, sys, time
import numpy, torch

def huella_datos(ruta, bytes_=1 << 20):  # hash del primer MiB: detecta si cambiaron los datos | hash of the first MiB: detects changed data
    with open(ruta, "rb") as f: return hashlib.sha256(f.read(bytes_)).hexdigest()[:16]

def registro(config, datos):
    try: commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() or "sin git"
    except FileNotFoundError: commit = "sin git"
    return {
        "fecha": time.strftime("%Y-%m-%d %H:%M"), "commit": commit, "orden": " ".join(sys.argv),
        "config": config, "datos": {"ruta": datos, "sha256_1MiB": huella_datos(datos)},
        "versiones": {"python": platform.python_version(), "torch": torch.__version__, "numpy": numpy.__version__},
        "hardware": {"cpu": platform.machine(), "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None},
    }

r = registro({"D": 64, "L": 3, "lr": 3e-3, "semilla": 0}, "../quijote.txt")
r["fecha"] = "(fecha)"; r["commit"] = "(commit)"  # fijos aquí para que la salida sea reproducible | fixed here so the output is reproducible
print(json.dumps(r, indent=1, ensure_ascii=False))
