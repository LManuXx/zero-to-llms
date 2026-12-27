# Caché KV: cuánta memoria ocupa y cuánto tiempo ahorra | KV cache: how much memory it takes and how much time it saves
import time, torch
from transformers import LlamaConfig, LlamaForCausalLM

def kv_bytes_por_token(capas, cabezas_kv, dim_cabeza, bytes_=2):
    return 2 * capas * cabezas_kv * dim_cabeza * bytes_  # K y V, en cada capa | K and V, in every layer
b = kv_bytes_por_token(32, 8, 128)  # forma de Llama 3 8B, en BF16 | Llama 3 8B shape, in BF16
print("Llama-3-8B shape: %d KiB per token, %.2f GiB per 8192-token sequence" % (b // 1024, b * 8192 / 2**30))
print("same model without GQA (32 KV heads): %d KiB per token" % (kv_bytes_por_token(32, 32, 128) // 1024))

# Generar con y sin caché en un modelo pequeño aleatorio | Generate with and without cache on a small random model
torch.manual_seed(0)
cfg = LlamaConfig(vocab_size=1000, hidden_size=256, intermediate_size=704, num_hidden_layers=4,
                  num_attention_heads=8, num_key_value_heads=2)
m = LlamaForCausalLM(cfg).eval()
x = torch.randint(0, 1000, (1, 32))
for cache in (True, False):
    t = time.perf_counter()
    with torch.no_grad():
        out = m.generate(x, max_new_tokens=200, min_new_tokens=200, do_sample=False, use_cache=cache)
    print("use_cache=%-5s %.2f s" % (cache, time.perf_counter() - t))
    if cache: ref = out
print("same tokens:", torch.equal(ref, out))

# Decodificación especulativa: tokens aceptados de media por verificación | Speculative decoding: average tokens accepted per verification
for a in (0.6, 0.8, 0.9):
    k = 4
    print("acceptance %.1f, k=%d drafts -> %.2f tokens per big-model pass" % (a, k, (1 - a ** (k + 1)) / (1 - a)))
