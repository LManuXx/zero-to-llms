# Tokenizadores: tamaño de vocabulario, idioma y números | Tokenizers: vocabulary size, language and numbers
import glob, html, re
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from transformers import AutoTokenizer

texto = open("../quijote.txt", encoding="utf-8").read().split("*** START")[1].split("*** END")[0]
entreno, prueba = texto[:-200000], texto[-200000:]
palabras = len(prueba.split())

# 1. Entrenar BPE a nivel de bytes con distintos vocabularios | 1. Train byte-level BPE with different vocabularies
for V in (1000, 8000, 32000):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator([entreno], trainers.BpeTrainer(vocab_size=V, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    n = len(tok.encode(prueba).ids)
    print("own BPE, vocab %5d: %.2f tokens per word, %.2f chars per token" % (V, n / palabras, len(prueba) / n))

# 2. Un tokenizador real: mismo contenido en español y en inglés | 2. A real tokenizer: the same content in Spanish and in English
t = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM3-3B")
def limpio(f): return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", open(f, encoding="utf-8").read())))
es = " ".join(limpio(f) for f in sorted(glob.glob("../../fuente/base/*.es.html")))
en = " ".join(limpio(f) for f in sorted(glob.glob("../../fuente/base/*.en.html")))
n_es, n_en = len(t(es)["input_ids"]), len(t(en)["input_ids"])
print("SmolLM3 tokenizer (vocab %d): this book in Spanish %d tokens, in English %d (+%.0f%% for Spanish)" % (len(t), n_es, n_en, 100 * (n_es / n_en - 1)))
print("Quijote with SmolLM3: %.2f tokens per word" % (len(t(prueba)["input_ids"]) / palabras))

# 3. Cómo trocea números y palabras | 3. How it splits numbers and words
for s in ("12345678", " 3.14159", " desoxirribonucleico", " anticonstitucionalmente", " the"):
    print("%-26r -> %s" % (s, [t.decode([i]) for i in t(s)["input_ids"]]))
