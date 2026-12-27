# Un RAG mínimo: buscar trozos del Quijote y pasárselos a un modelo | A minimal RAG: retrieve Don Quixote chunks and hand them to a model
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

texto = open("quijote.txt", encoding="utf-8").read()
parrafos = [p.strip().replace("\n", " ") for p in re.split(r"\n\s*\n", texto) if len(p.split()) > 40]
print("chunks:", len(parrafos))

vec = TfidfVectorizer(sublinear_tf=True)
matriz = vec.fit_transform(parrafos)  # una fila por trozo | one row per chunk

def buscar(pregunta, k=3):
    s = cosine_similarity(vec.transform([pregunta]), matriz)[0]
    return [(round(float(s[i]), 3), parrafos[i]) for i in s.argsort()[::-1][:k]]

# La misma pregunta, con las palabras del libro o con otras | The same question, with the book's words or with others
for pregunta in ("¿Qué nombre puso don Quijote a su rocín?", "¿Cómo se llama el caballo de don Quijote?"):
    print(pregunta)
    trozos = buscar(pregunta)
    for puntuacion, t in trozos[:2]:
        print("  ", puntuacion, t[:90], "...")

# El prompt que recibiría el modelo | The prompt the model would receive
contexto = "\n\n".join(f"[{i+1}] {t}" for i, (_, t) in enumerate(trozos))
prompt = f"Responde solo con estos fragmentos y cita el número.\n\n{contexto}\n\nPregunta: {pregunta}"
print("prompt chars:", len(prompt))
