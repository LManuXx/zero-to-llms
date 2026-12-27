!! Un prompt es todo el texto que recibe el modelo. Escribirlo bien es explicar la tarea como se la explicarías a una persona lista que no sabe nada de tu contexto: qué quieres, para qué, con qué datos y en qué formato.

### Qué recibe de verdad el modelo

Cuando chateas, el modelo no ve «mensajes»: ve un único texto con marcas especiales que separan quién habla. Esa forma se llama **plantilla de chat** y cada familia de modelos tiene la suya. Las librerías la aplican por ti:

```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM3-3B")
mensajes = [{"role": "system", "content": "Responde en español y en una frase."},
            {"role": "user", "content": "¿Qué es un token?"}]
print(tok.apply_chat_template(mensajes, tokenize=False, add_generation_prompt=True))
```

Si usas un modelo abierto con una plantilla equivocada, responderá peor sin que nada falle de forma visible.

Hay tres papeles habituales:

- **Sistema:** instrucciones generales que valen para toda la conversación: tono, idioma, límites.
- **Usuario:** lo que se pregunta.
- **Asistente:** lo que respondió el modelo antes. También puedes escribirlo tú para dar ejemplos.

### Lo que más mejora un prompt

1. **Contexto y propósito.** «Resume este informe» funciona peor que «Resume este informe para la directora financiera, que tiene dos minutos y quiere saber si hay riesgo de pérdidas».
2. **Datos, no suposiciones.** Pega el texto, la tabla o el error. El modelo no sabe lo que tú sabes.
3. **Formato explícito.** Di cómo quieres la salida: una lista, un JSON con ciertos campos, una tabla, una longitud.
4. **Ejemplos (few-shot).** Dos o tres ejemplos de entrada y salida enseñan más que un párrafo de instrucciones. Que sean variados, o el modelo copiará detalles irrelevantes.
5. **Separar las partes.** Marca dónde empieza cada documento con etiquetas o títulos, sobre todo si hay varios.
6. **Permiso para no saber.** «Si no está en el texto, dilo» reduce las respuestas inventadas.

!e Un mal prompt: «Clasifica estas reseñas». Uno bueno: «Clasifica cada reseña como positiva, negativa o mixta. Devuelve una línea por reseña con el formato `número: etiqueta`. Si una reseña habla de dos productos, usa “mixta”. Ejemplo: `1: positiva`».

### Ajustes al generar

- **Temperatura:** baja (0–0,3) para tareas con una respuesta correcta; más alta para generar ideas variadas.
- **Longitud máxima:** si la respuesta se corta, no es que el modelo «no sepa»; probablemente llegó al límite.
- **Salida estructurada:** muchas APIs y servidores (vLLM, SGLang, llama.cpp) pueden **obligar** a que la salida cumpla un esquema JSON o una gramática, restringiendo qué tokens se pueden elegir en cada paso. Es más fiable que pedirlo con palabras.

### Probar como un ingeniero

Un prompt es código: hay que probarlo.

- Reúne 20–50 casos reales, incluidos los difíciles.
- Cambia una cosa cada vez y mide cuántos casos salen bien.
- Guarda las versiones del prompt con sus resultados.

Los capítulos de evaluación ([[d3]] y la especialización de [datos y evaluación](datos-evals.html)) explican cómo medir con rigor.

!n Nunca confíes en un prompt para la seguridad. Si el modelo lee texto de fuera (un correo, una web, un documento), ese texto puede contener instrucciones que el modelo obedezca. Se llama **inyección de prompt** y se trata en el capítulo [[riesgos]].

?? ¿Qué es la plantilla de chat? || El formato con marcas especiales en que se convierte una conversación antes de dársela al modelo. Cada familia de modelos tiene la suya.
?? ¿Por qué es más fiable la salida estructurada forzada que pedir JSON con palabras? || Porque el servidor solo deja elegir tokens que cumplen el esquema, así que la salida siempre es válida.
=====EN=====
!! A prompt is all the text the model receives. Writing it well means explaining the task as you would to a smart person who knows nothing about your context: what you want, why, with what data and in what format.

### What the model really receives

When you chat, the model doesn't see "messages": it sees a single text with special markers that separate who is speaking. That format is called the **chat template** and each model family has its own. Libraries apply it for you:

```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM3-3B")
messages = [{"role": "system", "content": "Answer in English, in one sentence."},
            {"role": "user", "content": "What is a token?"}]
print(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
```

If you use an open model with the wrong template, it will answer worse without anything visibly failing.

There are three usual roles:

- **System:** general instructions that apply to the whole conversation: tone, language, limits.
- **User:** what is being asked.
- **Assistant:** what the model answered before. You can also write it yourself to give examples.

### What improves a prompt most

1. **Context and purpose.** "Summarize this report" works worse than "Summarize this report for the CFO, who has two minutes and wants to know whether there is a risk of losses".
2. **Data, not assumptions.** Paste the text, the table or the error. The model doesn't know what you know.
3. **Explicit format.** Say how you want the output: a list, a JSON with certain fields, a table, a length.
4. **Examples (few-shot).** Two or three input–output examples teach more than a paragraph of instructions. Make them varied, or the model will copy irrelevant details.
5. **Separate the parts.** Mark where each document starts with tags or headings, especially if there are several.
6. **Permission not to know.** "If it isn't in the text, say so" reduces made-up answers.

!e A bad prompt: "Classify these reviews". A good one: "Classify each review as positive, negative or mixed. Return one line per review in the format `number: label`. If a review talks about two products, use “mixed”. Example: `1: positive`".

### Generation settings

- **Temperature:** low (0–0.3) for tasks with one right answer; higher for generating varied ideas.
- **Maximum length:** if the answer is cut off, it's not that the model "doesn't know"; it probably hit the limit.
- **Structured output:** many APIs and servers (vLLM, SGLang, llama.cpp) can **force** the output to follow a JSON schema or a grammar, restricting which tokens can be chosen at each step. It is more reliable than asking in words.

### Testing like an engineer

A prompt is code: it has to be tested.

- Gather 20–50 real cases, including the hard ones.
- Change one thing at a time and measure how many cases come out right.
- Keep the prompt versions together with their results.

The evaluation chapters ([[d3]] and the [data and evaluation](datos-evals.html#en-portada) specialization) explain how to measure rigorously.

!n Never rely on a prompt for security. If the model reads outside text (an email, a web page, a document), that text may contain instructions the model obeys. This is called **prompt injection** and is covered in chapter [[riesgos]].

?? What is the chat template? || The format, with special markers, that a conversation is turned into before it is given to the model. Each model family has its own.
?? Why is forced structured output more reliable than asking for JSON in words? || Because the server only allows tokens that fit the schema, so the output is always valid.
