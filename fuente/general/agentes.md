!! Un agente es un modelo que, en vez de responder de una vez, decide qué herramienta usar, lee el resultado y repite hasta terminar. Lo difícil no es el bucle, sino que sea fiable y seguro.

### Llamar a herramientas

Los modelos actuales se entrenan para que, cuando les das una lista de herramientas descritas (nombre, para qué sirve y qué argumentos lleva), puedan responder con una **petición** en vez de con texto: «llama a `buscar` con `q = "…"`». Tu programa ejecuta la herramienta y devuelve el resultado al modelo como un mensaje más.

El modelo **nunca ejecuta nada por sí mismo**: solo escribe la petición. Quien decide si se ejecuta es tu código.

### El bucle

@@lab agente.py

%ok Probado con Python 3.12. El «modelo» es de mentira para que se vea el bucle sin depender de ninguna API.

@@out agente

Las piezas son siempre las mismas:

1. Mensajes con la tarea y la lista de herramientas.
2. El modelo pide una herramienta o da la respuesta final.
3. Si pide herramienta, se ejecuta y el resultado se añade a los mensajes.
4. Se repite, **con un límite de pasos**.

Este patrón de alternar razonamiento y acciones se describió en 2022 con el nombre de ReAct (Yao y otros).

### Conectar herramientas: MCP

Cada aplicación definía sus herramientas a su manera. El **Model Context Protocol (MCP)**, que Anthropic publicó como estándar abierto en noviembre de 2024, define una forma común: un servidor MCP ofrece herramientas y datos, y cualquier aplicación compatible puede usarlos. Así, una misma conexión con, por ejemplo, una base de datos sirve para distintos asistentes.

### Por qué fallan los agentes

Si cada paso sale bien el 95% de las veces, una tarea de 20 pasos sale bien entera solo un 0,95²⁰ ≈ **36%** de las veces. Los errores se acumulan. Lo que más ayuda:

- **Herramientas pocas y claras:** nombres y descripciones sin ambigüedad, argumentos sencillos y errores que expliquen qué hacer.
- **Resultados cortos:** devolver 5.000 líneas llena el contexto y despista al modelo.
- **Verificar:** comprobar el resultado con pruebas o reglas, no fiarse de que el modelo diga «hecho».
- **Límites:** de pasos, de tiempo y de dinero.

### Seguridad

!n Un agente que lee contenido externo (webs, correos, documentos) y además puede actuar (enviar, borrar, pagar) es peligroso: el contenido puede contener instrucciones que el modelo obedezca. Las defensas son de diseño, no de prompt: dar a cada agente solo los permisos que necesita, pedir confirmación humana antes de acciones irreversibles y separar a quien lee contenido no fiable de quien tiene permisos (capítulo [[riesgos]]).

### Evaluar agentes

Evaluar un agente es más difícil que evaluar respuestas sueltas: hay muchos caminos válidos, los resultados varían de una ejecución a otra y el entorno cambia. La especialización de datos y evaluación lo trata a fondo en el capítulo [[yage]].

?? ¿Quién ejecuta la herramienta: el modelo o tu programa? || Tu programa. El modelo solo escribe la petición.
?? Si cada paso acierta el 98% de las veces, ¿qué probabilidad hay de completar 30 pasos sin fallo? || 0,98³⁰ ≈ 0,55, un 55%.
=====EN=====
!! An agent is a model that, instead of answering in one go, decides which tool to use, reads the result and repeats until it is done. The hard part isn't the loop, but making it reliable and safe.

### Calling tools

Current models are trained so that, when you give them a list of described tools (name, what it is for and what arguments it takes), they can respond with a **request** instead of text: "call `search` with `q = "…"`". Your program runs the tool and returns the result to the model as one more message.

The model **never runs anything itself**: it only writes the request. Your code decides whether it runs.

### The loop

@@lab agente.py

%ok Tested with Python 3.12. The "model" is fake so you can see the loop without depending on any API.

@@out agente

The pieces are always the same:

1. Messages with the task and the list of tools.
2. The model asks for a tool or gives the final answer.
3. If it asks for a tool, the tool runs and the result is added to the messages.
4. Repeat, **with a step limit**.

This pattern of alternating reasoning and actions was described in 2022 under the name ReAct (Yao et al.).

### Connecting tools: MCP

Each application used to define its tools its own way. The **Model Context Protocol (MCP)**, which Anthropic released as an open standard in November 2024, defines a common way: an MCP server offers tools and data, and any compatible application can use them. So the same connection to, say, a database works for different assistants.

### Why agents fail

If each step works 95% of the time, a 20-step task succeeds end to end only 0.95²⁰ ≈ **36%** of the time. Errors compound. What helps most:

- **Few, clear tools:** unambiguous names and descriptions, simple arguments and errors that explain what to do.
- **Short results:** returning 5,000 lines fills the context and distracts the model.
- **Verify:** check the result with tests or rules rather than trusting the model when it says "done".
- **Limits:** on steps, time and money.

### Safety

!n An agent that reads outside content (web pages, emails, documents) and can also act (send, delete, pay) is dangerous: the content may contain instructions the model obeys. The defences are about design, not prompts: give each agent only the permissions it needs, ask for human confirmation before irreversible actions, and separate whoever reads untrusted content from whoever holds permissions (chapter [[riesgos]]).

### Evaluating agents

Evaluating an agent is harder than evaluating single answers: there are many valid paths, results vary from run to run and the environment changes. The data and evaluation specialization covers this in depth in chapter [[yage]].

?? Who runs the tool: the model or your program? || Your program. The model only writes the request.
?? If each step succeeds 98% of the time, what is the probability of completing 30 steps without a failure? || 0.98³⁰ ≈ 0.55, i.e. 55%.
