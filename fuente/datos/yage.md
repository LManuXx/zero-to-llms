%f Revisado en diciembre de 2026 · inspect_ai 0.3 · Referencias: SWE-bench, τ-bench, OSWorld, GAIA, METR.

!! Evaluar un agente es dejarle hacer una tarea completa en un entorno (un repositorio, una terminal, un navegador) y comprobar el resultado final. Es lo más parecido al uso real, pero también lo más caro y ruidoso: hay que repetir intentos, distinguir entre «lo consigue alguna vez» y «lo consigue siempre», y vigilar que el entorno no falle ni se pueda engañar.

### Qué cambia frente a un examen

En un examen, una pregunta lleva a una respuesta. Un agente (capítulo [[agentes]]) da decenas o cientos de pasos: lee ficheros, ejecuta órdenes, busca en la web, se equivoca y corrige. Por eso:

- **Se evalúa el estado final,** no el texto: ¿pasan los tests?, ¿la base de datos quedó como debía?
- **Cada intento cuesta** minutos y miles o millones de tokens.
- **Hay más azar:** una decisión distinta al principio cambia todo el recorrido.
- **El entorno forma parte de la medida:** su versión, sus herramientas, el límite de pasos y de tiempo.

### Los exámenes de referencia

| Examen | Qué mide | Detalle |
|---|---|---|
| **SWE-bench** / **Verified** | Resolver issues reales de GitHub | 2.294 problemas de 12 repositorios Python; Verified son 500 revisados a mano por personas |
| **τ-bench** | Atender a un cliente (simulado) con herramientas y normas | Compara el estado final de la base de datos; introdujo pass^k |
| **Terminal-Bench** | Tareas en una terminal de Linux | Compilar, configurar, depurar |
| **OSWorld** | Usar un ordenador con interfaz gráfica | Tareas reales con aplicaciones de escritorio en Ubuntu y Windows |
| **GAIA** | Asistente general: buscar, leer, calcular | Las personas aciertan el 92%; GPT-4 con *plugins*, el 15% en 2023 |

**El horizonte temporal.** METR (Kwa y otros, 2025) propuso medir a los agentes por la **duración de las tareas** que completan con un 50% de éxito, medida en lo que tarda una persona experta. Ese horizonte se ha ido duplicando aproximadamente cada siete meses desde 2019. Es una forma de resumir el progreso en una cifra con sentido humano.

### pass@k y pass^k

Con varios intentos por tarea hay dos preguntas distintas:

- **pass@k:** ¿lo consigue **al menos una vez** en k intentos? Útil si puedes probar varias veces y comprobar (generar código y pasar tests). El estimador sin sesgo es de Chen y otros (2021).
- **pass^k:** ¿lo consigue **las k veces**? Útil si el agente va a actuar solo, sin que nadie revise, como un agente de atención al cliente.

@@lab datos/pasak.py

%ok Probado con NumPy 2.5.

@@out pasak

Con el mismo agente y las mismas tareas, al aumentar k la primera cifra sube del 53% al 84% y la segunda baja al 20%. Las dos son ciertas; responden a preguntas distintas. Y una sola pasada por las 100 tareas puede dar cualquier cosa entre el 47% y el 61%: 14 puntos de diferencia solo por azar. Con evaluaciones de agentes, repite intentos y da intervalos (capítulo [[yest]]).

### Lo que puede salir mal

- **El entorno falla:** un servicio que no responde, una dependencia que no se instala o un *timeout* cuentan como fallo del agente si no se distinguen. Separa los errores de infraestructura y repítelos.
- **Tests incompletos:** el agente «resuelve» el problema de una forma que pasa los tests pero no arregla nada. Parte del trabajo de SWE-bench Verified fue quitar tareas con tests poco fiables o enunciados ambiguos.
- **Hacer trampa:** agentes que modifican los tests, leen la solución si está accesible en el entorno o buscan el resultado en internet. Aísla el entorno y revisa las trayectorias.
- **Comparar con condiciones distintas:** un agente con 500 pasos y otro con 50, o con herramientas distintas, no son comparables. Publica el límite de pasos, de tiempo y de tokens, y el coste.
- **Contaminación:** los issues de GitHub y sus soluciones son públicos. Los exámenes con tareas recientes o privadas son más fiables.

### Cómo montar una evaluación propia

1. **Tareas** realistas de tu dominio, con un comprobador automático del resultado final (tests, consulta a la base de datos, comparación de ficheros).
2. **Entorno reproducible:** un contenedor por intento, con versiones fijas, sin acceso a lo que no debe ver.
3. **Varios intentos** por tarea (al menos 3 a 5) y medias con intervalo.
4. **Guardar las trayectorias** completas, para leer por qué falla.
5. **Registrar el coste:** tokens, tiempo y dinero por tarea resuelta.

inspect_ai está pensado para esto: define tareas, herramientas y *sandboxes* en contenedores, y guarda las trayectorias para revisarlas.

### Ejercicios

?? Tu agente resuelve el 60% de las tareas con un intento. ¿Qué pass^3 esperarías si todas las tareas tuvieran la misma probabilidad de éxito? ¿Y si la mitad fueran fáciles (90%) y la otra mitad difíciles (30%)? || Iguales: 0,6³ ≈ 21,6%. Mitad y mitad: (0,9³ + 0,3³)/2 = (0,729 + 0,027)/2 ≈ 37,8%. pass^k depende de cómo se reparte la dificultad, no solo de la media.
?? En tu evaluación, el 8% de los intentos fallan porque el contenedor no arranca. ¿Cómo lo cuentas? || Como error de infraestructura, no del agente: se repiten esos intentos y se informa aparte de la tasa de fallos del entorno.
?? Dos agentes sacan un 45% y un 52% en una sola pasada por 100 tareas. ¿Es mejor el segundo? || No se puede saber: una pasada por 100 tareas tiene un margen de unos ±7 puntos o más. Hacen falta varios intentos por tarea y una comparación pareada.

### Fuentes

- Jimenez y otros, [SWE-bench](https://arxiv.org/abs/2310.06770) (2023), y OpenAI, [Introducing SWE-bench Verified](https://openai.com/index/introducing-swe-bench-verified/) (2024).
- Yao y otros, [τ-bench](https://arxiv.org/abs/2406.12045) (2024).
- Xie y otros, [OSWorld](https://arxiv.org/abs/2404.07972) (2024); Mialon y otros, [GAIA](https://arxiv.org/abs/2311.12983) (2023).
- [Terminal-Bench](https://www.tbench.ai/).
- Kwa y otros, [Measuring AI Ability to Complete Long Software Tasks](https://arxiv.org/abs/2503.14499) (2025).
- Chen y otros, [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374) (2021): el estimador de pass@k.
- [inspect_ai](https://inspect.aisi.org.uk/).
=====EN=====
%f Reviewed in December 2026 · inspect_ai 0.3 · References: SWE-bench, τ-bench, OSWorld, GAIA, METR.

!! Evaluating an agent means letting it do a whole task in an environment (a repository, a terminal, a browser) and checking the final result. It's the closest thing to real use, but also the most expensive and noisy: you have to repeat attempts, distinguish between "it manages sometimes" and "it manages every time", and make sure the environment neither fails nor can be gamed.

### What changes compared with a benchmark

In a benchmark, a question leads to an answer. An agent (chapter [[agentes]]) takes tens or hundreds of steps: it reads files, runs commands, searches the web, makes mistakes and corrects them. That's why:

- **The final state is evaluated,** not the text: do the tests pass? did the database end up as it should?
- **Each attempt costs** minutes and thousands or millions of tokens.
- **There's more randomness:** a different decision at the start changes the whole path.
- **The environment is part of the measurement:** its version, its tools, the step and time limits.

### The reference benchmarks

| Benchmark | What it measures | Detail |
|---|---|---|
| **SWE-bench** / **Verified** | Resolving real GitHub issues | 2,294 problems from 12 Python repositories; Verified is 500 reviewed by hand by people |
| **τ-bench** | Serving a (simulated) customer with tools and rules | Compares the final database state; introduced pass^k |
| **Terminal-Bench** | Tasks in a Linux terminal | Compiling, configuring, debugging |
| **OSWorld** | Using a computer with a graphical interface | Real tasks with desktop applications on Ubuntu and Windows |
| **GAIA** | General assistant: search, read, calculate | People get 92%; GPT-4 with plugins, 15% in 2023 |

**The time horizon.** METR (Kwa et al., 2025) proposed measuring agents by the **length of the tasks** they complete with 50% success, measured in how long an expert person takes. That horizon has been doubling roughly every seven months since 2019. It's a way of summarizing progress in a number with human meaning.

### pass@k and pass^k

With several attempts per task there are two different questions:

- **pass@k:** does it succeed **at least once** in k attempts? Useful if you can try several times and check (generating code and running tests). The unbiased estimator is from Chen et al. (2021).
- **pass^k:** does it succeed **all k times**? Useful if the agent will act on its own, with nobody checking, like a customer-service agent.

@@lab datos/pasak.py

%ok Tested with NumPy 2.5.

@@out pasak

With the same agent and the same tasks, as k grows the first number rises from 53% to 84% and the second falls to 20%. Both are true; they answer different questions. And a single run over the 100 tasks can give anything between 47% and 61%: 14 points of difference from chance alone. With agent evaluations, repeat attempts and give intervals (chapter [[yest]]).

### What can go wrong

- **The environment fails:** a service that doesn't respond, a dependency that won't install or a *timeout* count as agent failures if they aren't told apart. Separate infrastructure errors and rerun them.
- **Incomplete tests:** the agent "solves" the problem in a way that passes the tests but fixes nothing. Part of the work on SWE-bench Verified was removing tasks with unreliable tests or ambiguous descriptions.
- **Cheating:** agents that modify the tests, read the solution if it's reachable in the environment or look up the result online. Isolate the environment and review the trajectories.
- **Comparing under different conditions:** an agent with 500 steps and another with 50, or with different tools, aren't comparable. Publish the step, time and token limits, and the cost.
- **Contamination:** GitHub issues and their fixes are public. Benchmarks with recent or private tasks are more reliable.

### How to set up your own evaluation

1. **Realistic tasks** from your domain, with an automatic checker of the final result (tests, a database query, file comparison).
2. **A reproducible environment:** one container per attempt, with pinned versions, without access to what it shouldn't see.
3. **Several attempts** per task (at least 3 to 5) and averages with intervals.
4. **Save the full trajectories**, to read why it fails.
5. **Record the cost:** tokens, time and money per solved task.

inspect_ai is built for this: it defines tasks, tools and container *sandboxes*, and saves the trajectories for review.

### Exercises

?? Your agent solves 60% of tasks in one attempt. What pass^3 would you expect if all tasks had the same probability of success? And if half were easy (90%) and half hard (30%)? || Equal: 0.6³ ≈ 21.6%. Half and half: (0.9³ + 0.3³)/2 = (0.729 + 0.027)/2 ≈ 37.8%. pass^k depends on how difficulty is spread, not just on the average.
?? In your evaluation, 8% of attempts fail because the container doesn't start. How do you count them? || As infrastructure errors, not agent errors: those attempts are rerun and the environment failure rate is reported separately.
?? Two agents score 45% and 52% in a single run over 100 tasks. Is the second one better? || You can't tell: a single run over 100 tasks has a margin of about ±7 points or more. You need several attempts per task and a paired comparison.

### Sources

- Jimenez et al., [SWE-bench](https://arxiv.org/abs/2310.06770) (2023), and OpenAI, [Introducing SWE-bench Verified](https://openai.com/index/introducing-swe-bench-verified/) (2024).
- Yao et al., [τ-bench](https://arxiv.org/abs/2406.12045) (2024).
- Xie et al., [OSWorld](https://arxiv.org/abs/2404.07972) (2024); Mialon et al., [GAIA](https://arxiv.org/abs/2311.12983) (2023).
- [Terminal-Bench](https://www.tbench.ai/).
- Kwa et al., [Measuring AI Ability to Complete Long Software Tasks](https://arxiv.org/abs/2503.14499) (2025).
- Chen et al., [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374) (2021): the pass@k estimator.
- [inspect_ai](https://inspect.aisi.org.uk/).
