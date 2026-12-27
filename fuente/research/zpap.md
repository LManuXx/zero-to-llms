%f Revisado en diciembre de 2026 · Python 3.12 · PyTorch 2.16.

!! Investigar es leer mucho, comprobar lo que lees, hacer experimentos que otros puedan repetir y contar lo que encontraste con honestidad, incluido lo que no salió. La mayoría de los errores en este campo no son de matemáticas: son comparaciones injustas, ruido tomado por señal y detalles que nadie apuntó.

### Leer artículos

En el campo de los LLM salen cientos de artículos a la semana. Nadie los lee todos. Una forma práctica de hacerlo (inspirada en el método de las tres pasadas de Keshav, 2007):

1. **Primera pasada, 5 minutos:** título, resumen, figuras y conclusiones. ¿Qué afirman? ¿Es relevante para ti?
2. **Segunda pasada, una hora:** el método y los experimentos. ¿Con qué base se comparan? ¿A qué escala? ¿Con cuántas semillas? ¿Qué no han probado?
3. **Tercera pasada, solo para los que importan:** reconstruir los detalles, leer el código si lo hay y, si es posible, reproducir el resultado principal a pequeña escala.

Preguntas que conviene hacerse siempre:

- **¿La base estaba bien ajustada?** Melis y otros (2017) mostraron que LSTMs bien ajustadas superaban a arquitecturas más nuevas que decían ganarles. Lo mismo pasa hoy con optimizadores y arquitecturas.
- **¿Se mantiene a otra escala?** Muchas mejoras desaparecen en modelos más grandes o con más datos (capítulo [[zesc]]).
- **¿Cuánto ruido hay?** Una diferencia de 0,5 puntos con una sola semilla no demuestra nada (capítulo [[yest]]).
- **¿Mismo cómputo?** Comparar un modelo que entrenó el doble no es justo, aunque tenga los mismos parámetros.

**Dónde enterarse.** arXiv (cs.CL y cs.LG), los informes técnicos de los modelos abiertos (los de OLMo, SmolLM y DeepSeek son especialmente detallados), y los blogs de quienes publican experimentos con detalle. Las conferencias principales del campo son NeurIPS, ICML, ICLR, ACL, EMNLP y COLM.

### Reproducir antes de innovar

Antes de proponer una mejora, reproduce la base. Si tu versión de la receta conocida no da los números publicados, cualquier «mejora» que encuentres puede ser solo un arreglo de tu propio fallo. Proyectos como modded-nanogpt o nanochat (capítulo [[r1]]) existen en parte para esto: una base pública, bien ajustada, con la que todo el mundo compara.

### Experimentos que se pueden repetir

Lo que hay que guardar de cada ejecución, de forma automática:

@@lab research/registro.py

%ok Probado con Python 3.12 y PyTorch 2.16. La fecha y el commit se han fijado en la salida para que sea reproducible.

@@out registro

Además:

- **Las configuraciones en ficheros,** no en argumentos sueltos que se olvidan.
- **Un registro de métricas** (Weights & Biases, MLflow, TensorBoard o similares) con todas las curvas, no solo el número final.
- **Un cuaderno de bitácora** de decisiones: qué probaste, por qué y qué salió. Lo que no funcionó también (capítulo [[xfal]]).
- **Semillas fijas** y, para las conclusiones importantes, varias semillas (capítulo [[zabl]]).

### Escribir

Un buen artículo hace **una afirmación clara** y la apoya con pruebas:

- **Resumen:** qué problema, qué propones, qué mejora y cuánto, en cuatro o cinco frases.
- **Experimentos:** la base, ajustada igual que tu método; intervalos de confianza o varias semillas; ablaciones que muestren qué parte de tu método es la que importa.
- **Limitaciones:** en qué escala lo probaste, qué no sabes y dónde podría fallar. Escribirlas tú es mejor que encontrarlas los revisores.
- **Código, datos y configuraciones** publicados, si puedes. Un resultado que nadie puede comprobar vale poco.

**Muestra lo que no funcionó.** Las ideas que no funcionan son información valiosa y casi nunca se publican. Un apéndice de «lo que probamos y no mejoró» ahorra meses a otros grupos.

### Investigar con poco cómputo

El capítulo [[r4]] propone líneas abiertas. Algunas formas de aportar sin un gran clúster:

- **Estudios cuidadosos a pequeña escala** que respondan una pregunta concreta, con muchas semillas y buenas bases.
- **Evaluaciones nuevas,** sobre todo en idiomas o dominios poco cubiertos.
- **Conjuntos de datos** bien construidos y documentados.
- **Reproducciones** de resultados importantes, con lo que se mantiene y lo que no.
- **Análisis de modelos abiertos** (interpretabilidad, capítulo [[interp]]), que no requieren entrenar nada.

### Ética de la investigación

- **No elegir solo la mejor semilla** ni los exámenes donde tu método gana.
- **No ajustar en el conjunto de prueba.** Elige hiperparámetros en validación y mira la prueba una vez.
- **Declara el uso de datos y modelos de terceros** y sus licencias.
- **Piensa en los usos dañinos** de lo que publicas y en cómo mitigarlos (capítulo [[riesgos]]).

### Ejercicios

?? Un artículo presenta un optimizador nuevo que gana a AdamW por 3 puntos en un modelo de 125 millones. Usaron el learning rate por defecto de AdamW y ajustaron el suyo con 20 valores. ¿Qué piensas? || Que la comparación no es justa: a AdamW habría que ajustarle el learning rate con el mismo esfuerzo. La diferencia puede deberse solo a eso.
?? Tu idea mejora la pérdida en un 1% con la semilla 0, y empeora un 0,5% con la semilla 1. ¿Qué haces antes de escribir nada? || Más semillas, para estimar la variación entre ellas y ver si la mejora media es mayor que el ruido. Si no lo es, no hay resultado todavía.
?? ¿Qué información mínima necesitaría otra persona para repetir tu experimento? || El código exacto (commit), la configuración completa, los datos y su versión, las semillas, las versiones del software y el hardware utilizado.

### Fuentes

- Keshav, [How to Read a Paper](https://web.stanford.edu/class/ee384m/Handouts/HowtoReadPaper.pdf) (2007).
- Melis, Dyer y Blunsom, [On the State of the Art of Evaluation in Neural Language Models](https://arxiv.org/abs/1707.05589) (2017).
- Pineau y otros, [Improving Reproducibility in Machine Learning Research](https://arxiv.org/abs/2003.12206) (2020), sobre la lista de comprobación de reproducibilidad de NeurIPS.
- [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) y [nanochat](https://github.com/karpathy/nanochat).
=====EN=====
%f Reviewed in December 2026 · Python 3.12 · PyTorch 2.16.

!! Research means reading a lot, checking what you read, running experiments others can repeat and reporting what you found honestly, including what didn't work. Most mistakes in this field aren't mathematical: they're unfair comparisons, noise taken for signal and details nobody wrote down.

### Reading papers

Hundreds of papers on LLMs come out every week. Nobody reads them all. A practical way to do it (inspired by Keshav's three-pass method, 2007):

1. **First pass, 5 minutes:** title, abstract, figures and conclusions. What do they claim? Is it relevant to you?
2. **Second pass, an hour:** the method and the experiments. What baseline do they compare against? At what scale? With how many seeds? What haven't they tried?
3. **Third pass, only for the ones that matter:** reconstruct the details, read the code if there is any and, if possible, reproduce the main result at a small scale.

Questions always worth asking:

- **Was the baseline well tuned?** Melis et al. (2017) showed that well-tuned LSTMs beat newer architectures that claimed to outperform them. The same happens today with optimizers and architectures.
- **Does it hold at another scale?** Many improvements vanish with bigger models or more data (chapter [[zesc]]).
- **How much noise is there?** A 0.5-point difference with a single seed proves nothing (chapter [[yest]]).
- **Same compute?** Comparing with a model that trained twice as long isn't fair, even if it has the same parameters.

**Where to keep up.** arXiv (cs.CL and cs.LG), the technical reports of open models (those of OLMo, SmolLM and DeepSeek are especially detailed), and the blogs of people who publish experiments in detail. The field's main conferences are NeurIPS, ICML, ICLR, ACL, EMNLP and COLM.

### Reproduce before innovating

Before proposing an improvement, reproduce the baseline. If your version of the known recipe doesn't match the published numbers, any "improvement" you find may just be fixing your own bug. Projects like modded-nanogpt or nanochat (chapter [[r1]]) exist partly for this: a public, well-tuned baseline that everyone compares against.

### Experiments that can be repeated

What to save from every run, automatically:

@@lab research/registro.py

%ok Tested with Python 3.12 and PyTorch 2.16. The date and commit have been fixed in the output so that it is reproducible.

@@out registro

In addition:

- **Configurations in files,** not in loose arguments that get forgotten.
- **A metrics log** (Weights & Biases, MLflow, TensorBoard or similar) with all the curves, not just the final number.
- **A logbook** of decisions: what you tried, why and what came out. What didn't work too (chapter [[xfal]]).
- **Fixed seeds** and, for important conclusions, several seeds (chapter [[zabl]]).

### Writing

A good paper makes **one clear claim** and supports it with evidence:

- **Abstract:** what problem, what you propose, what improves and by how much, in four or five sentences.
- **Experiments:** the baseline, tuned as carefully as your method; confidence intervals or several seeds; ablations showing which part of your method is the one that matters.
- **Limitations:** at what scale you tested it, what you don't know and where it might fail. Better that you write them than that reviewers find them.
- **Code, data and configurations** published, if you can. A result nobody can check is worth little.

**Show what didn't work.** Ideas that don't work are valuable information and almost never get published. An appendix of "what we tried that didn't help" saves other groups months.

### Research with little compute

Chapter [[r4]] proposes open lines of research. Some ways to contribute without a large cluster:

- **Careful small-scale studies** that answer a specific question, with many seeds and good baselines.
- **New evaluations,** especially in under-covered languages or domains.
- **Datasets** that are well built and documented.
- **Reproductions** of important results, with what holds and what doesn't.
- **Analysis of open models** (interpretability, chapter [[interp]]), which doesn't require training anything.

### Research ethics

- **Don't pick only the best seed** or the benchmarks where your method wins.
- **Don't tune on the test set.** Choose hyperparameters on validation and look at the test set once.
- **Declare the use of third-party data and models** and their licences.
- **Think about harmful uses** of what you publish and how to mitigate them (chapter [[riesgos]]).

### Exercises

?? A paper presents a new optimizer that beats AdamW by 3 points on a 125-million-parameter model. They used AdamW's default learning rate and tuned theirs over 20 values. What do you think? || That the comparison isn't fair: AdamW's learning rate should be tuned with the same effort. The difference could be due to that alone.
?? Your idea improves the loss by 1% with seed 0, and worsens it by 0.5% with seed 1. What do you do before writing anything? || More seeds, to estimate the variation between them and see whether the average improvement is larger than the noise. If it isn't, there's no result yet.
?? What minimum information would another person need to repeat your experiment? || The exact code (commit), the full configuration, the data and its version, the seeds, the software versions and the hardware used.

### Sources

- Keshav, [How to Read a Paper](https://web.stanford.edu/class/ee384m/Handouts/HowtoReadPaper.pdf) (2007).
- Melis, Dyer and Blunsom, [On the State of the Art of Evaluation in Neural Language Models](https://arxiv.org/abs/1707.05589) (2017).
- Pineau et al., [Improving Reproducibility in Machine Learning Research](https://arxiv.org/abs/2003.12206) (2020), on the NeurIPS reproducibility checklist.
- [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) and [nanochat](https://github.com/karpathy/nanochat).
