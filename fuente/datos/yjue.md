%f Revisado en diciembre de 2026 · scikit-learn 1.10 · Referencias: MT-Bench, Chatbot Arena, AlpacaEval LC, HealthBench.

!! Usar un LLM como juez permite evaluar respuestas abiertas a gran escala, pero el juez tiene sesgos: prefiere la primera respuesta, las largas y las de su propio estilo. Se corrigen con comparaciones en los dos órdenes, control de longitud, rúbricas concretas y, sobre todo, comprobando cuánto coincide con personas.

### Dos formas de juzgar

- **Puntuación directa:** el juez puntúa una respuesta (por ejemplo, de 1 a 10) según una rúbrica. Es barato y sirve para seguir un modelo a lo largo del tiempo, pero las puntuaciones absolutas son poco estables.
- **Comparación por parejas:** el juez dice cuál de dos respuestas es mejor. Es más fiable, y con muchas comparaciones se puede ordenar a todos los modelos con el modelo de **Bradley-Terry**, el mismo de las preferencias del capítulo [[pref]] y de Chatbot Arena.

Zheng y otros (2023) mostraron que GPT-4 como juez coincidía con las personas más del 80% de las veces, tanto como las personas entre sí. Pero también documentaron sus sesgos.

### Los sesgos conocidos

| Sesgo | Qué pasa | Corrección |
|---|---|---|
| **Posición** | Prefiere la primera (o la segunda) respuesta | Juzgar en los dos órdenes; si cambia de opinión, empate |
| **Longitud** | Prefiere respuestas largas aunque no sean mejores | Control de longitud (como en AlpacaEval LC), rúbricas que penalicen el relleno |
| **Autopreferencia** | Prefiere respuestas de su propio modelo o estilo | Usar jueces de otra familia, o varios |
| **Formato** | Se deja impresionar por listas y negritas | Rúbricas sobre el contenido; quitar el formato antes de juzgar |
| **Conocimiento** | No detecta errores en temas que no domina | Dar al juez la respuesta de referencia |

@@lab datos/juez.py

%ok Probado con NumPy 2.5 y scikit-learn 1.10. Es una simulación: el juez es una función con un sesgo de posición conocido.

@@out juez

Lo que enseña:

- **En un solo orden,** con el modelo peor siempre en primer lugar, el sesgo de posición lo tapa todo: los cuatro modelos parecen iguales, cuando M1 es claramente el mejor.
- **En los dos órdenes,** el orden sale bien y las distancias se parecen a las reales, aunque algo comprimidas (0,79 frente a 1,00): el sesgo añade ruido y el ruido acerca los modelos entre sí.
- **El acuerdo bruto engaña:** un juez que casi siempre dice «A» coincide con las personas un 88% de las veces, porque A suele ser la mejor. El **kappa de Cohen** descuenta el acuerdo por azar y da 0,15, casi nada. Mide siempre el acuerdo con kappa, o en una muestra equilibrada.

### Rúbricas

Las instrucciones vagas («puntúa la calidad del 1 al 10») dan juicios inestables. Funciona mejor:

- **Criterios concretos y comprobables:** «menciona la dosis máxima», «no recomienda X», «cita la fuente». HealthBench (OpenAI, 2025) usa miles de rúbricas escritas por médicos, cada una con criterios específicos para su conversación.
- **Pedir el razonamiento antes del veredicto.**
- **Dar una respuesta de referencia** cuando la haya.
- **Pocos niveles** y bien definidos, mejor que escalas largas.

### Validar el juez

Antes de fiarte de un juez:

1. Junta unos cientos de ejemplos juzgados por **personas** expertas en la tarea.
2. Mide el acuerdo del juez con ellas (kappa) y entre las propias personas.
3. Mira dónde falla: ¿qué tipo de errores no ve?
4. **Vuelve a validar** si cambias el juez, la rúbrica o el tipo de modelos que juzgas.

Fiedler (2026) muestra que corregir el sesgo del juez con una calibración compartida entre los modelos comparados puede invertir el resultado de una comparación con aparente seguridad, si el juez no acierta igual con todos. Por eso hay que medir la calidad del juez para cada modelo, no solo en general.

### Clasificaciones con votos humanos

**Chatbot Arena** (LMArena) recoge comparaciones de usuarios reales entre respuestas anónimas y ordena los modelos con Bradley-Terry. Es una medida útil de preferencia general, con limitaciones conocidas: refleja lo que gusta a sus usuarios (estilo, longitud, formato), y Singh y otros (2025) señalaron que algunos laboratorios probaban muchas variantes en privado y solo publicaban la mejor.

### Ejercicios

?? Tu juez da la victoria al modelo A en el 70% de las comparaciones, pero si cambias el orden de las respuestas solo en el 50%. ¿Qué concluyes? || Que hay sesgo de posición y que A no es mejor: al compensar el orden, gana la mitad de las veces.
?? Tu modelo nuevo gana al anterior según el juez, pero sus respuestas son el doble de largas. ¿Qué haces? || Controlar la longitud: comparar con respuestas de longitud parecida, usar un índice controlado por longitud o una rúbrica que penalice el relleno. Y revisar a mano una muestra.
?? Un juez coincide con las personas en un 92%, y las personas entre sí en un 75%. ¿Es buena señal? || No necesariamente: puede que el juez acierte en lo fácil y la tarea sea ambigua. Mira kappa, el acuerdo en los casos difíciles y si la muestra está equilibrada.

### Fuentes

- Zheng y otros, [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685) (2023).
- Chiang y otros, [Chatbot Arena](https://arxiv.org/abs/2403.04132) (2024).
- Dubois y otros, [Length-Controlled AlpacaEval](https://arxiv.org/abs/2404.04475) (2024).
- Arora y otros, [HealthBench](https://arxiv.org/abs/2505.08775) (2025).
- Fiedler, [Bias and Uncertainty in LLM-as-a-Judge Estimation](https://arxiv.org/abs/2605.06939) (2026).
- Singh y otros, [The Leaderboard Illusion](https://arxiv.org/abs/2504.20879) (2025).
=====EN=====
%f Reviewed in December 2026 · scikit-learn 1.10 · References: MT-Bench, Chatbot Arena, AlpacaEval LC, HealthBench.

!! Using an LLM as a judge lets you evaluate open-ended answers at scale, but the judge has biases: it prefers the first answer, long ones and ones in its own style. They are corrected with comparisons in both orders, length control, concrete rubrics and, above all, by checking how well it agrees with people.

### Two ways to judge

- **Direct scoring:** the judge scores an answer (say, from 1 to 10) according to a rubric. It's cheap and useful for tracking a model over time, but absolute scores are not very stable.
- **Pairwise comparison:** the judge says which of two answers is better. It's more reliable, and with many comparisons all the models can be ranked with the **Bradley-Terry** model, the same one used for preferences in chapter [[pref]] and in Chatbot Arena.

Zheng et al. (2023) showed that GPT-4 as a judge agreed with people more than 80% of the time, as much as people agreed with each other. But they also documented its biases.

### The known biases

| Bias | What happens | Correction |
|---|---|---|
| **Position** | Prefers the first (or second) answer | Judge in both orders; if it changes its mind, a tie |
| **Length** | Prefers long answers even if they aren't better | Length control (as in AlpacaEval LC), rubrics that penalize padding |
| **Self-preference** | Prefers answers from its own model or style | Use judges from another family, or several |
| **Format** | Is impressed by lists and bold text | Rubrics about content; strip formatting before judging |
| **Knowledge** | Doesn't spot errors in topics it doesn't master | Give the judge the reference answer |

@@lab datos/juez.py

%ok Tested with NumPy 2.5 and scikit-learn 1.10. It's a simulation: the judge is a function with a known position bias.

@@out juez

What it shows:

- **In a single order,** with the weaker model always first, position bias hides everything: the four models look the same, when M1 is clearly the best.
- **In both orders,** the ranking comes out right and the gaps resemble the real ones, though somewhat compressed (0.79 against 1.00): the bias adds noise and noise pulls the models closer together.
- **Raw agreement is misleading:** a judge that almost always says "A" agrees with people 88% of the time, because A is usually the better one. **Cohen's kappa** discounts chance agreement and gives 0.15, almost nothing. Always measure agreement with kappa, or on a balanced sample.

### Rubrics

Vague instructions ("score the quality from 1 to 10") give unstable judgments. What works better:

- **Concrete, checkable criteria:** "mentions the maximum dose", "does not recommend X", "cites the source". HealthBench (OpenAI, 2025) uses thousands of rubrics written by doctors, each with specific criteria for its conversation.
- **Asking for the reasoning before the verdict.**
- **Giving a reference answer** when there is one.
- **Few, well-defined levels**, rather than long scales.

### Validating the judge

Before trusting a judge:

1. Gather a few hundred examples judged by **people** expert in the task.
2. Measure the judge's agreement with them (kappa) and among the people themselves.
3. Look at where it fails: what kind of errors does it miss?
4. **Validate again** if you change the judge, the rubric or the kind of models you judge.

Fiedler (2026) shows that correcting judge bias with a calibration shared across the compared models can reverse the result of a comparison with apparent confidence, if the judge isn't equally accurate on all of them. That's why you need to measure the judge's quality for each model, not just overall.

### Rankings from human votes

**Chatbot Arena** (LMArena) collects comparisons by real users between anonymous answers and ranks the models with Bradley-Terry. It's a useful measure of general preference, with known limitations: it reflects what its users like (style, length, format), and Singh et al. (2025) pointed out that some labs tested many variants privately and only published the best one.

### Exercises

?? Your judge gives model A the win in 70% of comparisons, but if you swap the order of the answers only in 50%. What do you conclude? || That there's a position bias and A isn't better: once the order is balanced, it wins half the time.
?? Your new model beats the old one according to the judge, but its answers are twice as long. What do you do? || Control for length: compare with answers of similar length, use a length-controlled index or a rubric that penalizes padding. And review a sample by hand.
?? A judge agrees with people 92% of the time, and people agree with each other 75% of the time. Is that a good sign? || Not necessarily: the judge may be right on the easy cases and the task may be ambiguous. Look at kappa, agreement on the hard cases and whether the sample is balanced.

### Sources

- Zheng et al., [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685) (2023).
- Chiang et al., [Chatbot Arena](https://arxiv.org/abs/2403.04132) (2024).
- Dubois et al., [Length-Controlled AlpacaEval](https://arxiv.org/abs/2404.04475) (2024).
- Arora et al., [HealthBench](https://arxiv.org/abs/2505.08775) (2025).
- Fiedler, [Bias and Uncertainty in LLM-as-a-Judge Estimation](https://arxiv.org/abs/2605.06939) (2026).
- Singh et al., [The Leaderboard Illusion](https://arxiv.org/abs/2504.20879) (2025).
