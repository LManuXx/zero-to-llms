%f Revisado en diciembre de 2026 · PyTorch 2.16 · Referencias: FineWeb, DataComp-LM, Bouthillier y otros (2021), Madaan y otros (2024).

!! Una ablación cambia una sola cosa y deja todo lo demás igual. El problema es que el ruido (la semilla, el orden de los datos, las preguntas del examen) puede ser tan grande como el efecto que buscas. Para fiarte del resultado necesitas varias semillas, comparar por parejas, bases bien ajustadas y decidir antes qué vas a medir.

### Qué es una buena ablación

Una ablación responde a una pregunta del tipo «¿mejora el modelo si cambio X?». Para que la respuesta valga:

1. **Una sola diferencia.** Si cambias a la vez el optimizador y el learning rate, no sabrás cuál de los dos causó el efecto.
2. **El mismo presupuesto.** Mismos tokens o mismos FLOPs, y di cuál. Un modelo con más parámetros y los mismos pasos gasta más cómputo.
3. **Bases bien ajustadas.** Si la variante nueva tiene el learning rate ajustado y la base no, ganará aunque la idea no sirva (capítulo [[zopt]]).
4. **La métrica decidida antes.** Si miras diez métricas y te quedas con la que mejora, lo más probable es que hayas encontrado ruido.
5. **Varias semillas** y una estimación del ruido, como en el laboratorio de abajo.
6. **Todo registrado:** código, configuración y resultados, también los que salen mal (capítulo [[zpap]]).

### De dónde viene el ruido

Dos entrenamientos idénticos salvo la semilla no acaban igual. La semilla decide los pesos iniciales, el orden de los datos y el *dropout*, si lo hay. Dodge y otros (2020) ajustaron BERT cientos de veces cambiando solo la semilla y encontraron diferencias grandes entre ejecuciones. Bouthillier y otros (2021) mostraron que el muestreo de datos, la inicialización y la elección de hiperparámetros cambian mucho los resultados, y estudiaron con qué frecuencia las comparaciones habituales detectan mejoras que no existen.

A eso se suma el ruido de la evaluación: un examen es una muestra de preguntas, y con otra muestra la nota sería distinta (capítulo [[yest]]). Madaan y otros (2024) midieron cuánto varían los benchmarks habituales al cambiar solo la semilla de entrenamiento, y propusieron formas de reducirlo: por ejemplo, plantear las preguntas de opción múltiple (como MMLU) como tareas de completar el texto reduce la variación en modelos pequeños.

### Laboratorio: ¿mejora quitar el weight decay?

La pregunta: en nuestro GPT pequeño (`mini.py`, capítulo [[zarq]]), ¿baja la pérdida si quitamos el weight decay? Lo entrenamos 6 veces con cada valor, con las mismas 6 semillas.

@@lab research/ablacion.py

%ok Probado con PyTorch 2.16 en CPU (16 núcleos, unos 3 minutos). Necesita `mini.py` y el Quijote.

@@out ablacion

Hay dos formas de leer estos números, y dan conclusiones distintas:

- **Comparar medias y desviaciones:** 1,9655 ± 0,0138 frente a 1,9500 ± 0,0140. La diferencia (0,015) es del mismo tamaño que la variación entre semillas, y los intervalos se solapan. Con este análisis dirías «no está claro».
- **Comparar por parejas:** con la misma semilla, los dos modelos empiezan con los mismos pesos y ven los datos en el mismo orden. Las diferencias por semilla van de −0,014 a −0,018: el ruido de la semilla afecta casi igual a las dos variantes y se cancela al restar. La prueba t por parejas da p < 0,001 y quitar el weight decay gana en las 6 semillas.

La segunda lectura es la correcta: el diseño por parejas detecta efectos mucho más pequeños que el ruido entre semillas.

!n Ojo con lo que se concluye. El resultado dice que, **en esta configuración** (500 pasos, este learning rate y este programa), quitar el weight decay ayuda. No dice que el weight decay sea malo en general: su efecto depende de la duración del entrenamiento, del learning rate y del programa, y en entrenamientos largos suele ayudar. Una ablación responde a la pregunta exacta que hiciste, no a una más general.

### Cuántas semillas hacen falta

Con una estimación del ruido puedes calcular cuántas semillas necesitas antes de gastar el cómputo. Para detectar una diferencia δ con un 80% de probabilidad y un nivel de significación del 5%, una aproximación habitual es:

$$ por parejas: n ≈ (2,8 · σd / δ)²
$$ sin parejas: n ≈ 2 · (2,8 · σ / δ)² ejecuciones por variante

donde σd es la desviación de las diferencias por semilla y σ la de cada variante (2,8 ≈ 1,96 + 0,84). Con los números del laboratorio (σd ≈ 0,0015, σ ≈ 0,014), para detectar una diferencia de 0,005:

- por parejas: n ≈ 0,7, es decir, 2 o 3 semillas bastan;
- sin parejas: n ≈ 120 ejecuciones por variante.

La fórmula usa la distribución normal y con muy pocas semillas se queda corta, pero el orden de magnitud es lo que importa: emparejar ahorra muchísimo cómputo.

### Pequeño antes que grande

Las ablaciones se hacen en modelos más pequeños que el final, porque son muchas. La pregunta es si lo que gana en pequeño sigue ganando en grande:

- **FineWeb** comparó sus filtros entrenando modelos de 1.820 millones de parámetros con unos 28.000 millones de tokens, y confirmó los pasos importantes con entrenamientos más largos, de 350.000 millones.
- Para comparar, eligieron exámenes con **señal temprana:** que ya distinguen bien en modelos pequeños, que varían poco al cambiar la muestra de datos y cuya nota sube de forma regular durante el entrenamiento. Un examen que a esa escala da notas cercanas al azar no sirve para decidir nada (capítulo [[yest]]).
- **DataComp-LM** organiza sus comparaciones de datos en varias escalas para comprobar que el orden se mantiene al crecer.
- Con las **leyes de escala** (capítulo [[zesc]]) puedes ir más allá: medir la mejora en varios tamaños y ver si crece, se mantiene o desaparece.

!e Un caso típico: una idea mejora la pérdida un 2% en un modelo de 20 millones y un 0,5% en uno de 100 millones. La tendencia sugiere que a 1.000 millones no aportará nada. Esa información vale tanto como un resultado positivo.

### Errores frecuentes

- **Muchas comparaciones a la vez.** Si pruebas 20 variantes sin efecto real con un umbral de p < 0,05, de media una saldrá «significativa» por azar. Corrige el umbral (por ejemplo, divídelo entre el número de comparaciones) o confirma con semillas nuevas.
- **Parar cuando sale bien.** Ir añadiendo semillas hasta que p baje de 0,05 hace que el valor de p deje de significar lo que dice. Decide el número de semillas antes.
- **Mirar la curva y no el final.** Dos curvas pueden cruzarse; compara en el punto que decidiste de antemano, normalmente al final.
- **Una base vieja.** Comparar contra una base de hace meses, con otro código o datos, mezcla tu cambio con todos los demás.

### Ejercicios

?? En el laboratorio, la diferencia media entre variantes (0,015) es casi igual a la desviación entre semillas (0,014). ¿Por qué aun así el resultado es claro? || Porque la comparación es por parejas: con la misma semilla, las dos variantes comparten pesos iniciales y orden de datos, y ese ruido se cancela al restar. La desviación de las diferencias es solo 0,0015, diez veces menor que el efecto.
?? Pruebas 10 ideas, cada una con 2 semillas, y te quedas con la que más mejora. ¿Qué haces antes de anunciarla? || Repetirla con semillas nuevas que no hayas usado para elegir. Al quedarte con la mejor de 10, es probable que parte de su ventaja sea suerte, y solo una medida nueva lo dice.
?? Cambia `ablacion.py` para comparar el weight decay con 2.000 pasos en lugar de 500. ¿Esperas el mismo resultado? || No necesariamente: el weight decay actúa poco a poco, y su efecto depende de la duración y del programa del learning rate. Es justo el tipo de resultado que cambia con la configuración, y la única forma de saberlo es medirlo.

### Fuentes

- Dodge y otros, [Fine-Tuning Pretrained Language Models: Weight Initializations, Data Orders, and Early Stopping](https://arxiv.org/abs/2002.06305) (2020).
- Bouthillier y otros, [Accounting for Variance in Machine Learning Benchmarks](https://arxiv.org/abs/2103.03098) (2021).
- Madaan y otros, [Quantifying Variance in Evaluation Benchmarks](https://arxiv.org/abs/2406.10229) (2024).
- Miller, [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640) (2024).
- Penedo y otros, [FineWeb: decanting the web for the finest text data at scale](https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1) (2024).
- Li y otros, [DataComp-LM](https://arxiv.org/abs/2406.11794) (2024).
=====EN=====
%f Reviewed in December 2026 · PyTorch 2.16 · References: FineWeb, DataComp-LM, Bouthillier et al. (2021), Madaan et al. (2024).

!! An ablation changes a single thing and leaves everything else the same. The problem is that the noise (the seed, the data order, the benchmark's questions) can be as large as the effect you're looking for. To trust the result you need several seeds, paired comparisons, well-tuned baselines, and to decide beforehand what you'll measure.

### What makes a good ablation

An ablation answers a question like "does the model improve if I change X?". For the answer to count:

1. **A single difference.** If you change the optimizer and the learning rate at once, you won't know which of the two caused the effect.
2. **The same budget.** Same tokens or same FLOPs, and say which. A model with more parameters and the same steps spends more compute.
3. **Well-tuned baselines.** If the new variant has a tuned learning rate and the baseline doesn't, it will win even if the idea is useless (chapter [[zopt]]).
4. **The metric decided beforehand.** If you look at ten metrics and keep the one that improves, you have most likely found noise.
5. **Several seeds** and an estimate of the noise, as in the lab below.
6. **Everything logged:** code, configuration and results, including the ones that go badly (chapter [[zpap]]).

### Where the noise comes from

Two training runs identical except for the seed don't end the same. The seed decides the initial weights, the data order and dropout, if there is any. Dodge et al. (2020) fine-tuned BERT hundreds of times changing only the seed and found large differences between runs. Bouthillier et al. (2021) showed that data sampling, initialization and hyperparameter choice change results markedly, and studied how often common comparison methods detect improvements that don't exist.

On top of that comes evaluation noise: a benchmark is a sample of questions, and with another sample the score would be different (chapter [[yest]]). Madaan et al. (2024) measured how much common benchmarks vary when only the training seed changes, and proposed ways to reduce it: for example, framing multiple-choice questions (like MMLU) as text-completion tasks reduces variance in smaller models.

### Lab: does removing weight decay help?

The question: in our small GPT (`mini.py`, chapter [[zarq]]), does the loss go down if we remove weight decay? We train it 6 times with each value, with the same 6 seeds.

@@lab research/ablacion.py

%ok Tested with PyTorch 2.16 on CPU (16 cores, about 3 minutes). It needs `mini.py` and the Quijote.

@@out ablacion

There are two ways to read these numbers, and they lead to different conclusions:

- **Comparing means and standard deviations:** 1.9655 ± 0.0138 versus 1.9500 ± 0.0140. The difference (0.015) is the same size as the variation across seeds, and the intervals overlap. With this analysis you'd say "it's unclear".
- **Comparing in pairs:** with the same seed, both models start with the same weights and see the data in the same order. The per-seed differences range from −0.014 to −0.018: the seed's noise affects both variants almost equally and cancels out when subtracting. The paired t-test gives p < 0.001 and removing weight decay wins on all 6 seeds.

The second reading is the right one: the paired design detects effects much smaller than the noise between seeds.

!n Be careful about what you conclude. The result says that, **in this configuration** (500 steps, this learning rate and this schedule), removing weight decay helps. It doesn't say weight decay is bad in general: its effect depends on training length, learning rate and schedule, and in long runs it usually helps. An ablation answers the exact question you asked, not a more general one.

### How many seeds you need

With an estimate of the noise you can work out how many seeds you need before spending the compute. To detect a difference δ with 80% probability at a 5% significance level, a common approximation is:

$$ paired: n ≈ (2.8 · σd / δ)²
$$ unpaired: n ≈ 2 · (2.8 · σ / δ)² runs per variant

where σd is the standard deviation of the per-seed differences and σ that of each variant (2.8 ≈ 1.96 + 0.84). With the lab's numbers (σd ≈ 0.0015, σ ≈ 0.014), to detect a difference of 0.005:

- paired: n ≈ 0.7, so 2 or 3 seeds are enough;
- unpaired: n ≈ 120 runs per variant.

The formula uses the normal distribution and falls short with very few seeds, but the order of magnitude is what matters: pairing saves a huge amount of compute.

### Small before big

Ablations are done on models smaller than the final one, because there are many of them. The question is whether what wins small still wins big:

- **FineWeb** compared its filters by training 1.82-billion-parameter models on about 28 billion tokens, and confirmed the important steps with longer runs of 350 billion.
- To compare, they chose benchmarks with **early signal:** ones that already discriminate well in small models, vary little when the data sample changes, and whose score rises steadily during training. A benchmark that gives near-chance scores at that scale is useless for deciding anything (chapter [[yest]]).
- **DataComp-LM** organizes its data comparisons at several scales to check that the ranking holds as things grow.
- With **scaling laws** (chapter [[zesc]]) you can go further: measure the improvement at several sizes and see whether it grows, holds or disappears.

!e A typical case: an idea improves the loss by 2% in a 20-million model and by 0.5% in a 100-million one. The trend suggests that at 1 billion it won't add anything. That information is worth as much as a positive result.

### Common mistakes

- **Many comparisons at once.** If you test 20 variants with no real effect at a p < 0.05 threshold, on average one will come out "significant" by chance. Correct the threshold (for example, divide it by the number of comparisons) or confirm with new seeds.
- **Stopping when it looks good.** Adding seeds until p drops below 0.05 makes the p-value stop meaning what it says. Decide the number of seeds beforehand.
- **Looking at the curve instead of the end.** Two curves can cross; compare at the point you chose in advance, usually the end.
- **A stale baseline.** Comparing against a baseline from months ago, with different code or data, mixes your change with all the others.

### Exercises

?? In the lab, the mean difference between variants (0.015) is almost equal to the standard deviation across seeds (0.014). Why is the result still clear? || Because the comparison is paired: with the same seed, both variants share initial weights and data order, and that noise cancels when subtracting. The standard deviation of the differences is only 0.0015, ten times smaller than the effect.
?? You test 10 ideas, each with 2 seeds, and keep the one that improves most. What do you do before announcing it? || Repeat it with new seeds you didn't use to choose. When you keep the best of 10, part of its advantage is probably luck, and only a fresh measurement can tell.
?? Change `ablacion.py` to compare weight decay with 2,000 steps instead of 500. Do you expect the same result? || Not necessarily: weight decay acts gradually, and its effect depends on training length and the learning-rate schedule. That's exactly the kind of result that changes with the configuration, and the only way to know is to measure it.

### Sources

- Dodge et al., [Fine-Tuning Pretrained Language Models: Weight Initializations, Data Orders, and Early Stopping](https://arxiv.org/abs/2002.06305) (2020).
- Bouthillier et al., [Accounting for Variance in Machine Learning Benchmarks](https://arxiv.org/abs/2103.03098) (2021).
- Madaan et al., [Quantifying Variance in Evaluation Benchmarks](https://arxiv.org/abs/2406.10229) (2024).
- Miller, [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640) (2024).
- Penedo et al., [FineWeb: decanting the web for the finest text data at scale](https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1) (2024).
- Li et al., [DataComp-LM](https://arxiv.org/abs/2406.11794) (2024).
