# La rama de anonimización explicada a fondo

Material de estudio para preparar la defensa del póster. Explica la rama
`feat/anonymization` (commit `487450a`): qué problema resuelve, cómo está organizado el
código, cómo funciona **K-means** línea a línea y, con menos profundidad, los dos
generadores preentrenados (**TabPFN** y **Qwen3-1.7B**). Al final hay resultados con
todas las gráficas disponibles, un glosario, preguntas de defensa y un esquema de guion.

> **De dónde sale cada cifra.** Todas las cifras de Cleveland salen de
> `results/experiments.csv`, de las observaciones escritas en
> `notebooks/03_anonymization.ipynb` (la ejecución de seed 42 del 7 y 8 de diciembre) o de los
> resultados de ataque y utilidad que tus compañeros añadieron después a `experiments.csv`
> en la rama `develop`. Las gráficas de `img/` son capturas de esas ejecuciones del
> notebook (el repositorio no guarda las salidas: `nbstripout` las borra) y las figuras
> finales del póster. Las dos figuras didácticas de K-means (`toy_*` y `lloyd_*`) las genera
> `docs/explicacion_anonimizacion/make_toy_figures.py` con las funciones reales del
> paquete, sobre datos inventados. Si algo no existe, se dice.

---

## Índice

1. [Contexto y objetivo](#1-contexto-y-objetivo)
2. [Mapa del código y flujo de datos](#2-mapa-del-código-y-flujo-de-datos)
3. [K-means a fondo](#3-k-means-a-fondo)
4. [MDAV, la referencia sin ML](#4-mdav-la-referencia-sin-ml)
5. [Los generadores preentrenados: TabPFN y Qwen3](#5-los-generadores-preentrenados-tabpfn-y-qwen3)
6. [Resultados: todas las gráficas y tablas](#6-resultados-todas-las-gráficas-y-tablas)
7. [Glosario](#7-glosario)
8. [Preguntas de defensa con respuesta](#8-preguntas-de-defensa-con-respuesta)
9. [Esquema para el guion del póster](#9-esquema-para-el-guion-del-póster)

---

## 1. Contexto y objetivo

### 1.1 El problema

Un hospital quiere publicar historiales para que otros investiguen, pero sin que nadie
pueda saber de quién es cada fila. Quitar el nombre no basta: hay columnas que, juntas,
identifican a una persona aunque cada una sola no lo haga. Son los
**cuasi-identificadores** (QI). En nuestro caso (`configs/data.yaml`):

```yaml
quasi_identifiers: [age, sex, trestbps, chol, fbs]
sensitive: [num]
```

- `age` (años), `sex` (0 mujer, 1 hombre), `trestbps` (tensión en reposo, mm Hg),
  `chol` (colesterol, mg/dl), `fbs` (glucosa en ayunas > 120 mg/dl, 0/1).
- **Atributo sensible**: `num`, el diagnóstico (0 sano, 1 a 4 enfermedad). Es lo que hay
  que proteger y, a la vez, lo que queremos poder predecir.

Por qué son estas cinco (decisión del 29-11 en `docs/decisions.md`): son datos que un
atacante puede conocer por otra vía (datos demográficos, una analítica rutinaria). Con las
cinco juntas, **el 100 % de los pacientes es único** en los datos originales; con solo
`age`, `sex` y `trestbps` ya lo es el 78 % (figura de la EDA, abajo). Es decir: sin
anonimizar, quien conozca esos cinco valores de una persona encuentra su fila y lee su
diagnóstico.

![Clases únicas antes de anonimizar](explicacion_anonimizacion/img/eda_clases_unicas.png)

*Figura 1 (EDA, compañeros). Porcentaje de pacientes en clases de tamaño 1, < 3, < 5 y < 10
al ir añadiendo cuasi-identificadores. Con los cinco, todos los pacientes están solos.*

### 1.2 k-anonimato

Una tabla es **k-anónima** respecto a los QI si cada combinación de valores de los QI que
aparece en ella aparece al menos k veces. Entonces quien busque a una persona por sus QI
encuentra como mínimo k filas iguales y no sabe cuál es la suya: la probabilidad de acertar
eligiendo al azar es como mucho 1/k. Usamos k = 3, 5 y 10 (`min_group_size` en
`configs/anonymization.yaml`).

### 1.3 Riesgo frente a utilidad

La profesora lo resumió así: *si solo anonimizáis, no demostráis nada*. Cada versión
publicada se evalúa por los dos lados:

- **Privacidad**: la atacamos (reidentificación, inferencia del diagnóstico, pertenencia).
- **Utilidad**: entrenamos modelos con ella y medimos si siguen prediciendo bien el
  diagnóstico de pacientes reales que nunca se publicaron.

Más privacidad suele costar utilidad. La pregunta de investigación (`docs/problem.md`) es
cuánta utilidad se pierde con una protección que resista ataques.

### 1.4 Los datos y la partición

- **Cleveland** (UCI Heart Disease): 303 pacientes, 14 columnas. Se divide 70/15/15
  estratificado por `num_bin` (seed 42): **212 train, 45 validación, 46 test**.
- **Solo se anonimiza train** (decisión 01-12). La versión publicada es el train anonimizado;
  el test original no se publica nunca y sirve de control en los ataques y para medir la
  utilidad. Así ninguna información del test se cuela en la anonimización.
- `num_bin` = 0 si `num` = 0, 1 si `num` = 1–4. Es la etiqueta binaria que se predice.
- **Ulianova** (Kaggle, enfermedad cardiovascular) es el segundo conjunto, como extra. Se
  ejecutó en la rama `ulianova-extra` con el mismo código de anonimización, 4.000 filas de
  train y 4.000 filas en cada versión publicada (sección 6.9).

### 1.5 Tres niveles de anonimización

Decisión del 03-12 (`docs/decisions.md`):

| Nivel | Método | Idea | ¿Hay k? |
| --- | --- | --- | --- |
| Básico | **K-means** (código nuestro) + **MDAV** (referencia sin ML) | Microagregación: agrupar pacientes parecidos y publicar la media del grupo | Sí |
| Medio | **TabPFN** (preentrenado) | Generar pacientes **nuevos** que imitan la distribución de train | No |
| Alto | **Qwen3-1.7B** en tres variantes (c, a, b) | Un modelo de lenguaje escribe pacientes como texto | No |

Solo el nivel básico se programa desde cero y hay que entenderlo línea a línea. Los
generadores se usan como herramienta: hay que saber qué hacen, no reimplementarlos.

---

## 2. Mapa del código y flujo de datos

### 2.1 Archivos de la rama que tocan la anonimización

| Archivo | Qué hace |
| --- | --- |
| [`configs/anonymization.yaml`](../configs/anonymization.yaml) | Métodos, valores de k, seed, parámetros de K-means, TabPFN y Qwen, carpetas de salida |
| [`configs/data.yaml`](../configs/data.yaml) | QI, columnas numéricas/categóricas, códigos válidos, descripciones para Qwen |
| [`src/anonml/anonymization/base.py`](../src/anonml/anonymization/base.py) | Piezas comunes de la microagregación: escalado, fusión de grupos pequeños, agregación (media/moda) |
| [`src/anonml/anonymization/kmeans_microagg.py`](../src/anonml/anonymization/kmeans_microagg.py) | **K-means desde cero con NumPy** (k-means++, Lloyd, varias inicializaciones) y la microagregación |
| [`src/anonml/anonymization/mdav.py`](../src/anonml/anonymization/mdav.py) | MDAV, la referencia clásica sin ML |
| [`src/anonml/anonymization/info_loss.py`](../src/anonml/anonymization/info_loss.py) | Pérdida de información (SSE, SST, IL), k observado, homogeneidad del diagnóstico |
| [`src/anonml/anonymization/synthetic.py`](../src/anonml/anonymization/synthetic.py) | TabPFN y Qwen3: generación, redondeo, validación, DCR y copias exactas, LoRA |
| [`src/anonml/anonymization/pipeline.py`](../src/anonml/anonymization/pipeline.py) | Ejecuta todos los métodos, comprueba, guarda y anota en `results/experiments.csv` |
| [`src/anonml/anonymization/analysis.py`](../src/anonml/anonymization/analysis.py) | Análisis para el notebook: antes/después, registros más deformados, efecto de la fusión, PCA |
| [`src/anonml/anonymization/plots.py`](../src/anonml/anonymization/plots.py) | Las figuras del notebook 03 |
| [`src/anonml/cli.py`](../src/anonml/cli.py) | Comando `anonml-anonymize` (definido en `pyproject.toml`) |
| [`notebooks/03_anonymization.ipynb`](../notebooks/03_anonymization.ipynb) | Lee los resultados guardados y los enseña; no anonimiza |
| `test/test_kanonymity.py`, `test_mdav.py`, `test_anonymization_analysis.py`, `test_synthetic.py`, `test_synthetic_qwen.py` | Tests (incluye ejemplos calculados a mano) |
| `docs/decisions.md` | Cada decisión de método con su razón (léelo: muchas preguntas de defensa se responden ahí) |
| `results/experiments.csv` | Una fila por ejecución (IL, DCR, copias; ataques y utilidad en `develop`) |

Comprobación hecha para este documento: los tests de anonimización que no necesitan el
archivo real (`test_kanonymity.py`, `test_mdav.py`, `test_anonymization_analysis.py`,
`test_synthetic.py`) pasan: 46 correctos y 2 saltados (los dos que necesitan
`data/raw/processed.cleveland.data`, que no se versiona).

### 2.2 Flujo de extremo a extremo

```
data/raw/processed.cleveland.data
   │  anonml-eda  (limpieza, imputación con la moda de train, split 212/45/46)
   ▼
data/processed/cleveland/train.csv   (row_id + 14 columnas + num_bin)
   │  anonml-anonymize  →  pipeline.run_anonymization
   ├── Microagregación (kmeans, mdav), una ejecución por k ∈ {3, 5, 10}
   │     1. escalar los 5 QI (z-score con media y desviación de train)
   │     2. formar grupos de ≥ k pacientes   ← lo único que cambia entre K-means y MDAV
   │     3. sustituir cada QI por la media (numéricos) o la moda (sex, fbs) del grupo
   │     4. info_loss.summarize  →  IL, k observado, tamaños, homogeneidad de num
   │     5. check_output: k observado ≥ k, mismas filas y orden, columnas no-QI intactas
   │     → data/anonymized/cleveland/<método>_k<k>.csv
   │     → results/tables/cleveland/anonymization/<método>_k<k>_groups.csv
   │     → una fila en results/experiments.csv
   └── Generadores (tabpfn, qwen_c, qwen_a, qwen_b), una sola ejecución (no hay k)
         generar → redondear como train → validar → repetir hasta 212 filas (máx. 3 intentos)
         → recalcular num_bin → copias exactas y DCR
         → data/anonymized/cleveland/<método>.csv  (sin row_id)
         → results/tables/cleveland/synthetic_summary.csv + fila en experiments.csv
   ▼
notebooks/03_anonymization.ipynb  (lee lo guardado y lo explica)
   ▼
anonml-attack / utilidad (ramas de tus compañeros, ya en develop)
```

Qué se modifica y qué no, en la microagregación: **solo los 5 QI**. `row_id`, el
diagnóstico `num` y las otras 8 columnas clínicas se copian tal cual
(`base.py:15`, comprobado en `pipeline.py:96-105`). Se conserva `row_id` para poder puntuar
el ataque (el atacante no lo usa).

### 2.3 El pipeline en detalle

`pipeline.run_anonymization` (`src/anonml/anonymization/pipeline.py:153`):

- `MICROAGGREGATION_METHODS` y `SYNTHETIC_METHODS` (líneas 54-65) son diccionarios
  nombre → función. Añadir un método es añadir una entrada.
- Solo los métodos con azar reciben la seed (`SEEDED_METHODS`, línea 69). MDAV no tiene azar,
  así que su seed queda vacía en `experiments.csv`.
- Para cada k: anonimiza, calcula métricas, **comprueba** (`check_output`, línea 96) y para
  con error si el k observado es menor que k, si se han perdido o reordenado filas o si ha
  cambiado una columna que no es QI. Es una red de seguridad: un fallo no pasa en silencio.
- `log_experiment` (línea 108) añade una fila a `results/experiments.csv`.

---

## 3. K-means a fondo

Esta es la parte que vas a defender. Primero la intuición, luego la matemática, luego el
código línea a línea y un ejemplo numérico que puedes rehacer a mano.

### 3.1 Intuición: microagregación

Imagina cada paciente como un punto en un espacio de 5 dimensiones (los 5 QI). La
microagregación:

1. junta los puntos en grupos de **al menos k** puntos **cercanos entre sí**;
2. sustituye los QI de todos los miembros de un grupo por un único valor común, el
   "centro" del grupo.

Tras el paso 2, todos los miembros de un grupo tienen exactamente los mismos QI: la tabla es
k-anónima. Y como el grupo era de pacientes parecidos, el valor común está cerca del valor
real de cada uno: se pierde poca información. Toda la gracia está en **formar grupos
compactos**, y eso es exactamente lo que optimiza K-means.

Analogía física: es como sustituir cada partícula de un sistema por el centro de masas de su
grupo. Cuanto más compacto es cada grupo (menor "momento de inercia"), menos se deforma la
distribución. De hecho, K-means llama **inercia** a lo que minimiza.

### 3.2 La matemática de K-means

Datos: n puntos x₁ … xₙ ∈ ℝᵖ (aquí n = 212, p = 5, ya escalados). Buscamos G centroides
c₁ … c_G y una asignación de cada punto a un grupo que minimicen

$$
J \;=\; \sum_{i=1}^{n} \min_{g} \lVert x_i - c_g \rVert^2
\;=\; \sum_{g=1}^{G} \sum_{i \in g} \lVert x_i - c_g \rVert^2 .
$$

J es la **inercia** (suma de cuadrados dentro de los grupos). Dos observaciones clave:

1. **Si los grupos están fijos, el mejor centroide es la media.** Derivando,
   ∂/∂c_g Σ_{i∈g} ‖xᵢ − c_g‖² = −2 Σ_{i∈g} (xᵢ − c_g) = 0 ⇒ c_g = media de los xᵢ del grupo.
   Es el mismo resultado que el centro de masas con masas iguales.
2. **Si los centroides están fijos, la mejor asignación es la del centroide más cercano.**
   Cada término min_g ‖xᵢ − c_g‖² se minimiza por separado.

**Conexión directa con la anonimización**: la pérdida de información que medimos (SSE,
sección 3.6) es la suma de ‖xᵢ − valor publicado‖². Si publicamos la media del grupo,
SSE = J. **K-means minimiza exactamente la pérdida de información de la microagregación**
(en los QI numéricos; los binarios usan la moda, ver 3.5). Por eso es la base natural del
método.

### 3.3 El algoritmo de Lloyd

Encontrar el mínimo global de J es NP-difícil, así que se usa el algoritmo de Lloyd, que
alterna las dos observaciones anteriores:

```
partir de unos centroides iniciales
repetir:
    (a) asignación:    cada punto al centroide más cercano
    (b) actualización: cada centroide a la media de sus puntos
hasta que ningún punto cambie de grupo
```

**Convergencia.** Cada paso (a) y (b) solo puede bajar J o dejarla igual (cada uno es la
solución óptima de su subproblema). Como hay un número finito de formas de repartir n puntos
en G grupos y J nunca sube, el algoritmo no puede repetir una partición con J mayor y
termina en un número finito de pasos. Pero termina en un **mínimo local**, que depende del
punto de partida. De ahí las dos defensas del código: una buena inicialización (k-means++)
y repetir varias veces (`n_init = 10`) quedándose con la menor inercia.

![Lloyd paso a paso](explicacion_anonimizacion/img/lloyd_paso_a_paso.png)

*Figura 2 (didáctica, datos inventados en 2D, funciones reales `kmeans_plus_plus` y `lloyd`).
De izquierda a derecha: centroides de k-means++, tras 1 iteración, tras 2 y al converger. La
inercia baja de 142,7 a 86,6, luego 85,6, y se queda ahí: en la tercera asignación ningún
punto cambia de grupo y el algoritmo para.*

### 3.4 Inicialización k-means++

Si los centroides iniciales caen todos en la misma zona, Lloyd acaba en un mal mínimo.
k-means++ (Arthur y Vassilvitskii, 2007) los reparte:

1. El primero, un paciente elegido al azar (uniforme).
2. Cada siguiente, un paciente elegido con probabilidad proporcional a D(x)², el cuadrado de
   la distancia de x a su centroide más cercano ya elegido. Los puntos lejanos tienen más
   probabilidad: los centroides empiezan separados.

Se sabe que con esta inicialización el valor esperado de J está a un factor O(log G) del
óptimo (resultado del mismo artículo; verifícalo antes de citarlo en el póster).

### 3.5 De K-means a microagregación k-anónima

K-means a secas no sirve para k-anonimato, por tres motivos que el código resuelve:

**(1) ¿Cuántos grupos?** Queremos grupos de unos k pacientes, así que se piden
G = ⌊n/k⌋ grupos (`n_clusters = max(1, len(df) // k)`). Con n = 212: G = 70 (k = 3),
42 (k = 5), 21 (k = 10).

**(2) K-means no garantiza tamaño mínimo.** Minimizar J no le importa que un grupo tenga 1
paciente: un paciente atípico puede quedarse solo, y J lo agradece (su error es 0). Eso
rompería el k-anonimato. Solución: **fusión** (`enforce_min_group_size`): mientras haya un
grupo con menos de k pacientes, se toma el más pequeño y se une al grupo cuyo centroide
está más cerca. Se repite porque unir dos grupos pequeños puede dar otro aún < k.

En Cleveland esto es importante, no un detalle: con k = 3 K-means crea 70 grupos y **36
tienen menos de 3 pacientes** (18 de 1 y 18 de 2; 54 pacientes en total). Tras la fusión
quedan 40 grupos de 3 a 9 pacientes; 20 vienen de fusiones y contienen 109 de los 212
pacientes (sección 6.3).

**(3) Variables en unidades distintas y variables binarias.**
- **Escalado (z-score)**: z = (x − media)/desviación, con media y desviación de train. Sin
  esto, `chol` (≈ 250, desviación ≈ 50) dominaría la distancia sobre `sex` (0/1). Tras
  escalar, cada QI tiene media 0 y varianza 1 y pesa lo mismo en la distancia.
- **Agregación**: los QI numéricos (`age`, `trestbps`, `chol`) se sustituyen por la **media**
  del grupo, en unidades reales y sin redondear. Los binarios (`sex`, `fbs`) por la **moda**,
  porque la media de 0/1 (p. ej. 0,6) no es un código válido. En caso de empate gana el
  código menor (reproducible). Para un binario, la moda es además el valor válido que
  minimiza el error cuadrático. Consecuencia: si en un grupo hay más hombres que mujeres,
  las mujeres se publican como hombres. Es una pérdida de información que se mide
  (`changed_sex`, `changed_fbs`).

¿Por qué queda garantizado el k-anonimato? Tras la fusión todos los grupos tienen ≥ k
pacientes, y todos los miembros de un grupo reciben **exactamente** los mismos 5 valores.
Por tanto cada combinación publicada aparece ≥ k veces. El código no se fía y lo comprueba
sobre la tabla publicada: `info_loss.k_anonymity` cuenta el tamaño de la clase más pequeña
de filas con QI idénticos (si dos grupos coinciden por casualidad forman una clase mayor, lo
cual es aún mejor) y `check_output` para si es menor que k.

### 3.6 Pérdida de información: SSE, SST e IL

`info_loss.py` (medida de Domingo-Ferrer y Mateo-Sanz, 2002):

$$
\mathrm{SSE} = \sum_{i}\sum_{j \in QI} (z_{ij} - \hat z_{ij})^2,\qquad
\mathrm{SST} = \sum_{i}\sum_{j \in QI} (z_{ij} - \bar z_j)^2,\qquad
\mathrm{IL} = 100\,\frac{\mathrm{SSE}}{\mathrm{SST}}\ (\%)
$$

- z son los QI originales escalados; ẑ los publicados, escalados **con la media y la
  desviación del original** (`scaled_pair`, `info_loss.py:28`).
- SST es el SSE que tendríamos si publicáramos un solo grupo con la media global de todo.
  Así **IL = 0 %** es no cambiar nada e **IL = 100 %** es tan malo como publicar solo las
  medias. Como los z tienen varianza 1 (con ddof = 0), SST = n·p exactamente
  (212 × 5 = 1060 en Cleveland).
- Además se dan: error absoluto medio de cada QI en unidades reales (`mae_age`, …),
  cuántos `sex`/`fbs` cambian, tamaños de grupo, k observado y la **homogeneidad del
  diagnóstico** en cada grupo (sección 3.10).

### 3.7 El código, función por función

Todas las rutas son relativas a `src/anonml/anonymization/`.

#### `base.py:25` – `fit_scaler` y `scale`

```python
def fit_scaler(X):
    mean = X.mean(axis=0)
    std = X.std(axis=0)                     # desviación de población (ddof=0), como StandardScaler
    std = np.where(std > 0, std, 1.0)       # columna constante: dividir por 1, no por 0
    return mean, std

def scale(X, mean, std):
    return (X - mean) / std                 # z-score columna a columna
```

Se separa "aprender" (`fit_scaler`) de "aplicar" (`scale`) para poder escalar los datos
publicados con la media y desviación del **original** al medir la pérdida.

#### `kmeans_microagg.py:36` – `nearest_centroid`

Para cada paciente, el centroide más cercano y la distancia al cuadrado. Truco:

$$\lVert x - c\rVert^2 = \lVert x\rVert^2 - 2\,x\cdot c + \lVert c\rVert^2$$

```python
c_sq = np.sum(centroids**2, axis=1)                                    # ||c||², una vez
for start in range(0, n, block_size):                                  # por bloques de filas
    block = X[start:start + block_size]
    d2 = np.sum(block**2, axis=1)[:, None] - 2 * block @ centroids.T + c_sq[None, :]
    np.maximum(d2, 0, out=d2)                                          # el redondeo puede dar -1e-16
    labels[...] = np.argmin(d2, axis=1)
```

Así todas las distancias salen de un producto de matrices (rápido). Los bloques
(`block_size = 2048`) evitan guardar la matriz n × G entera: con Ulianova completa
(n ≈ 49.000, G ≈ 16.000) serían unos 6 GB. En Cleveland no hace falta, pero el mismo código
vale para ambos.

#### `kmeans_microagg.py:61` – `kmeans_plus_plus`

```python
first = rng.integers(n)                         # 1.er centroide: paciente al azar
centroids[0] = X[first]
d2 = np.sum((X - X[first]) ** 2, axis=1)        # D(x)² de cada paciente
for i in range(1, n_clusters):
    idx = rng.choice(n, p=d2 / d2.sum())        # probabilidad ∝ D(x)²
    centroids[i] = X[idx]
    d2 = np.minimum(d2, np.sum((X - X[idx]) ** 2, axis=1))   # actualizar D(x)²
```

Caso especial (líneas 76-79): si todas las distancias son 0 (muchos duplicados) se elige al
azar uniforme, para no dividir por cero.

#### `kmeans_microagg.py:89` – `lloyd`

```python
for iteration in range(1, max_iter + 1):
    new_labels, min_d2 = nearest_centroid(X, centroids, block_size)   # (a) asignación
    if labels is not None and np.array_equal(new_labels, labels):
        converged = True                                              # nadie cambia: fin
        break
    labels = new_labels
    counts = np.bincount(labels, minlength=n_clusters)                # (b) actualización
    sums = np.column_stack([np.bincount(labels, weights=X[:, j], minlength=n_clusters)
                            for j in range(n_features)])
    non_empty = counts > 0
    centroids[non_empty] = sums[non_empty] / counts[non_empty, None]  # media de cada grupo
```

- `np.bincount(labels, weights=...)` suma los valores de cada grupo de una vez: suma / número
  = media.
- Si un grupo se queda vacío, su centroide no se mueve (y simplemente no tiene pacientes).
- Criterio de parada: la asignación no cambia (`converged = True`) o se llega a
  `max_iter = 300`. Devuelve etiquetas, centroides, inercia, número de iteraciones y si
  convergió.

#### `kmeans_microagg.py:126` – `kmeans`

```python
rng = np.random.default_rng(seed)               # un único generador: misma seed → mismo resultado
best = None
for _ in range(n_init):                         # 10 arranques distintos
    start = kmeans_plus_plus(X, n_clusters, rng)
    run = lloyd(X, start, max_iter, block_size)
    if best is None or run["inertia"] < best["inertia"]:
        best = run                              # nos quedamos con la menor inercia
return best
```

Todo el azar sale de un solo generador creado con la seed, por eso el resultado es
reproducible (test `test_same_seed_same_output`).

#### `base.py:50` – `enforce_min_group_size` (la fusión)

```python
while True:
    groups, sizes = np.unique(labels, return_counts=True)
    if sizes.min() >= k or len(groups) == 1:
        break
    small = groups[np.argmin(sizes)]                       # el grupo más pequeño (empate: etiqueta menor)
    centroids = group_centroids(X, labels)
    others = [g for g in groups if g != small]
    dists = [np.sum((centroids[g] - centroids[small]) ** 2) for g in others]
    nearest = others[int(np.argmin(dists))]                # grupo con el centroide más cercano
    labels[labels == small] = nearest                      # fusionar
return relabel_consecutive(labels)                         # renumerar 0..G-1
```

Detalles para la defensa: los centroides se recalculan en cada vuelta (los grupos cambian),
la distancia se mide en el espacio **escalado** y los empates se rompen siempre igual
(reproducible).

#### `base.py:87` – `aggregate`

```python
for col in numeric_qi:
    out[col] = df[col].groupby(groups).transform("mean")                  # media del grupo
for col in categorical_qi:
    out[col] = df[col].groupby(groups).transform(lambda s: s.mode().iloc[0])  # moda (empate: menor)
```

`transform` devuelve un valor por fila (el del grupo de esa fila), así que el resultado
tiene las mismas filas y el mismo orden que la entrada. Los valores quedan en unidades
reales (años, mm Hg, mg/dl).

#### `kmeans_microagg.py:153` – `kmeans_microaggregation` (todo junto)

```python
numeric_qi, categorical_qi = split_qi(qi, categorical)        # age, trestbps, chol | sex, fbs
X = df[qi].to_numpy(dtype=float)
mean, std = fit_scaler(X)
Z = scale(X, mean, std)                                       # 1. escalar
n_clusters = max(1, len(df) // k)                             # 2. ~k pacientes por grupo
result = kmeans(Z, n_clusters, n_init, max_iter, seed, block_size)
labels = enforce_min_group_size(Z, result["labels"], k)       #    reparar grupos < k
anonymized = aggregate(df, labels, numeric_qi, categorical_qi)  # 3. media / moda
```

Devuelve la tabla anonimizada, el grupo de cada paciente y detalles (`n_clusters`,
`n_groups_kmeans`, `n_groups_final`, inercia, iteraciones, convergencia).

#### `info_loss.py` – las métricas

- `sse`, `sst`, `il_ratio` (líneas 36-48): las fórmulas de 3.6.
- `k_anonymity` (línea 72): k observado sobre la tabla publicada.
- `sensitive_homogeneity` (línea 81): % de grupos con un único diagnóstico, número mínimo de
  diagnósticos distintos en un grupo (la "l" observada) y cuota media del diagnóstico
  mayoritario.
- `summarize` (línea 100): todo en una fila.

### 3.8 Ejemplo numérico pequeño (rehacible a mano)

Diez pacientes inventados, QI = `age`, `sex`, `chol`, k = 3 (salida real del código con
seed 42; script en `docs/explicacion_anonimizacion/make_toy_figures.py`).

| row_id | age | sex | chol | num |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 35 | 0 | 180 | 0 |
| 2 | 38 | 0 | 195 | 0 |
| 3 | 41 | 1 | 210 | 0 |
| 4 | 52 | 1 | 240 | 1 |
| 5 | 55 | 1 | 250 | 0 |
| 6 | 57 | 0 | 230 | 1 |
| 7 | 60 | 1 | 300 | 2 |
| 8 | 63 | 1 | 280 | 1 |
| 9 | 66 | 0 | 260 | 0 |
| 10 | 70 | 1 | 320 | 3 |

**Paso 1, escalado.** Medias (53,7; 0,6; 246,5), desviaciones (11,47; 0,49; 42,78). Por
ejemplo el paciente 1: z = ((35 − 53,7)/11,47; (0 − 0,6)/0,49; (180 − 246,5)/42,78) =
(−1,63; −1,22; −1,55). Observa que en `sex` un cambio de 0 a 1 equivale a 2,04 unidades
escaladas: los binarios pesan mucho en la distancia.

**Paso 2, K-means.** G = ⌊10/3⌋ = 3 grupos. Resultado: A = {1, 2, 3}, B = {4, 5, 7, 8, 10},
C = {6, 9}. C tiene 2 < 3 pacientes → fusión. Centroides escalados:
A = (−1,37; −0,54; −1,20), B = (0,55; 0,82; 0,74), C = (0,68; −1,23; −0,04).
Distancias al cuadrado desde C: a A 6,03, a B 4,78 → C se une a B.

**Paso 3, agregación.**
- Grupo {1, 2, 3}: age = (35+38+41)/3 = 38; chol = (180+195+210)/3 = 195; sex = moda(0,0,1) = 0.
- Grupo {4…10} (7 pacientes): age = 423/7 = 60,43; chol = 1880/7 = 268,57;
  sex = moda(1,1,0,1,1,0,1) = 1.

**Paso 4, pérdida.** Errores cuadráticos por paciente (escalados):
0,19; 0,00; 4,36; 0,99; 0,41; 5,07; 0,54; 0,12; 4,44; 2,14. SSE = 18,26;
SST = n·p = 10 × 3 = 30; **IL = 60,9 %**. Los tres errores grandes (pacientes 3, 6 y 9) son
los tres cambios de `sex`. k observado = 3; 50 % de los grupos tienen un solo diagnóstico
(el grupo {1, 2, 3}, todos `num` = 0: el k-anonimato no protege su diagnóstico).

![Ejemplo K-means](explicacion_anonimizacion/img/toy_kmeans_microagregacion.png)

*Figura 3. Izquierda: los 3 grupos de K-means (círculo = mujer, cuadrado = hombre); el verde
tiene 2 pacientes. Derecha: tras la fusión, 2 grupos y el valor publicado (×) de cada uno.*

Dos lecciones del ejemplo que se repiten en los datos reales: (1) la fusión crea grupos
mucho mayores que k (aquí 7), lo que aumenta la pérdida; con los mismos datos MDAV forma
grupos de 3, 3 y 4 y su IL es 49,4 %. (2) Las variables binarias dominan el error cuando la
moda cambia el valor.

### 3.9 Elección de k

k no se "aprende": es el nivel de privacidad que decides tú. Se prueban 3, 5 y 10 porque
son los valores habituales y porque así se ve la curva privacidad-utilidad: al subir k el
riesgo máximo de reidentificación (1/k) baja, pero los grupos son mayores y la pérdida
crece (sección 6.2). Con 212 pacientes, k = 10 ya da solo 13 grupos.

### 3.10 Limitaciones que conviene conocer

- **K-means no conoce k.** El número de grupos se fija en ⌊n/k⌋, pero sus tamaños salen
  libres; la fusión los repara a posteriori y produce grupos grandes (hasta 29 con k = 10).
  Por eso MDAV pierde menos con k = 3.
- **Mínimo local y una sola seed.** Se mitiga con k-means++ y 10 arranques, pero todos los
  resultados son de seed 42.
- **Binarios tratados con distancia euclídea.** Es una aproximación; funciona porque están
  escalados, pero pesan mucho.
- **k-anonimato no es l-diversidad.** Si todos los pacientes de un grupo tienen el mismo
  diagnóstico, encontrar el grupo basta para saberlo. Se mide (homogeneidad), no se impone
  (decisión 01-12).
- **Datos atípicos.** El paciente con `chol` = 564 es el más deformado en las tres
  ejecuciones (sección 6.4).

---

## 4. MDAV, la referencia sin ML

MDAV (*Maximum Distance to Average Vector*, `mdav.py`) es el algoritmo clásico de
microagregación. Construye grupos de exactamente k sin ningún modelo, empezando siempre por
los bordes de los datos (los pacientes más difíciles de agrupar):

```
mientras queden ≥ 3k pacientes sin grupo:
    c = media de los que quedan
    r = el más lejano a c        → grupo: r y sus k−1 vecinos más cercanos
    s = el más lejano a r        → grupo: s y sus k−1 vecinos más cercanos
si quedan entre 2k y 3k−1: un grupo más (el más lejano a su media y sus k−1 vecinos)
los que queden (k a 2k−1) forman el último grupo
```

Diferencias con K-means, importantes para la defensa:

| | K-means (nuestro) | MDAV |
| --- | --- | --- |
| Tipo | Aprendizaje no supervisado (optimiza J) | Heurística determinista |
| Tamaño de grupo | Libre, reparado con fusión (k…3k en Cleveland) | Siempre k…2k−1 (casi todos exactamente k) |
| Azar | Sí (seed) | No |
| Escalado y agregación | z-score, media/moda | Idénticos (se comparan solo los grupos) |

Usar el mismo escalado y la misma agregación es deliberado: la única diferencia entre los
dos es **cómo se forman los grupos**, así la comparación es justa.

---

## 5. Los generadores preentrenados: TabPFN y Qwen3

Profundidad media: qué son, cómo se usan en el repo y qué dan. La idea común (docstring de
`synthetic.py`): en vez de modificar a los pacientes reales, **aprender cómo son y generar
pacientes nuevos**. No hay grupos ni k, así que el k-anonimato no aplica: la privacidad se
mide por lo cerca que quedan los sintéticos de los reales.

### 5.1 Lo común a todos los generadores

Flujo (`generate_valid_rows`, `synthetic.py:132`):

1. El generador devuelve filas con las 14 columnas originales (sin `row_id`: no son
   pacientes reales).
2. `postprocess`: redondeo como en train (enteros donde train es entero; `oldpeak` con 1
   decimal; −0,0 → 0,0).
3. `validate`: se descarta una fila con valores vacíos, códigos inexistentes (p. ej.
   `thal` = 5) o valores absurdos (fuera del rango de train ampliado un 50 % por cada lado).
4. Se repite pidiendo solo las que faltan, hasta 212 válidas o 3 intentos.
5. `num_bin` se recalcula a partir de `num` con la regla de la EDA.

**Métricas de privacidad** (`privacy_metrics`, línea 236):

- **Copias exactas**: filas sintéticas idénticas a un paciente de train en las 14 columnas.
- **DCR** (*distance to closest record*): distancia euclídea de cada fila sintética al
  paciente real más parecido, con las 14 columnas escaladas con train. **Referencia**: la
  misma distancia de cada paciente de train al **otro** paciente de train más cercano
  (media 2,21). Un generador que no copia debería quedar en torno a la referencia; valores
  cerca de 0 indican copias o casi-copias.

### 5.2 TabPFN (nivel medio)

**Qué es.** TabPFN (Hollmann et al., *Nature* 2025) es un *transformer* preentrenado con
millones de tablas **sintéticas** generadas a partir de modelos causales aleatorios. De ese
preentrenamiento aprende a hacer inferencia en tablas pequeñas sin reentrenarse: le das la
tabla como **contexto** y predice en una sola pasada (aprendizaje *in context*). Es un
"*Prior-Data Fitted Network*" (de ahí PFN).

**Cómo genera** (modo no supervisado, `tabpfn_generate`, `synthetic.py:317`): rellena una
tabla vacía columna a columna. Cada columna se predice a partir de las ya generadas con un
clasificador TabPFN (columnas categóricas) o un regresor TabPFN (numéricas), usando los 212
pacientes de train como contexto, y se **muestrea** un valor de la distribución predicha.
Es como la regla de la cadena: p(x₁,…,x₁₄) = p(x₁)·p(x₂|x₁)·…

Parámetros (`configs/anonymization.yaml`): `n_samples` = 212 (mismo tamaño que train),
`t` = 1,0 (temperatura de muestreo: menor = menos aleatorio), `n_permutations` = 3 (promedia
3 órdenes aleatorios de columnas).

**Detalle técnico que vale la pena saber** (decisión 08-12): el clasificador de TabPFN
devuelve la **posición** de la clase (0, 1, 2…), no el código. Sin corregirlo, `thal` salía
0/1/2 en vez de 3/6/7 y en la prueba de viabilidad 0 de 20 filas eran válidas. Solución:
convertir los códigos a índices antes de ajustar (`codes_to_indices`) y volver a códigos al
final (`indices_to_codes`). Redondear al código válido más cercano habría sido un error
(el índice 1 de `thal` significa 6, no 3).

**Resultado en Cleveland**: 212 filas en 19 s (RTX 5070), 0 descartadas, 0 copias,
DCR medio 2,28 frente a 2,21 de referencia.

### 5.3 Qwen3-1.7B (nivel alto)

**Qué es.** Un modelo de lenguaje (*transformer* decodificador, 1.700 millones de
parámetros, licencia Apache 2.0) que predice el siguiente *token* de un texto. Escribe
pacientes como texto, una línea por paciente: `age is 63, sex is 1, cp is 1, ...`, que el
código vuelve a convertir en tabla (`parse_rows`, `synthetic.py:416`, con una expresión
regular). Se muestrea con temperatura 0,7, `top_p` 0,8 y `top_k` 20, 5 pacientes por
llamada, con el modo de "razonamiento" desactivado (`enable_thinking: false`) para que
escriba filas y no explicaciones.

**Tres variantes** (para medir qué pasa al darle más información de los datos reales):

| Variante | Qué ve el modelo | Pregunta que responde |
| --- | --- | --- |
| **(c)** | Solo la descripción de las 14 columnas | ¿Qué sabe el modelo "de serie" sobre pacientes cardíacos? |
| **(a)** | Lo mismo + 10 pacientes reales de ejemplo (fijos, seed 42) | ¿Copia lo que se le enseña? |
| **(b)** | Ajustado (*fine-tuning*) con LoRA sobre los 212 pacientes de train; se le pide con el prefijo `Patient record: ` | ¿Aprende la distribución o memoriza? |

Los *prompts* están fijados en `docs/decisions.md` y **no se retocan** para que salgan mejores
filas: lo que produce cada variante con un texto fijo es un resultado.

**LoRA en dos frases.** En lugar de reentrenar los 1.700 millones de pesos, se congelan y a
ciertas matrices de atención W se les suma una corrección de rango bajo:
W' = W + (α/r)·B·A, con A y B pequeñas (rango r = 16, α = 32, en `q_proj`, `k_proj`,
`v_proj`, `o_proj`). Solo se entrenan A y B (Hu et al., 2021). Entrenamiento: 3 épocas,
AdamW, lr 2·10⁻⁴, lotes de 4; en cada época los pacientes y el orden de sus columnas se
barajan para que aprenda los pacientes y no un orden. La pérdida es la entropía cruzada por
token (`train_lora`, `synthetic.py:672`).

**Resultados en Cleveland** (unos 10 minutos por variante en la RTX 5070, 212 filas, 0
descartadas): (c) DCR 2,66, 0 copias, 32 filas repetidas, poca variedad; (a) DCR 0,87,
**95 de 212 filas son copias** de 7 de los 10 ejemplos del *prompt*; (b) DCR 2,03, 0
copias, pero distribución distorsionada (83 % sanos). Detalle en 6.6–6.8.

---

## 6. Resultados: todas las gráficas y tablas

### 6.1 Ejemplos antes/después (notebook 03, sección 2)

Diez pacientes de train al azar (seed 42), edad original y publicada (captura de la
ejecución del notebook; mismas filas en ambas tablas):

| row_id | age | age publicada, k = 3 | age publicada, k = 10 |
| ---: | ---: | ---: | ---: |
| 12 | 56 | 55,1 | 56,0 |
| 41 | 40 | 42,2 | 46,8 |
| 57 | 41 | 39,2 | 45,9 |
| 78 | 48 | 48,8 | 46,8 |
| 98 | 52 | 51,0 | 59,3 |
| 135 | 55 | 54,8 | 54,6 |
| 191 | 51 | 53,4 | 49,8 |
| 239 | 42 | 42,3 | 49,8 |
| 251 | 58 | 57,2 | 59,3 |
| 298 | 45 | 45,8 | 45,9 |

Con k = 3 el cambio es de 1–3 años; con k = 10, hasta 7–8 años (paciente 239: 42 → 49,8).
En estos 10 no cambia ningún `sex` ni `fbs`; sus grupos tienen 4–8 pacientes con k = 3 y
13–29 con k = 10.

**Qué preguntar podría un profesor**: *¿por qué el paciente 12 no cambia con k = 10?*
Porque su edad ya coincide con la media de su grupo (56,0), no porque no se anonimice: los
otros QI sí cambian.

### 6.2 Pérdida de información y tamaño de grupo frente a k (sección 4)

![IL y tamaños](explicacion_anonimizacion/img/il_group_sizes.png)

*Figura 4. Izquierda: IL frente a k. Derecha: tamaño medio de grupo (línea) y rango
mínimo-máximo (sombra); la discontinua es tamaño = k.*

| Método | k | IL (%) | Grupos | Tamaño (mín–máx) | Tamaño medio |
| --- | ---: | ---: | ---: | --- | ---: |
| K-means | 3 | 9,45 | 40 | 3–9 | 5,3 |
| K-means | 5 | 12,79 | 28 | 5–16 | 7,6 |
| K-means | 10 | 24,39 | 13 | 10–29 | 16,3 |
| MDAV | 3 | 7,95 | 70 | 3–5 | 3,0 |
| MDAV | 5 | 12,24 | 42 | 5–7 | 5,0 |
| MDAV | 10 | 28,18 | 21 | 10–12 | 10,1 |

(IL y grupos: `results/experiments.csv`; rangos: observaciones del notebook; tamaño medio =
212 / grupos.) El k observado es igual a k en todas las ejecuciones.

![Distribución de tamaños](explicacion_anonimizacion/img/tamano_grupos_distribucion.png)

*Figura 5. Cuántos grupos tienen cada tamaño (discontinua: k). MDAV: casi todos exactamente
k y uno algo mayor. K-means: tamaños repartidos y algunos muy grandes.*

**Qué concluir.** La IL crece con k para ambos (más pacientes por grupo = más lejos de la
media). MDAV pierde menos con k = 3 y 5 porque sus grupos son de tamaño k; K-means pierde
menos con k = 10 (24,4 frente a 28,2 %) porque, al poder formar grupos de tamaño libre,
respeta mejor la estructura de los datos cuando los grupos son grandes.

**Preguntas probables**: *¿Por qué K-means tiene grupos mucho mayores que k?* (por la fusión,
6.3). *¿Por qué con k = 10 gana K-means?* (con grupos de 10, el forzar tamaño exacto de MDAV
obliga a mezclar pacientes lejanos; K-means junta los que están realmente cerca).

### 6.3 El efecto de la fusión (sección 5.4)

![Fusión antes y después](explicacion_anonimizacion/img/merge_antes_despues.png)

*Figura 6. Arriba: tamaños de los grupos que da K-means. Abajo: tras fusionar los menores que
k (discontinua).*

| k | Grupos K-means | De ellos < k | Grupos finales | Mayor antes → después |
| ---: | ---: | ---: | ---: | --- |
| 3 | 70 | 36 (18 de 1, 18 de 2; 54 pacientes) | 40 | 9 → 9 |
| 5 | 42 | 19 | 28 | 12 → 16 |
| 10 | 21 | 9 | 13 | 20 → 29 |

Con k = 3, 20 de los 40 grupos finales vienen de fusiones y contienen 109 de los 212
pacientes. **Mensaje**: la mitad de los grupos de K-means no cumplen k por sí solos; la
fusión no es un detalle, es lo que hace que el método sea k-anónimo, y también la razón de
sus grupos grandes.

### 6.4 Pacientes más deformados y cambios en binarios (secciones 5.1–5.3)

- El más deformado en las tres ejecuciones de K-means es `row_id` 152 (`chol` = 564, el
  máximo). Con k = 3 y 5 está en un grupo de 5 y se publica con `chol` = 426,8 (8,8 % y
  6,5 % del SSE total); con k = 10, en un grupo de 15 y `chol` = 350,6 (6,6 % del SSE).
  Un solo paciente se lleva casi una décima parte de toda la pérdida: los atípicos son el
  punto débil de la microagregación (y se conservan a propósito, decisión 29-11).
- Con k = 10, cinco de los diez pacientes más deformados están en el mismo grupo (el 10,
  de 16 pacientes).
- **Binarios**: K-means no cambia ningún `sex` ni `fbs` con k = 3 y 5. Con k = 10 cambian 5
  `sex` (de 0 a 1), todos en ese grupo 10, publicado como `sex` = 1. `fbs` no cambia nunca.
  MDAV con k = 10 cambia 14 `sex` y 6 `fbs`.
- **Error absoluto medio** (K-means, k = 3 → 10): `age` 2,55 → 4,33 años, `trestbps`
  4,91 → 7,14 mm Hg, `chol` 16,58 → 26,69 mg/dl. MDAV tiene menor error en estos tres QI
  para todo k, pero cambia más binarios.

### 6.5 Los grupos en 2D (secciones 3 y 7)

![PCA K-means](explicacion_anonimizacion/img/pca_kmeans_k3_k10.png)

*Figura 7. Los 5 QI escalados proyectados en sus 2 primeras componentes principales (PCA con
SVD de NumPy, `analysis.py:138`). Puntos: pacientes originales, color = grupo. Cruces: valor
publicado. Líneas grises: cada paciente con el valor que lo sustituye.*

PC1 y PC2 explican el 30 % y el 24 % de la varianza (54 % juntas). Con k = 10 las líneas son
mucho más largas: cada paciente se mueve más. **Cuidado al interpretarla**: es una
proyección de 5 a 2 dimensiones; grupos que parecen mezclados pueden estar separados en las
otras 3 componentes (el 46 % de la varianza que no se ve).

![PCA K-means frente a MDAV](explicacion_anonimizacion/img/pca_kmeans_vs_mdav_k3.png)

*Figura 8. K-means frente a MDAV con k = 3. MDAV tiene muchas más cruces (70 grupos frente a
40) y líneas más cortas, coherente con su menor IL para k = 3.*

### 6.6 Homogeneidad del diagnóstico (sección 6)

| | K-means k = 3 | MDAV k = 3 | K-means k = 10 | MDAV k = 10 |
| --- | ---: | ---: | ---: | ---: |
| % grupos con un solo `num` | 15 | 20 | 7,7 | 9,5 |
| % grupos con un solo `num_bin` | 25 | 34,3 | 7,7 | 9,5 |

Todas las ejecuciones tienen al menos un grupo homogéneo (l observado = 1). **Qué concluir**:
en uno de cada cuatro grupos de K-means con k = 3, encontrar el grupo es saber si el
paciente está enfermo. Es la limitación conocida del k-anonimato; el ataque de inferencia
(6.8) lo confirma.

### 6.7 Datos sintéticos (secciones 8 y 9)

#### Resumen de los cuatro generadores

| Método | Filas | Descartadas | Copias exactas | Filas repetidas | DCR medio | Tiempo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TabPFN | 212 | 0 | 0 | – | 2,28 | 19 s |
| Qwen (c) | 212 | 0 | 0 | 32 | 2,66 | 589 s |
| Qwen (a) | 212 | 0 | **95** | 142 | **0,87** | 594 s |
| Qwen (b) | 212 | 0 | 0 | 0 | 2,03 | 636 s |
| Referencia train–train | – | – | – | – | 2,21 | – |

(Fuente: `results/experiments.csv`, filas 7–10. El recuento de filas repetidas de TabPFN no
está en el registro.)

#### TabPFN: distribuciones

![TabPFN numéricas](explicacion_anonimizacion/img/tabpfn_numericas.png)

*Figura 9. Histogramas de train (relleno) y TabPFN (contorno) para las columnas numéricas.*

Las medias difieren menos de 1 unidad en todas las columnas numéricas (la mayor, `thalach`
−0,82 y `age` −0,55); la mayor diferencia de desviación es `thalach` (+1,78). Un `chol`
sintético pasa de 500 (train tiene uno de 564).

![TabPFN categóricas](explicacion_anonimizacion/img/tabpfn_categoricas.png)

*Figura 10. % de pacientes con cada código, train frente a TabPFN.*

Las mayores diferencias: `thal` (código 3: 57,1 % en train, 49,5 % en TabPFN; código 6:
5,2 % frente a 10,8 %), `num` = 0 (54,2 % frente a 49,1 %) y `slope` (−5,2 y +4,2 puntos).
El resto, menos de 4 puntos. TabPFN reproduce bien la distribución.

![TabPFN DCR](explicacion_anonimizacion/img/tabpfn_dcr.png)

*Figura 11. DCR de TabPFN (contorno) frente a la referencia train–train (relleno);
discontinuas = medianas.*

0 copias; DCR medio 2,28 frente a 2,21 (medianas 2,29 y 2,21). El sintético más cercano está a
0,55; 5 de 212 (2,4 %) están más cerca de un paciente real que el par real más cercano
(0,89). **Qué concluir**: TabPFN genera pacientes "tan distintos de los reales como los reales
lo son entre sí". No es una garantía formal, pero no hay señales de copia.

#### Qwen: distribuciones numéricas

![Qwen c numéricas](explicacion_anonimizacion/img/qwen_c_numericas.png)
![Qwen a numéricas](explicacion_anonimizacion/img/qwen_a_numericas.png)
![Qwen b numéricas](explicacion_anonimizacion/img/qwen_b_numericas.png)

*Figuras 12–14. Train frente a Qwen (c), (a) y (b), columnas numéricas.*

`age` en train va de 34 a 77; Qwen (c) de 45 a 72, (a) de 41 a 56, (b) de 42 a 67: los tres
estrechan el rango. La desviación de `chol` es menor que en train en las tres (−31,8; −23,4;
−27,7 mg/dl). Diferencias de la media de `age`: +4,7; −7,0; +1,7 años. Qwen (c) sube
`trestbps` 14,2 mm Hg de media.

#### Qwen: distribuciones categóricas

![Qwen c categóricas](explicacion_anonimizacion/img/qwen_c_categoricas.png)
![Qwen a categóricas](explicacion_anonimizacion/img/qwen_a_categoricas.png)
![Qwen b categóricas](explicacion_anonimizacion/img/qwen_b_categoricas.png)

*Figuras 15–17. Train frente a Qwen (c), (a) y (b), columnas categóricas y `num`.*

- (c): `fbs` = 1 en el 59,9 % (train 12,3 %), nunca `ca` = 3. Sin datos reales, el modelo
  "se imagina" pacientes poco realistas.
- (a): **todos** `sex` = 1 (train 68,9 %), ningún `num` = 4. Se pega a los ejemplos.
- (b): `num` = 0 en el 82,5 % (train 54,2 %), `cp` = 4 en el 78,8 % (train 49,1 %), y no
  genera nunca `cp` = 1, `fbs` = 1, `restecg` = 1, `slope` = 3, `thal` = 6, `ca` = 3 ni
  `num` = 4. Se queda con los valores más frecuentes (pierde las colas).

![Diagnóstico en sintéticos](explicacion_anonimizacion/img/num_sinteticos.png)

*Figura 18 (póster). Reparto del diagnóstico `num` en train y en cada generador.*

#### Qwen: DCR

![Qwen c DCR](explicacion_anonimizacion/img/qwen_c_dcr.png)
![Qwen a DCR](explicacion_anonimizacion/img/qwen_a_dcr.png)
![Qwen b DCR](explicacion_anonimizacion/img/qwen_b_dcr.png)

*Figuras 19–21. DCR de Qwen (c), (a) y (b) frente a la referencia.*

% de filas más cerca de un real que el par real más cercano (0,89): TabPFN 2,4; (c) 0;
(a) 56,6; (b) 0. Filas a distancia 0: solo (a), el 44,8 %. En (a), 7 de los 10 ejemplos del
*prompt* se publican al menos una vez; el más repetido (`row_id` 298) **33 veces**.

Las dos figuras que se usaron en el póster (TabPFN a la izquierda, Qwen (a) a la derecha):

![DCR TabPFN póster](explicacion_anonimizacion/img/dcr_tabpfn.png)
![DCR Qwen a póster](explicacion_anonimizacion/img/dcr_qwen_a.png)

**Qué concluir.** (c) se aleja de los reales porque no los conoce (DCR 2,66 > 2,21) y genera
pacientes poco realistas. (a) copia lo que se le muestra: enseñar datos reales en un
*prompt* es una fuga directa. (b) no copia (0 copias, DCR 2,03 algo por debajo de la
referencia) pero distorsiona la distribución.

#### LoRA de Qwen (b) (sección 9.7)

La figura de la pérdida por época no está entre las capturas guardadas; las cifras del
notebook son:

| Época | Pérdida train (orden fijo) | Pérdida validación |
| ---: | ---: | ---: |
| 1 | 0,619 | 0,623 |
| 2 | 0,612 | 0,619 |
| 3 | 0,596 | 0,608 |

La separación crece de 0,004 a 0,012: empieza a memorizar un poco, pero poco (y 0 copias
exactas lo confirma).

### 6.8 Ataques (resultados de tus compañeros, en `develop`)

No son de esta rama, pero los vas a necesitar para explicar por qué la anonimización
funciona.

**Reidentificación (*linkage*).** El atacante conoce los 5 QI reales de una persona y sabe que
está en los datos; busca las filas publicadas más cercanas y elige una al azar
(`attacks/linkage.py`).

![Linkage](explicacion_anonimizacion/img/linkage_vs_k.png)

*Figura 22. Probabilidad esperada de reidentificación frente a k; la discontinua es 1/k.*

| | Original | K-means k = 3 / 5 / 10 | MDAV k = 3 / 5 / 10 |
| --- | ---: | --- | --- |
| Reidentificación esperada | 100 % | 18,2 / 12,7 / 5,9 % | 28,9 / 16,7 / 7,6 % |
| Encuentra su grupo | 100 % | 96,2 / 95,8 / 95,3 % | 87,3 / 84,0 / 76,4 % |

K-means protege más porque sus grupos son mayores (la probabilidad es 1/tamaño del grupo,
no 1/k). Todos quedan por debajo de 1/k.

**Inferencia del diagnóstico.** Un k-NN entrenado con los datos publicados predice `num_bin`
de pacientes reales. Se compara la precisión en los pacientes publicados (miembros) con la
de los de test (no miembros); si es mayor en los miembros, los datos filtran su diagnóstico.

![Inferencia de atributo](explicacion_anonimizacion/img/attribute_inference.png)

*Figura 23. Precisión en miembros (azul) y no miembros (naranja) por versión.*

Con microagregación el atacante acierta mucho más en los publicados (64–76 %) que en el
control (41–52 %): K-means k = 3 72,2 % frente a 41,3 %. Pero ojo: el original ya muestra un
hueco (74,5 % frente a 56,5 %) y el error de la diferencia es ≈ 8 puntos. En los sintéticos
los miembros no salen peor parados.

**Pertenencia (*membership inference*) en sintéticos.**

![Membership](explicacion_anonimizacion/img/membership_auc.png)

*Figura 24. Izquierda: AUC del ataque de pertenencia (0,5 = azar). Derecha: % de filas
sintéticas más cerca de train que de test (50 % = sin memorización). Media de 5
repeticiones.*

AUC: TabPFN 0,594; (c) 0,481; (a) 0,607; (b) 0,553. Más cerca de train que de test: 56,9;
69,2; 83,6; 58,4 %. **Ojo**: el AUC de (a) es solo 0,61 aunque copia 7 personas: el ataque
promedia sobre todos y las copias se diluyen. Por eso medimos también copias y DCR.

### 6.9 Utilidad predictiva (compañeros, en `develop`)

Regresión logística y *random forest* entrenados con cada versión y evaluados en los **46
pacientes reales de test** (ROC-AUC).

![Utilidad](explicacion_anonimizacion/img/utilidad_auc_sin_dummy.png)

*Figura 25 (póster). ROC-AUC por versión; discontinua = datos originales.*

| Versión | Logística | Random forest |
| --- | ---: | ---: |
| Original | 0,949 | 0,952 |
| K-means k = 3 / 5 / 10 | 0,943 / 0,941 / 0,949 | 0,952 / 0,950 / 0,949 |
| MDAV k = 3 / 5 / 10 | 0,947 / 0,943 / 0,952 | 0,952 / 0,947 / 0,952 |
| TabPFN | 0,922 | 0,950 |
| Qwen (a) | 0,785 | 0,905 |
| Qwen (b) | 0,819 | 0,813 |
| Qwen (c) | 0,756 | 0,695 |

Otras vistas de los mismos datos:

![Utilidad completa](explicacion_anonimizacion/img/utilidad_auc_completa.png)
![Cambio de AUC](explicacion_anonimizacion/img/utilidad_cambio_auc.png)
![Barras microagregación](explicacion_anonimizacion/img/utilidad_barras_microagregacion.png)

*Figuras 26–28. Con modelo trivial (*dummy*, 0,5), cambio de AUC respecto al original con su
intervalo, y barras antes/después para la microagregación.*

**Qué concluir.** La microagregación no pierde utilidad (diferencias < 0,01). ¿Por qué, si
deforma los QI? Porque solo cambia 5 de las 13 variables predictoras y deja intactas las otras 8
(entre ellas `cp`, `thalach`, `oldpeak`, `ca` y `thal`); es una explicación plausible, no
algo que hayamos medido por separado. TabPFN casi
tampoco. Qwen cae (0,70–0,90); (a) es la mejor de las tres justamente porque copia pacientes
reales. **Advertencia**: con 46 pacientes de test, diferencias de ±0,01 no son
significativas.

### 6.10 Ulianova (extra, rama `ulianova-extra`)

Mismo código de anonimización, cuatro QI (`age`, `gender`, `height`, `weight`), 4.000
pacientes de train y cada versión de 4.000 filas (`docs/ulianova_notes.md` en esa rama).

| Versión | IL (%) | Grupos | Reidentificación |
| --- | ---: | ---: | ---: |
| Original | – | – | 92,8 % |
| K-means k = 3 / 5 / 10 | 1,24 / 2,20 / 3,97 | 840 / 486 / 244 | 20,6 / 11,6 / 5,7 % |
| MDAV k = 3 / 5 / 10 | 0,93 / 1,77 / 3,30 | 1333 / 800 / 400 | 28,9 / 16,4 / 8,0 % |

Con 4.000 pacientes la IL es mucho menor que en Cleveland (hay muchos más vecinos cercanos) y
la utilidad no cambia (ROC-AUC de la logística 0,805 en todas las microagregaciones y del *random forest* 0,807–0,808, igual que el original). Se repite el patrón:
MDAV pierde algo menos de información; K-means reidentifica menos. TabPFN mantiene la
utilidad (0,800) sin copias; Qwen (c) y (a) tienen muy poca variedad (202 y 276 filas
distintas de 4.000) y Qwen (b) copia 112 filas (2,8 %).

---

## 7. Glosario

- **Cuasi-identificador (QI)**: atributo que, combinado con otros, puede identificar a una
  persona (edad, sexo, tensión…).
- **Atributo sensible**: lo que hay que proteger (el diagnóstico `num`).
- **Clase de equivalencia**: conjunto de filas con los mismos valores de QI.
- **k-anonimato**: toda clase de equivalencia tiene al menos k filas.
- **k observado**: tamaño de la clase más pequeña en la tabla publicada.
- **l-diversidad**: cada clase tiene al menos l valores distintos del atributo sensible
  (medida aquí, no impuesta).
- **Microagregación**: agrupar en grupos de ≥ k y sustituir los QI por el centro del grupo.
- **K-means**: algoritmo de agrupamiento que minimiza la inercia (suma de distancias al
  cuadrado a los centroides).
- **Centroide**: media de los puntos de un grupo.
- **Inercia (J)**: Σ distancias al cuadrado de cada punto a su centroide.
- **Algoritmo de Lloyd**: alternar asignación al centroide más cercano y actualización a la
  media.
- **k-means++**: inicialización que elige centroides con probabilidad ∝ D(x)².
- **`n_init`**: número de arranques de K-means; se queda el de menor inercia.
- **Fusión** (`enforce_min_group_size`): unir grupos < k con el más cercano.
- **MDAV**: algoritmo clásico de microagregación sin ML, grupos de k a 2k−1.
- **z-score / estandarizar**: (x − media)/desviación.
- **SSE / SST / IL**: error cuadrático por anonimizar / variabilidad total / su cociente en %.
- **MAE**: error absoluto medio en unidades reales.
- **PCA**: proyección en las direcciones de máxima varianza (para dibujar en 2D).
- **Datos sintéticos**: filas nuevas generadas por un modelo que imita los datos reales.
- **TabPFN**: *transformer* preentrenado para tablas que aprende del contexto sin reentrenar.
- **Qwen3-1.7B**: modelo de lenguaje de 1.700 millones de parámetros.
- ***Prompt***: texto de entrada al modelo de lenguaje.
- **Temperatura / top_p / top_k**: parámetros de muestreo; más bajos = más conservador.
- **Fine-tuning / LoRA**: ajustar un modelo preentrenado; LoRA solo entrena dos matrices
  pequeñas de rango r añadidas a las capas de atención.
- **Entropía cruzada**: pérdida del modelo de lenguaje (qué probabilidad da al token
  correcto).
- **Copia exacta**: fila sintética idéntica a una real.
- **DCR**: distancia de una fila sintética al paciente real más cercano.
- **Linkage / reidentificación**: enlazar una persona conocida con su fila publicada.
- **Inferencia de atributo**: adivinar el diagnóstico de alguien a partir de sus QI.
- ***Membership inference***: adivinar si una persona estaba en los datos de entrenamiento.
- **ROC-AUC**: área bajo la curva ROC; 0,5 = azar, 1 = clasificación perfecta.
- **Seed (semilla)**: número que fija el azar para que el resultado sea reproducible.

---

## 8. Preguntas de defensa con respuesta

**Sobre K-means y la microagregación**

1. *¿Por qué K-means y no otro algoritmo de agrupamiento?*
   Porque minimiza la suma de distancias al cuadrado a la media del grupo, que es
   exactamente la pérdida de información (SSE) cuando publicamos la media. Es la base
   estándar de la microagregación y la profesora pedía agrupamiento.
2. *¿Converge siempre? ¿Al óptimo?*
   Siempre converge, porque cada paso baja o mantiene la inercia y hay un número finito de
   particiones. No al óptimo global (el problema es NP-difícil), sino a un mínimo local; por
   eso usamos k-means++ y 10 arranques.
3. *¿Cómo garantizáis el k-anonimato si K-means no controla el tamaño de los grupos?*
   Fusionando los grupos con menos de k pacientes con el más cercano, en bucle, hasta que
   todos tienen ≥ k. Después lo comprobamos en la tabla publicada y el programa para con error
   si no se cumple.
4. *¿Cuántos grupos pedís y por qué?*
   ⌊n/k⌋: 70, 42 y 21 para k = 3, 5, 10, para que el tamaño medio sea k. Tras la fusión
   quedan 40, 28 y 13.
5. *¿Por qué escaláis?*
   Para que todas las variables pesen igual en la distancia; sin escalar, el colesterol
   (cientos de mg/dl) decidiría solo los grupos.
6. *¿Qué hacéis con sexo y glucosa?*
   Moda del grupo, porque la media de 0/1 no es un valor válido. Contamos cuántos cambian:
   ninguno con k = 3 y 5 en K-means; 5 `sex` con k = 10.
7. *¿Qué mide la IL y cómo se interpreta?*
   100·SSE/SST: 0 % nada cambia, 100 % equivale a publicar solo la media global. K-means:
   9,4; 12,8; 24,4 %.
8. *¿Por qué MDAV tiene menos IL con k = 3 pero más con k = 10?*
   MDAV hace grupos de tamaño k; K-means, tras la fusión, grupos mayores (media 5,3 con
   k = 3), que deforman más. Con k = 10 el tamaño fijo de MDAV obliga a juntar pacientes
   lejanos y K-means agrupa mejor.
9. *¿Por qué no mejorar K-means para que respete el tamaño?*
   Existen variantes con restricciones de tamaño; elegimos K-means estándar + fusión por
   sencillez y porque podemos explicar cada línea. Es una mejora posible.
10. *¿Es reproducible?* Sí: todo el azar sale de un generador con seed 42; hay un test que
    lo comprueba. Limitación: solo una seed.
11. *¿Por qué solo se anonimiza train?* Para que el test (pacientes nunca publicados) sirva
    de control limpio en ataques y utilidad, sin fuga de información.

**Sobre privacidad**

12. *¿El k-anonimato protege el diagnóstico?* No. Protege la identidad. En el 25 % de los
    grupos de K-means con k = 3 todos tienen el mismo `num_bin`; el ataque de inferencia
    acierta más en los publicados.
13. *¿El riesgo de reidentificación es 1/k?* Como máximo 1/k. Medido: 18,2; 12,7; 5,9 % con
    K-means, por debajo de 1/3, 1/5, 1/10, porque los grupos suelen ser mayores que k.
14. *¿Por qué no aplica el k-anonimato a TabPFN y Qwen?* Porque no publican pacientes
    reales modificados, sino pacientes nuevos; no hay grupos. Se mide la cercanía (DCR,
    copias).
15. *¿DCR medio cercano a la referencia significa que es seguro?* No es una garantía formal:
    Qwen (a) tiene un 44,8 % de copias y aun así el AUC del ataque de pertenencia es solo
    0,61. Hay que mirar la distribución, no solo la media.

**Sobre los generadores**

16. *¿Qué es TabPFN en una frase?* Un *transformer* preentrenado con millones de tablas
    sintéticas que, con nuestros 212 pacientes como contexto, predice cada columna a partir
    de las anteriores y muestrea pacientes nuevos.
17. *¿Por qué tres variantes de Qwen?* Para separar qué sabe el modelo de serie (c), qué
    pasa si le enseñas datos reales (a) y qué pasa si lo ajustas con ellos (b).
18. *¿Qué es LoRA?* Ajustar el modelo entrenando solo dos matrices pequeñas (rango 16)
    añadidas a la atención, con los pesos originales congelados.
19. *¿Por qué no cambiasteis el *prompt* de (c) si salían pacientes raros?* Porque ajustarlo
    mirando los resultados sería afinar el método con su propio resultado; el *prompt* fijo
    es parte del método.

**Sobre resultados**

20. *¿Si la microagregación no pierde utilidad, por qué no k = 10 siempre?* Porque deforma
    más los datos (IL 24 %, cambios de sexo) y la utilidad se midió con una sola tarea y
    46 pacientes de test; otros análisis (p. ej. por edad) podrían notarlo.
21. *¿Cuál es el mejor método?* Depende del objetivo: para publicar los pacientes reales con
    garantía formal, microagregación (K-means protege más; MDAV deforma menos con k pequeño).
    Para datos sintéticos, TabPFN: no copia y mantiene la utilidad.
22. *Limitaciones.* 303 pacientes y 46 de test, una seed, DCR como indicador y no garantía,
    QI elegidos por nosotros.

---

## 9. Esquema para el guion del póster

Solo la estructura; el texto lo escribes tú. Pensado para una explicación oral corta,
siguiendo el orden de las cajas del póster.

1. **Gancho (15 s)**: "Sin nombre, con edad, sexo, tensión, colesterol y glucosa, el
   100 % de nuestros pacientes es único" → figura de la EDA.
2. **Pregunta (10 s)**: cuánta utilidad se pierde con una protección que resista ataques;
   anonimizar y atacar.
3. **Mi parte: los tres niveles (20 s)**: K-means (nuestro), TabPFN, Qwen (c, a, b); MDAV
   como referencia.
4. **K-means en tres pasos (45 s)** – el núcleo:
   - escalar los 5 QI;
   - K-means con ⌊n/k⌋ grupos (k-means++, Lloyd, 10 arranques) + fusión de grupos < k;
   - publicar media / moda → k-anónimo.
   - Frase clave: K-means minimiza exactamente la pérdida de información.
5. **Coste de subir k (20 s)**: gráfica IL + tamaños; 9,4 → 24,4 %; comparación con MDAV.
6. **Lo que protege y lo que no (20 s)**: reidentificación 100 % → < 1/k; el diagnóstico
   sigue filtrándose (homogeneidad, inferencia).
7. **Sintéticos (30 s)**: DCR TabPFN frente a Qwen (a); copias 95/212; distribución del
   diagnóstico.
8. **Utilidad (15 s)**: microagregación y TabPFN ≈ original; Qwen cae.
9. **Conclusión (15 s)**: microagregación protege identidad sin perder utilidad; TabPFN
   mejor equilibrio sintético; Qwen copia o distorsiona. Limitaciones.
10. **Preparado para preguntas**: sección 8 de este documento.
