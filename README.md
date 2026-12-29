# Experimento: estabilidad sin etiquetas en el agrupamiento de textos en español

Código y datos del experimento del artículo *Semilla o perturbación de los datos: comparación de
medidas de estabilidad sin etiquetas para diagnosticar el agrupamiento de textos libres en
español*.

El experimento usa clusterpipe como biblioteca: la limpieza del texto, la representación TF-IDF,
la selección de k y k-means se toman de clusterpipe sin modificarlas. Así, la configuración
evaluada coincide con la que la herramienta usa por defecto (la *configuración de partida* del
artículo).

## Requisitos

- [uv](https://docs.astral.sh/uv/). uv instala Python 3.12 si no está disponible.
- Solo para los pasos 03, 04 y 06: acceso por SSH al repositorio de clusterpipe en GitHub, que es
  privado. Se puede solicitar al autor.

## Qué se puede reproducir sin clusterpipe

| Parte | Pasos | Requiere clusterpipe |
|---|---|---|
| Descargar, verificar y preparar los corpus | 01, 02 | No |
| Análisis estadístico y figura, a partir de `resultados/medidas.csv` | 05, 08 | No |
| Recalcular los rasgos, las medidas y el costo | 03, 04, 06 | Sí |
| Referencia sin estructura y diagnóstico de la fuerza de predicción | 09, 10 | Sí |

## Reproducir

Todo se ejecuta desde este directorio:

```sh
uv sync                          # crea .venv con las versiones exactas de uv.lock, sin clusterpipe
uv run pasos/p01_descargar.py    # descarga los corpus y verifica sus sumas SHA-256
uv run pasos/p02_preparar.py     # tabla id/texto/tema por corpus
uv run --group medidas pasos/p03_rasgos.py    # rasgos de los corpus (Sección 2.3 del artículo)
uv run --group medidas pasos/p04_medidas.py   # medidas de estabilidad y calidad externa por corpus y k
uv run pasos/p05_analisis.py     # correlaciones, Friedman (p aproximado y exacto) y error de R = 5
uv run --group medidas pasos/p06_costo.py     # costo de cada medida según el número de documentos
uv run pasos/p08_figura.py       # figura de las medidas y el ARI según k (requiere pdflatex)
uv run --group medidas pasos/p09_referencia_nula.py         # medidas en 20 matrices aleatorizadas
uv run --group medidas pasos/p10_diagnostico_prediccion.py  # por qué la fuerza de predicción sube sin estructura
```

Tiempos aproximados en un equipo con 8 núcleos físicos (16 hilos): los pasos 01 a 03 tardan minutos (casi todo es
la descarga de MLSUM, 1,3 GB, y la limpieza de sus 110 000 noticias). El paso 04 tardó 6 h 4 min (364 min) y
usa todos los núcleos (`[ejecucion].procesos`); casi todo el tiempo es MLSUM-10k con k altos. Cada
combinación de corpus y k se guarda al terminar en `resultados/parciales/` con una huella de la
configuración y de los datos; si se interrumpe, al relanzarlo solo calcula las que faltan. El paso 06 tarda del orden de
media hora a una hora y debe ejecutarse sin otros procesos pesados, porque mide tiempos.

El paso 06 fija el algoritmo con `[costo].algoritmo`. Con `"normal"` (valor por defecto) todos los
ajustes usan k-means completo y el resultado va a `resultados/costo.csv`: es la comparación
principal. Con `"clusterpipe"` reproduce el comportamiento de la herramienta, que pasa a minibatch
cuando un ajuste tiene más de 50 000 filas, y escribe `resultados/costo_clusterpipe.csv`. Como el
umbral se aplica a las filas de cada ajuste, con n = 100 000 la semilla y Jaccard usan minibatch y
la fuerza de predicción y el submuestreo no, por eso no se mezclan las dos tablas.

El paso 09 aleatoriza la presencia de términos de Wikinews y SIB-200 conservando los totales por
documento y por término (`config/referencia_nula.toml`), repite las medidas y las compara con las
reales. Tardó 50 min con 16 procesos y también guarda resultados parciales. El paso 10 tarda segundos.

Cada paso solo lee lo que produjo el anterior. Se puede repetir sin efectos laterales.

## Qué fija la reproducibilidad

| Elemento | Dónde queda fijado |
|---|---|
| Versión de Python | `.python-version` (3.12) |
| Versión de clusterpipe | `pyproject.toml` → `[tool.uv.sources]`, commit `5498530` (v0.3.1) |
| Resto de dependencias | `uv.lock` |
| Fuentes de datos | `config/corpus.toml` (URL, licencia y referencia de cada corpus) |
| Contenido de los datos descargados | `datos/brutos/SHA256SUMS` |
| Reglas de preparación | `config/preparacion.toml` |
| Parámetros de las medidas (R, B, ρ, semillas) | `config/estabilidad.toml` |
| Contenido de los datos preparados | `datos/preparados/SHA256SUMS` |

Si una fuente cambia su contenido, el paso 01 se detiene con un error de suma distinta en lugar de
continuar con datos diferentes. Para comprobar los archivos sin `uv`:
`cd datos/brutos && sha256sum -c SHA256SUMS`.

## Estructura

```
config/        fuentes de los corpus y reglas de preparación (declarativas)
pasos/         un script por paso, numerados en orden de ejecución; comun.py tiene las utilidades
datos/brutos/      archivos descargados (se regeneran con el paso 01; solo SHA256SUMS se versiona)
datos/preparados/  tablas por corpus (se regeneran con el paso 02; solo SHA256SUMS se versiona)
resultados/    salidas de cada paso (tablas CSV y Markdown)
```

## Corpus

Los corpus no se redistribuyen aquí: el paso 01 los descarga de su fuente original. El detalle de
cada fuente está en [DATOS.md](DATOS.md).

| Corpus | Fuente | Licencia |
|---|---|---|
| Wikinews | Spanish Wikinews Clustering, variante p2p (título + entrada) | CC BY 2.5 |
| SIB-200 | Subconjunto `spa_Latn` de SIB-200, particiones unidas | CC BY-SA 4.0 |
| MLSUM | Parte en español de MLSUM (El País), secciones temáticas | Investigación no comercial |

Las clasificaciones de referencia se usan solo para evaluar. Ninguna medida de estabilidad las
utiliza para calcularse.

### Regla de preparación de MLSUM

En MLSUM, el campo `topic` no es un tema: es la sección de la URL de El País (212 valores). Mezcla
temas con formatos (opinión, álbumes, vídeos, blogs), ediciones regionales y una sección en inglés.
Por eso se conservan solo las secciones de noticias de actualidad de cada tema: `politica
actualidad`, `economia actualidad`, `cultura actualidad`, `sociedad actualidad`, `internacional
actualidad`, `deportes actualidad` y `tecnologia actualidad`. Ciencia no tiene sección de
actualidad, así que se usa `elpais ciencia`. Todo lo demás se descarta. El texto es el título
seguido del cuerpo de la noticia. Si una noticia aparece en más de una partición de MLSUM, se
conserva una sola vez (se identifica por su URL). Resultado: 109 757 noticias en 8 temas. La regla
exacta está en `config/preparacion.toml`.

## Estado

- Corpus de evaluación: Wikinews, SIB-200 y MLSUM-10k, una muestra aleatoria de 10 000 noticias de
  MLSUM (`[mlsum_muestra]` en `config/preparacion.toml`). El corpus MLSUM completo se usa solo en el
  paso 06.
- Parámetros (Sección 2.4 del artículo), en `config/estabilidad.toml`: R = 5 con comprobación
  R = 20, B = 100, ρ = 0,4 con sensibilidad 0,1–0,8, k de 2 a 2K, ARI con AMI como control,
  Spearman con intervalo bootstrap y Friedman complementario, costo con k = 8, un hilo y k-means completo.

## Licencia y cita

El código, la configuración, la documentación y las tablas de resultados se publican con licencia
[MIT](LICENSE). La licencia no cubre los corpus, que conservan la suya (ver [DATOS.md](DATOS.md)), ni
clusterpipe, que es un repositorio privado. Para citar este trabajo, use los datos de
[CITATION.cff](CITATION.cff).
