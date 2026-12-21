# Conjuntos de datos

Este repositorio **no contiene los textos** de los corpus: describe cada uno y permite obtenerlo de su
fuente original. El paso 01 descarga los archivos y comprueba su suma SHA-256
(`datos/brutos/SHA256SUMS`); el paso 02 genera las tablas de trabajo, que se comprueban con
`datos/preparados/SHA256SUMS`. Quien los use debe respetar la licencia de cada corpus.

## Resumen

Rasgos medidos tras la limpieza y la vectorización (`resultados/rasgos.csv`).

| Corpus | Documentos | Temas | Palabras (mediana) | Vocabulario | Tema mayor / menor | Licencia |
|---|---|---|---|---|---|---|
| Wikinews | 800 | 8 | 214 | 11 684 | 12,5 % / 12,5 % | CC BY 2.5 |
| SIB-200 | 1 002 | 7 | 24 | 2 302 | 25,1 % / 8,3 % | CC BY-SA 4.0 |
| MLSUM | 109 757 | 8 | 692 | 20 000 | 21,0 % / 2,1 % | Investigación no comercial |
| MLSUM-10k | 10 000 | 8 | 692 | 20 000 | 21,0 % / 2,0 % | La de MLSUM |

Las tablas preparadas tienen tres columnas: `id`, `texto` y `tema` (clasificación de referencia).

## Wikinews

- **Qué es:** Spanish Wikinews Clustering, variante p2p: título y entrada de noticias de Wikinoticias.
- **Fuente:** <https://huggingface.co/datasets/ClementeH/SpanishWikinewsClustering>
- **Cita:** Henríquez, C. (2026). *Spanish Wikinews Clustering*. Hugging Face.
- **Preparación:** se usa completo.
- **Temas (100 documentos cada uno):** Arte, cultura y entretenimiento; Ciencia y tecnología;
  Deportes; Desastres y accidentes; Economía y Negocios; Judicial; Política; Sociedad.

## SIB-200

- **Qué es:** oraciones de FLORES-200 clasificadas por tema; subconjunto en español (`spa_Latn`).
- **Fuente:** <https://huggingface.co/datasets/Davlan/sib200>
- **Cita:** Adelani, D. I. et al. (2024). *SIB-200*. EACL 2024.
  <https://doi.org/10.18653/v1/2024.eacl-long.14>
- **Preparación:** se unen las tres particiones (1 004 oraciones). Dos quedan sin términos útiles tras
  la limpieza y se excluyen.

| Tema | Documentos |
|---|---|
| science/technology | 252 |
| travel | 198 |
| politics | 146 |
| sports | 122 |
| health | 110 |
| entertainment | 93 |
| geography | 83 |

## MLSUM y MLSUM-10k

- **Qué es:** parte en español de MLSUM: noticias de El País.
- **Fuente:** <https://gitlab.lip6.fr/scialom/mlsum_data>
- **Cita:** Scialom, T. et al. (2020). *MLSUM: The Multilingual Summarization Corpus*. EMNLP 2020.
  <https://doi.org/10.18653/v1/2020.emnlp-main.647>
- **Preparación:** el texto es el título seguido del cuerpo. Se conservan solo las secciones de la
  tabla, porque el campo original es la sección de la URL y mezcla temas con formatos y ediciones
  regionales. Las noticias repetidas se eliminan por su URL.
- **MLSUM-10k:** muestra aleatoria simple de 10 000 noticias (semilla 42), tomada sin consultar los
  temas. Es el corpus con el que se evalúan las medidas; el completo se usa solo para medir el costo.

| Tema | Sección original | MLSUM | MLSUM-10k |
|---|---|---|---|
| cultura | cultura actualidad | 23 009 | 2 100 |
| política | politica actualidad | 21 579 | 2 003 |
| economía | economia actualidad | 20 660 | 1 885 |
| internacional | internacional actualidad | 18 410 | 1 645 |
| deportes | deportes actualidad | 15 336 | 1 403 |
| sociedad | sociedad actualidad | 6 184 | 554 |
| ciencia | elpais ciencia | 2 316 | 203 |
| tecnología | tecnologia actualidad | 2 263 | 207 |

## Uso de las etiquetas

Los temas de referencia se usan solo para medir la calidad de las particiones y el desbalance. No
intervienen en el agrupamiento ni en el cálculo de las medidas de estabilidad.

Las direcciones exactas de los archivos están en `config/corpus.toml` y las reglas de preparación, en
`config/preparacion.toml`.
