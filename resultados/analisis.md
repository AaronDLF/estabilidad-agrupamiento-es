# Análisis (paso 05)

## Correlación de Spearman con la calidad externa

### ARI

| Medida | mlsum10k | sib200 | wikinews |
|---|---|---|---|
| Fuerza de predicción | 0.03 [-0.57, 0.69] | -0.59 [-0.88, -0.07] | -0.19 [-0.70, 0.45] |
| Jaccard (media ponderada) | 0.09 [-0.50, 0.71] | -0.57 [-0.85, -0.06] | -0.12 [-0.62, 0.53] |
| Semilla (R=5) | 0.09 [-0.54, 0.77] | 0.41 [-0.18, 0.85] | -0.15 [-0.66, 0.47] |
| Submuestreo (rho=0.4) | 0.16 [-0.45, 0.80] | 0.46 [-0.10, 0.82] | 0.01 [-0.58, 0.63] |

### AMI

| Medida | mlsum10k | sib200 | wikinews |
|---|---|---|---|
| Fuerza de predicción | -0.19 [-0.74, 0.55] | -0.84 [-0.98, -0.47] | 0.20 [-0.41, 0.77] |
| Jaccard (media ponderada) | -0.09 [-0.65, 0.63] | -0.83 [-0.97, -0.47] | 0.30 [-0.33, 0.84] |
| Semilla (R=5) | -0.16 [-0.72, 0.61] | 0.26 [-0.40, 0.80] | 0.24 [-0.39, 0.80] |
| Submuestreo (rho=0.4) | -0.01 [-0.59, 0.73] | 0.56 [-0.04, 0.90] | -0.27 [-0.78, 0.35] |

## Friedman entre corpus (complementario)

calidad  corpus  chi2        p  p_exacto  rango_medio: Fuerza de predicción  rango_medio: Jaccard (media ponderada)  rango_medio: Semilla (R=5)  rango_medio: Submuestreo (rho=0.4)
    ARI       3   8.2 0.042054  0.017361                           4.000000                                2.333333                    2.666667                                 1.0
    AMI       3   3.4 0.333965  0.446181                           3.666667                                2.000000                    2.333333                                 2.0

## Diferencia absoluta entre R=5 y R=20

          media_abs   max_abs
corpus                       
mlsum10k   0.044445  0.181380
sib200     0.012965  0.061773
wikinews   0.025764  0.093449
