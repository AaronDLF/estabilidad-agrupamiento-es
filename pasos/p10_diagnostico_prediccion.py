"""Paso 10: por qué la fuerza de predicción puede ser alta en datos sin estructura.

Compara la matriz real con la primera réplica del paso 09. En cada división en mitades registra la
proporción de documentos de prueba que recibe el centroide de entrenamiento más frecuente, la del
mayor grupo propio de la mitad de prueba, la fuerza de predicción y el ARI entre ambas particiones.

Salida: resultados/nula_diagnostico_prediccion.csv (medias por corpus, k y tipo de datos).

    uv run --group medidas pasos/p10_diagnostico_prediccion.py
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from comun import PREPARADOS, RESULTADOS, leer_config, vectorizar, verificar
from p04_medidas import ajustar
from p09_referencia_nula import aleatorizar, descomponer


def division(nombre, datos, X, k, semilla, cfg) -> dict:
    with threadpool_limits(1):
        n = X.shape[0]
        perm = np.random.default_rng(semilla).permutation(n)
        entrenamiento, prueba = np.sort(perm[: n // 2]), np.sort(perm[n // 2 :])
        propias = ajustar(X[prueba], k, semilla, cfg).labels_
        predichas = ajustar(X[entrenamiento], k, semilla, cfg).predict(X[prueba])
    proporciones = []
    for j in range(k):
        cuentas = np.bincount(predichas[propias == j])
        nj = cuentas.sum()
        if nj > 1:
            proporciones.append((cuentas * (cuentas - 1)).sum() / (nj * (nj - 1)))
    return {"corpus": nombre, "k": k, "datos": datos,
            "mayor_predicho": np.bincount(predichas).max() / prueba.size,
            "mayor_propio": np.bincount(propias).max() / prueba.size,
            "fuerza_prediccion": min(proporciones),
            "ari": adjusted_rand_score(propias, predichas)}


def main() -> None:
    verificar(PREPARADOS)
    P, N = leer_config("estabilidad"), leer_config("referencia_nula")
    elegidos = pd.read_csv(RESULTADOS / "k_configuracion.csv").set_index("corpus")
    tareas = []
    for nombre in N["corpus"]:
        df = pd.read_parquet(PREPARADOS / f"{nombre}.parquet")
        v = vectorizar(df)
        X, cfg = v["X"].tocsr(), v["cfg"]
        F, idf = descomponer(X, len(df))
        rng = np.random.default_rng([N["semilla"], 0])
        Y = aleatorizar(F, idf, N["intercambios_por_documento"] * X.shape[0], rng)
        for datos, Z in (("real", X), ("aleatorizada", Y)):
            for k in (2, int(elegidos.loc[nombre, "k_configuracion"])):
                for m in range(P["datos"]["divisiones_prediccion"]):
                    tareas.append((nombre, datos, Z, k, P["semilla_base"] + m, cfg))
    filas = Parallel(n_jobs=P["ejecucion"]["procesos"] or os.cpu_count())(
        delayed(division)(*t) for t in tareas)
    tabla = pd.DataFrame(filas).groupby(["corpus", "k", "datos"]).mean()
    tabla.to_csv(RESULTADOS / "nula_diagnostico_prediccion.csv", float_format="%.4f")
    print(tabla.round(3).to_string())


if __name__ == "__main__":
    main()
