"""Paso 06: costo computacional de cada medida en función del número de documentos.

Para cada tamaño de [costo].tamanos se toma una submuestra aleatoria de MLSUM completo (sin usar
la clasificación de referencia), se vectoriza por separado y, con k fijo, se cronometra un ajuste
representativo de cada medida (mediana de [costo].repeticiones, con [costo].hilos hilos):

- semilla: un ajuste sobre los n documentos;
- submuestreo: un ajuste sobre floor(rho n) documentos, para cada rho de [costo].rho;
- Jaccard: un ajuste sobre una remuestra con reemplazo de n filas;
- fuerza de predicción: un ajuste sobre n/2 documentos.

[costo].algoritmo fija el algoritmo de cada ajuste:

- "normal": k-means completo en todos los tamaños. Es la comparación principal, porque el costo de
  cada medida no se mezcla con el algoritmo. La columna minibatch indica qué algoritmo usó cada ajuste.
- "clusterpipe": el comportamiento por defecto de la herramienta, que pasa a k-means minibatch
  cuando el ajuste tiene más de minibatch_threshold filas (50 000). Como el umbral se aplica a las
  filas de cada ajuste, en un mismo tamaño unas medidas pueden usar minibatch y otras no.
  Salida: resultados/costo_clusterpipe.csv.

El costo estimado de cada medida es su número de ajustes por el tiempo de un ajuste. El número de
ajustes no depende de la máquina; el tiempo sí, por lo que se registran las características de la
máquina en resultados/maquina.txt.

La columna minibatch indica qué algoritmo usó cada ajuste.

    uv run pasos/p06_costo.py
"""

from __future__ import annotations

import os
import platform
import time

import numpy as np
import pandas as pd
from clusterpipe._kmeans import fit_kmeans
from threadpoolctl import threadpool_limits

from comun import PREPARADOS, RESULTADOS, leer_config, vectorizar, verificar


SALIDAS = {"normal": "costo.csv", "clusterpipe": "costo_clusterpipe.csv"}


def usa_minibatch(filas: int, cfg, algoritmo: str) -> bool:
    return algoritmo == "clusterpipe" and filas > cfg.minibatch_threshold


def cronometrar(X, k: int, semilla: int, cfg, repeticiones: int, algoritmo: str) -> dict:
    minibatch = usa_minibatch(X.shape[0], cfg, algoritmo)
    tiempos = []
    for r in range(repeticiones):
        t = time.perf_counter()
        fit_kmeans(X, k, seed=semilla + r, n_init=cfg.n_init_final, minibatch=minibatch)
        tiempos.append(time.perf_counter() - t)
    return {"filas_por_ajuste": X.shape[0], "minibatch": minibatch,
            "seg_por_ajuste": float(np.median(tiempos))}


def main() -> None:
    verificar(PREPARADOS)
    P = leer_config("estabilidad")
    C = P["costo"]
    algoritmo = C["algoritmo"]
    if algoritmo not in SALIDAS:
        raise ValueError(f"[costo].algoritmo debe ser uno de {sorted(SALIDAS)}: {algoritmo!r}")
    s0 = P["semilla_base"]
    R, B, M = P["semilla"]["R"], P["datos"]["B"], P["datos"]["divisiones_prediccion"]
    completo = pd.read_parquet(PREPARADOS / "mlsum.parquet")
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    (RESULTADOS / "maquina.txt").write_text(
        f"{platform.platform()}\n{platform.processor() or platform.machine()}\n"
        f"núcleos: {os.cpu_count()}\nhilos usados: {C['hilos']}\npython: {platform.python_version()}\n"
        f"algoritmo: {algoritmo}\n",
        encoding="utf-8")

    filas = []
    for n in C["tamanos"]:
        rng = np.random.default_rng(s0)
        posiciones = np.sort(rng.choice(len(completo), size=min(n, len(completo)), replace=False))
        v = vectorizar(completo.iloc[posiciones].reset_index(drop=True))
        X, cfg, k = v["X"], v["cfg"], C["k"]
        reps = C["repeticiones"]
        with threadpool_limits(C["hilos"]):
            filas.append({"n": X.shape[0], "medida": "semilla", "ajustes": R,
                          **cronometrar(X, k, s0, cfg, reps, algoritmo)})
            for rho in C["rho"]:
                idx = np.sort(rng.choice(X.shape[0], size=int(np.floor(rho * X.shape[0])),
                                         replace=False))
                filas.append({"n": X.shape[0], "medida": f"submuestreo rho={rho}", "ajustes": B,
                              **cronometrar(X[idx], k, s0, cfg, reps, algoritmo)})
            idx = rng.choice(X.shape[0], size=X.shape[0], replace=True)
            filas.append({"n": X.shape[0], "medida": "jaccard", "ajustes": B,
                          **cronometrar(X[idx], k, s0, cfg, reps, algoritmo)})
            idx = np.sort(rng.permutation(X.shape[0])[: X.shape[0] // 2])
            filas.append({"n": X.shape[0], "medida": "prediccion", "ajustes": 2 * M,
                          **cronometrar(X[idx], k, s0, cfg, reps, algoritmo)})
        print(f"n={X.shape[0]} listo ({algoritmo})", flush=True)

    tabla = pd.DataFrame(filas)
    tabla["seg_estimados"] = tabla["ajustes"] * tabla["seg_por_ajuste"]
    tabla.to_csv(RESULTADOS / SALIDAS[algoritmo], index=False, float_format="%.4g")
    print(tabla.pivot(index="medida", columns="n", values="seg_estimados").round(1).to_string())


if __name__ == "__main__":
    main()
