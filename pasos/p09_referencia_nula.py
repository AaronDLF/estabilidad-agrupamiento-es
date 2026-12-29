"""Paso 09: compara cada medida de estabilidad con la que se obtiene en datos sin estructura.

La referencia se construye aleatorizando la matriz de presencia de términos (documentos x términos)
con el algoritmo curveball: dos documentos elegidos al azar reparten al azar los términos que solo
tiene uno de los dos. Se conservan exactamente el número de términos distintos de cada documento y
el número de documentos de cada término (y, con él, el idf); se rompe qué términos aparecen juntos.
Los factores de frecuencia de cada término se reparten al azar entre sus nuevos documentos y cada
fila se normaliza de nuevo. La relación entre un bigrama y sus dos palabras también se rompe.

Sobre cada réplica se calculan las cuatro medidas principales con los parámetros y las semillas del
paso 04, para los mismos valores de k. Con S el valor real y S0 la media de las réplicas, la medida
corregida es (S - S0) / (1 - S0): 0 si no supera la referencia y 1 si la estabilidad es perfecta.
El valor p por aleatorización es (1 + réplicas con valor >= S) / (1 + réplicas), sin corrección por
comparaciones múltiples. La clasificación de referencia solo se usa en la correlación final.

Entradas: datos preparados y resultados/medidas.csv. Salidas: resultados/nula_replicas.csv,
resultados/nula_resumen.csv y resultados/nula_correlaciones.csv.

    uv run --group medidas pasos/p09_referencia_nula.py
"""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import pandas as pd
from clusterpipe.cluster import stability_ari
from joblib import Parallel, delayed
from scipy import sparse
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from comun import CONFIG, PREPARADOS, RESULTADOS, leer_config, vectorizar, verificar
from p04_medidas import ajustar, fuerza_prediccion, jaccard_por_grupo, submuestreo
from p05_analisis import CALIDADES, medidas, spearman_ic

PARCIALES = RESULTADOS / "parciales"


def descomponer(X: sparse.csr_matrix, n_ajuste: int) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Separa X en factores de frecuencia (1 + ln tf) e idf, y comprueba la descomposición.

    Cada fila de X es (1 + ln tf) * idf dividida por su norma. Al quitar el idf, el menor valor de la
    fila corresponde a tf = 1; se comprueba que los demás sean 1 + ln de un entero.
    """
    df = np.bincount(X.indices, minlength=X.shape[1])
    idf = np.log((1 + n_ajuste) / (1 + df)) + 1
    F = X.copy()
    F.data = F.data / idf[F.indices]
    minimos = np.array([F.data[a:b].min() for a, b in zip(F.indptr[:-1], F.indptr[1:])])
    F.data = F.data / np.repeat(minimos, np.diff(F.indptr))
    tf = np.exp(F.data - 1)
    correctas = np.abs(tf - np.rint(tf)) < 1e-6
    print(f"  factores de frecuencia enteros: {correctas.mean():.4%}", flush=True)
    assert correctas.mean() > 0.999, "la matriz no se descompone como TF-IDF"
    return F, idf


def aleatorizar(F: sparse.csr_matrix, idf: np.ndarray, intercambios: int, rng) -> sparse.csr_matrix:
    n, V = F.shape
    filas = [set(F.indices[a:b].tolist()) for a, b in zip(F.indptr[:-1], F.indptr[1:])]
    for _ in range(intercambios):
        i, j = rng.choice(n, size=2, replace=False)
        solo_i, solo_j = filas[i] - filas[j], filas[j] - filas[i]
        if not solo_i or not solo_j:
            continue
        comunes = filas[i] & filas[j]
        mezcla = np.array(sorted(solo_i | solo_j))
        rng.shuffle(mezcla)
        filas[i] = comunes | set(mezcla[: len(solo_i)].tolist())
        filas[j] = comunes | set(mezcla[len(solo_i):].tolist())
    indptr = np.concatenate([[0], np.cumsum([len(f) for f in filas])])
    indices = np.concatenate([np.array(sorted(f)) for f in filas])
    # Los factores de cada término se asignan al azar a sus nuevos documentos.
    viejos = F.tocsc()
    orden = np.lexsort((rng.random(indices.size), indices))
    datos = np.empty(indices.size)
    datos[orden] = viejos.data
    Y = sparse.csr_matrix((datos * idf[indices], indices, indptr), shape=(n, V))
    assert (np.diff(Y.indptr) == np.diff(F.indptr)).all()
    assert (np.bincount(indices, minlength=V) == np.bincount(F.indices, minlength=V)).all()
    return normalize(Y, norm="l2")


def principales_k(X, k: int, P: dict, cfg) -> dict:
    s0, R, rho = P["semilla_base"], P["semilla"]["R"], P["submuestreo"]["rho"]
    B, M = P["datos"]["B"], P["datos"]["divisiones_prediccion"]
    with threadpool_limits(1):
        base = ajustar(X, k, s0, cfg).labels_
        pesos = np.bincount(base, minlength=k) / X.shape[0]
        gammas = np.nanmean(jaccard_por_grupo(X, base, k, B, s0, cfg), axis=0)
        return {
            "grupo_mayor": float(pesos.max()),
            f"sem_R{R}": float(stability_ari(X, k, cfg, n_runs=R)),
            f"sub_rho{rho}": float(np.nanmean(submuestreo(X, base, k, rho, B, s0, cfg))),
            "jaccard_media": float(np.nansum(pesos * gammas)),
            "prediccion": float(np.mean(fuerza_prediccion(X, k, M, s0, cfg))),
        }


def tarea(nombre, r, k, X, P, cfg, firma) -> dict:
    ruta = PARCIALES / f"nula_{nombre}_r{r:02d}_k{k:02d}.json"
    if ruta.exists():
        previo = json.loads(ruta.read_text())
        if previo["huella"] == firma:
            return previo["fila"]
    fila = {"corpus": nombre, "replica": r, "k": k, **principales_k(X, k, P, cfg)}
    temporal = ruta.with_suffix(".tmp")
    temporal.write_text(json.dumps({"huella": firma, "fila": fila}))
    temporal.replace(ruta)
    return fila


def main() -> None:
    verificar(PREPARADOS)
    P, N = leer_config("estabilidad"), leer_config("referencia_nula")
    h = hashlib.sha256()
    for ruta in (CONFIG / "estabilidad.toml", CONFIG / "referencia_nula.toml",
                 PREPARADOS / "SHA256SUMS"):
        h.update(ruta.read_bytes())
    firma = h.hexdigest()[:16]
    PARCIALES.mkdir(parents=True, exist_ok=True)
    real = pd.read_csv(RESULTADOS / "medidas.csv")
    columnas = list(medidas(P)[0])

    tareas = []
    for nombre in N["corpus"]:
        df = pd.read_parquet(PREPARADOS / f"{nombre}.parquet")
        v = vectorizar(df)
        X, cfg = v["X"].tocsr(), v["cfg"]
        print(f"{nombre}: {X.shape[0]} documentos, {X.shape[1]} términos", flush=True)
        F, idf = descomponer(X, len(df))
        # Control: los valores reales publicados se reproducen con esta función.
        k0 = 2
        control = principales_k(X, k0, P, cfg)
        publicado = real[(real.corpus == nombre) & (real.k == k0)].iloc[0]
        for c in columnas:
            assert abs(control[c] - publicado[c]) < 1e-4, (nombre, c, control[c], publicado[c])
        for r in range(N["replicas"]):
            rng = np.random.default_rng([N["semilla"], r])
            Y = aleatorizar(F, idf, N["intercambios_por_documento"] * X.shape[0], rng)
            if r == 0:
                iguales = (X > 0).multiply(Y > 0).sum() / X.nnz
                print(f"  presencias que coinciden con la matriz real: {iguales:.2%}", flush=True)
            tareas += [(nombre, r, k, Y, P, cfg, firma) for k in real[real.corpus == nombre].k]

    procesos = P["ejecucion"]["procesos"] or os.cpu_count()
    print(f"{len(tareas)} combinaciones en {procesos} procesos", flush=True)
    filas = Parallel(n_jobs=procesos, verbose=5)(delayed(tarea)(*t) for t in tareas)
    replicas = pd.DataFrame(filas).sort_values(["corpus", "k", "replica"])
    replicas.to_csv(RESULTADOS / "nula_replicas.csv", index=False, float_format="%.6g")

    A = P["analisis"]
    rng = np.random.default_rng(A["semilla"])
    resumen, correlaciones = [], []
    for nombre in N["corpus"]:
        g = real[real.corpus == nombre].sort_values("k")
        nula = replicas[replicas.corpus == nombre]
        for c in columnas:
            corregidas = []
            for _, f in g.iterrows():
                s0 = nula.loc[nula.k == f.k, c].to_numpy()
                corregida = (f[c] - s0.mean()) / (1 - s0.mean())
                corregidas.append(corregida)
                resumen.append({"corpus": nombre, "medida": c, "k": int(f.k), "real": f[c],
                                "nula_media": s0.mean(), "nula_de": s0.std(ddof=1),
                                "nula_min": s0.min(), "nula_max": s0.max(), "corregida": corregida,
                                "p": (1 + int((s0 >= f[c]).sum())) / (1 + s0.size),
                                "ari_referencia": f.ari_referencia})
            for col, calidad in CALIDADES.items():
                rho, bajo, alto = spearman_ic(corregidas, g[col], A["repeticiones_bootstrap"],
                                              A["confianza"], rng)
                correlaciones.append({"corpus": nombre, "calidad": calidad, "medida": c,
                                      "spearman": rho, "ic_bajo": bajo, "ic_alto": alto,
                                      "k_max_corregida": int(g.k.iloc[int(np.argmax(corregidas))])})
    pd.DataFrame(resumen).to_csv(RESULTADOS / "nula_resumen.csv", index=False, float_format="%.6g")
    pd.DataFrame(correlaciones).to_csv(RESULTADOS / "nula_correlaciones.csv", index=False,
                                       float_format="%.4f")
    print(pd.DataFrame(correlaciones).to_string(index=False))


if __name__ == "__main__":
    main()
