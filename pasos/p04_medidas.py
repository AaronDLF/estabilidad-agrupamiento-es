"""Paso 04: calcula las cuatro medidas de estabilidad y la calidad externa para cada corpus y k.

Para cada corpus de [evaluacion] y cada k entre k_min y factor_k_max x K (K = número de temas de
referencia), se calculan:

- la partición entregada A_k(X; s0), ajustada como el ajuste final de clusterpipe;
- su calidad externa frente a la clasificación de referencia (ARI y AMI);
- la estabilidad frente a la semilla con R y R_comprobacion semillas (clusterpipe.stability_ari);
- la estabilidad frente al submuestreo para cada rho de rho_sensibilidad (ecuación eq:sub);
- el coeficiente de Jaccard por grupo con remuestreo con reemplazo (ecuación eq:jaccard), resumido
  con la media ponderada por tamaño y con el mínimo;
- la fuerza de predicción con divisiones_prediccion divisiones en mitades.

La clasificación de referencia solo se usa para la calidad externa. Todas las semillas derivan de
semilla_base: la repetición r usa semilla_base + r para el muestreo y para k-means.

Cada combinación de corpus y k se guarda al terminar en resultados/parciales/, junto con una huella
de config/estabilidad.toml y de los datos preparados. Si la ejecución se interrumpe, al relanzarla
se reutilizan las combinaciones cuya huella coincide y solo se calculan las que faltan.

Salidas: resultados/medidas.csv y resultados/k_configuracion.csv.

    uv run pasos/p04_medidas.py
"""

from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
from clusterpipe._kmeans import fit_kmeans
from clusterpipe.cluster import stability_ari
from clusterpipe.kselect import evaluate_k_range
from joblib import Parallel, delayed
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
from threadpoolctl import threadpool_limits

from comun import CONFIG, PREPARADOS, RESULTADOS, leer_config, vectorizar, verificar

PARCIALES = RESULTADOS / "parciales"


def huella() -> str:
    """Huella de la configuración de las medidas y de las sumas de los datos preparados."""
    h = hashlib.sha256()
    for ruta in (CONFIG / "estabilidad.toml", PREPARADOS / "SHA256SUMS"):
        h.update(ruta.read_bytes())
    return h.hexdigest()[:16]


def ruta_parcial(nombre: str, k: int):
    return PARCIALES / f"{nombre}_k{k:02d}.json"


def leer_parcial(nombre: str, k: int, firma: str) -> dict | None:
    ruta = ruta_parcial(nombre, k)
    if not ruta.exists():
        return None
    datos = json.loads(ruta.read_text())
    return datos["fila"] if datos.get("huella") == firma else None


def calcular_y_guardar(nombre: str, X, temas, k: int, P: dict, cfg, firma: str) -> dict:
    fila = medidas_k(nombre, X, temas, k, P, cfg)
    ruta = ruta_parcial(nombre, k)
    temporal = ruta.with_suffix(".tmp")
    temporal.write_text(json.dumps({"huella": firma, "fila": fila}, default=float))
    temporal.replace(ruta)
    return fila


def ajustar(X, k: int, semilla: int, cfg):
    """Ajuste igual al ajuste final de clusterpipe: k-means++ con n_init_final inicializaciones."""
    return fit_kmeans(
        X, k, seed=semilla, n_init=cfg.n_init_final, minibatch=X.shape[0] > cfg.minibatch_threshold
    )


def resumen(valores) -> tuple[float, float]:
    """Media y error de Monte Carlo (desviación estándar / raíz del número de repeticiones)."""
    v = np.asarray(valores, dtype=float)
    v = v[~np.isnan(v)]
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(v.size))


def submuestreo(X, base, k, rho, B, s0, cfg) -> list[float]:
    n = X.shape[0]
    m = int(np.floor(rho * n))
    valores = []
    for b in range(B):
        idx = np.sort(np.random.default_rng(s0 + b).choice(n, size=m, replace=False))
        etiquetas = ajustar(X[idx], k, s0 + b, cfg).labels_
        valores.append(adjusted_rand_score(etiquetas, base[idx]))
    return valores


def jaccard_por_grupo(X, base, k, B, s0, cfg) -> np.ndarray:
    """Matriz B x k con el coeficiente de Jaccard del grupo más parecido (NaN si el grupo no tiene
    documentos en la remuestra)."""
    n = X.shape[0]
    gammas = np.full((B, k), np.nan)
    for b in range(B):
        idx = np.random.default_rng(s0 + b).choice(n, size=n, replace=True)
        etiquetas = ajustar(X[idx], k, s0 + b, cfg).labels_
        # Las copias de un documento son filas idénticas y reciben el mismo grupo.
        unicos, primera = np.unique(idx, return_index=True)
        nuevo = etiquetas[primera]
        tam_nuevo = np.bincount(nuevo, minlength=k)
        original = base[unicos]
        for c in range(k):
            en_c = original == c
            tam_c = int(en_c.sum())
            if tam_c == 0:
                continue
            interseccion = np.bincount(nuevo[en_c], minlength=k)
            gammas[b, c] = np.max(interseccion / (tam_c + tam_nuevo - interseccion))
    return gammas


def fuerza_prediccion(X, k, M, s0, cfg) -> list[float]:
    """Tibshirani y Walther: cada división da dos valores (cada mitad actúa una vez como prueba)."""
    n = X.shape[0]
    valores = []
    for m in range(M):
        perm = np.random.default_rng(s0 + m).permutation(n)
        mitades = (np.sort(perm[: n // 2]), np.sort(perm[n // 2 :]))
        modelos = [ajustar(X[h], k, s0 + m, cfg) for h in mitades]
        for prueba, entrenamiento in ((0, 1), (1, 0)):
            propias = modelos[prueba].labels_
            predichas = modelos[entrenamiento].predict(X[mitades[prueba]])
            proporciones = []
            for j in range(k):
                en_j = predichas[propias == j]
                nj = en_j.size
                if nj < 2:
                    continue
                cuentas = np.bincount(en_j)
                proporciones.append((cuentas * (cuentas - 1)).sum() / (nj * (nj - 1)))
            valores.append(min(proporciones))
    return valores


def medidas_k(nombre: str, X, temas, k: int, P: dict, cfg) -> dict:
    s0 = P["semilla_base"]
    R, R2 = P["semilla"]["R"], P["semilla"]["R_comprobacion"]
    B, M = P["datos"]["B"], P["datos"]["divisiones_prediccion"]
    fila: dict = {"corpus": nombre, "k": k}
    with threadpool_limits(1):
        base = ajustar(X, k, s0, cfg).labels_
        fila["ari_referencia"] = adjusted_rand_score(temas, base)
        fila["ami_referencia"] = adjusted_mutual_info_score(temas, base)
        fila["grupo_mayor"] = np.bincount(base, minlength=k).max() / X.shape[0]

        for r in (R, R2):
            t = time.perf_counter()
            fila[f"sem_R{r}"] = stability_ari(X, k, cfg, n_runs=r)
            fila[f"seg_sem_R{r}"] = time.perf_counter() - t

        for rho in P["submuestreo"]["rho_sensibilidad"]:
            t = time.perf_counter()
            fila[f"sub_rho{rho}"], fila[f"ee_sub_rho{rho}"] = resumen(
                submuestreo(X, base, k, rho, B, s0, cfg)
            )
            fila[f"seg_sub_rho{rho}"] = time.perf_counter() - t

        t = time.perf_counter()
        gammas = np.nanmean(jaccard_por_grupo(X, base, k, B, s0, cfg), axis=0)
        pesos = np.bincount(base, minlength=k) / X.shape[0]
        fila["jaccard_media"] = float(np.nansum(pesos * gammas))
        fila["jaccard_min"] = float(np.nanmin(gammas))
        fila["seg_jaccard"] = time.perf_counter() - t

        t = time.perf_counter()
        fila["prediccion"], fila["ee_prediccion"] = resumen(fuerza_prediccion(X, k, M, s0, cfg))
        fila["seg_prediccion"] = time.perf_counter() - t
    return fila


def main() -> None:
    verificar(PREPARADOS)
    P = leer_config("estabilidad")
    E = P["evaluacion"]
    procesos = P["ejecucion"]["procesos"] or os.cpu_count()
    PARCIALES.mkdir(parents=True, exist_ok=True)
    firma = huella()

    tareas, ks_config = [], []
    for nombre in E["corpus"]:
        v = vectorizar(pd.read_parquet(PREPARADOS / f"{nombre}.parquet"))
        X, temas, cfg = v["X"], v["temas"], v["cfg"]
        assert cfg.seed == P["semilla_base"], "semilla_base debe coincidir con RunConfig.seed"
        K = len(np.unique(temas))
        with threadpool_limits(1):
            seleccion = evaluate_k_range(X, cfg)
        ks_config.append({"corpus": nombre, "temas_referencia": K,
                          "k_configuracion": seleccion.recommended_k,
                          "motivo": seleccion.recommendation_reason})
        print(f"{nombre}: {X.shape[0]} documentos, K={K}, k de la configuración de partida="
              f"{seleccion.recommended_k}", flush=True)
        for k in range(E["k_min"], E["factor_k_max"] * K + 1):
            tareas.append((nombre, X, temas, k, cfg))

    pd.DataFrame(ks_config).to_csv(RESULTADOS / "k_configuracion.csv", index=False)
    hechas = [f for t in tareas if (f := leer_parcial(t[0], t[3], firma)) is not None]
    pendientes = [t for t in tareas if leer_parcial(t[0], t[3], firma) is None]
    print(f"{len(tareas)} combinaciones de corpus y k: {len(hechas)} reutilizadas, "
          f"{len(pendientes)} por calcular en {procesos} procesos", flush=True)
    # Las combinaciones más costosas (corpus grande, k alto) se lanzan primero.
    pendientes.sort(key=lambda t: (t[1].shape[0], t[3]), reverse=True)
    filas = hechas + Parallel(n_jobs=procesos, verbose=10)(
        delayed(calcular_y_guardar)(nombre, X, temas, k, P, cfg, firma)
        for nombre, X, temas, k, cfg in pendientes
    )
    tabla = pd.DataFrame(filas).sort_values(["corpus", "k"], kind="stable")
    tabla.to_csv(RESULTADOS / "medidas.csv", index=False, float_format="%.6g")
    print(tabla[["corpus", "k", "ari_referencia", "sem_R5", "sub_rho0.4", "jaccard_media",
                 "prediccion"]].to_string(index=False))


if __name__ == "__main__":
    main()
