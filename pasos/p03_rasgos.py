"""Paso 03: mide los rasgos de cada corpus (Sección 2.3 del artículo) con la configuración de partida.

El texto se limpia y se vectoriza con las funciones de clusterpipe (prepare_corpus y fit_vectorize)
y con los valores por defecto de RunConfig, es decir, la misma representación TF-IDF que se agrupa.
La clasificación de referencia solo se usa para medir el desbalance temático.

Salidas: resultados/rasgos.csv y resultados/rasgos.md.

    uv run pasos/p03_rasgos.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from comun import PREPARADOS, RESULTADOS, vectorizar, verificar

CORPUS = ("wikinews", "sib200", "mlsum", "mlsum10k")


def rasgos(nombre: str) -> dict:
    v = vectorizar(pd.read_parquet(PREPARADOS / f"{nombre}.parquet"))
    X = v["X"]
    proporciones = pd.Series(v["temas"]).value_counts(normalize=True)
    palabras = np.array([len(t.split()) for t in v["textos"]])
    terminos = np.diff(X.indptr)
    return {
        "corpus": nombre,
        "documentos": X.shape[0],
        "excluidos_sin_texto": v["excluidos"],
        "temas": proporciones.size,
        "palabras_mediana": float(np.median(palabras)),
        "terminos_distintos_mediana": float(np.median(terminos)),
        "vocabulario": X.shape[1],
        "densidad": X.nnz / (X.shape[0] * X.shape[1]),
        "tema_mayor": float(proporciones.max()),
        "tema_menor": float(proporciones.min()),
        "vocabulario_adaptado": v["adaptado"],
    }


def main() -> None:
    verificar(PREPARADOS)
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    tabla = pd.DataFrame([rasgos(c) for c in CORPUS])
    tabla.to_csv(RESULTADOS / "rasgos.csv", index=False, float_format="%.6g")
    celdas = tabla.map(lambda v: f"{v:.4g}" if isinstance(v, float) else str(v))
    lineas = ["| " + " | ".join(tabla.columns) + " |", "|" + "---|" * len(tabla.columns)]
    lineas += ["| " + " | ".join(fila) + " |" for fila in celdas.itertuples(index=False)]
    (RESULTADOS / "rasgos.md").write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print(tabla.to_string(index=False))


if __name__ == "__main__":
    main()
