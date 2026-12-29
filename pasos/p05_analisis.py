"""Paso 05: relaciona cada medida de estabilidad con la calidad externa (Sección 2.4 del artículo).

- Dentro de cada corpus: correlación de Spearman entre la medida y la calidad externa a lo largo de
  los valores de k, con intervalo de confianza bootstrap percentil (se remuestrean los valores de k).
- Entre corpus: prueba de Friedman sobre las correlaciones de las medidas principales y rango medio
  de cada medida. Con tres corpus la prueba tiene poca potencia: se informa como complementaria. Se
  dan dos valores p: `p`, con la aproximación ji cuadrado, y `p_exacto`, por enumeración.
- Error de estimación de la medida por semilla: diferencia entre R y R_comprobacion.

Entrada: resultados/medidas.csv. Salidas: resultados/correlaciones.csv, resultados/friedman.csv,
resultados/semilla_R.csv y resultados/analisis.md.

    uv run pasos/p05_analisis.py
"""

from __future__ import annotations

from collections import Counter
from itertools import permutations

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, spearmanr

from comun import RESULTADOS, leer_config

CALIDADES = {"ari_referencia": "ARI", "ami_referencia": "AMI"}


def medidas(P: dict) -> tuple[dict[str, str], dict[str, str]]:
    """Medidas principales y secundarias (columna de medidas.csv -> nombre)."""
    R, R2 = P["semilla"]["R"], P["semilla"]["R_comprobacion"]
    rho = P["submuestreo"]["rho"]
    principales = {
        f"sem_R{R}": f"Semilla (R={R})",
        f"sub_rho{rho}": f"Submuestreo (rho={rho})",
        "jaccard_media": "Jaccard (media ponderada)",
        "prediccion": "Fuerza de predicción",
    }
    secundarias = {f"sem_R{R2}": f"Semilla (R={R2})", "jaccard_min": "Jaccard (mínimo)"}
    for r in P["submuestreo"]["rho_sensibilidad"]:
        if r != rho:
            secundarias[f"sub_rho{r}"] = f"Submuestreo (rho={r})"
    return principales, secundarias


def spearman_ic(x, y, reps: int, confianza: float, rng) -> tuple[float, float, float]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan, np.nan, np.nan
    rho = spearmanr(x, y).statistic
    n = x.size
    muestras = []
    for _ in range(reps):
        i = rng.integers(0, n, n)
        if np.ptp(x[i]) > 0 and np.ptp(y[i]) > 0:
            muestras.append(spearmanr(x[i], y[i]).statistic)
    a = (1 - confianza) / 2
    return float(rho), float(np.quantile(muestras, a)), float(np.quantile(muestras, 1 - a))


def friedman_p_exacto(rangos: np.ndarray) -> float:
    """P(estadístico >= observado) si las k! ordenaciones de cada corpus son equiprobables.

    `rangos` tiene una fila por corpus y una columna por medida. Con n y k fijos, el estadístico de
    Friedman crece con la suma de cuadrados de las sumas de rangos, así que basta comparar esa suma.
    Con empates la enumeración no es válida y se devuelve NaN.
    """
    n, k = rangos.shape
    if any(len(set(fila)) < k for fila in rangos.tolist()):
        return float("nan")
    ordenaciones = list(permutations(range(1, k + 1)))
    sumas = Counter({(0,) * k: 1})
    for _ in range(n):
        siguiente: Counter = Counter()
        for suma, veces in sumas.items():
            for orden in ordenaciones:
                siguiente[tuple(a + b for a, b in zip(suma, orden))] += veces
        sumas = siguiente
    observado = sum(int(s) ** 2 for s in rangos.sum(axis=0))
    extremos = sum(v for suma, v in sumas.items() if sum(s * s for s in suma) >= observado)
    return extremos / len(ordenaciones) ** n


def main() -> None:
    P = leer_config("estabilidad")
    A = P["analisis"]
    tabla = pd.read_csv(RESULTADOS / "medidas.csv")
    principales, secundarias = medidas(P)
    rng = np.random.default_rng(A["semilla"])

    filas = []
    for corpus, g in tabla.groupby("corpus", sort=False):
        for calidad, nombre_calidad in CALIDADES.items():
            for col, nombre in {**principales, **secundarias}.items():
                rho, bajo, alto = spearman_ic(g[col], g[calidad], A["repeticiones_bootstrap"],
                                              A["confianza"], rng)
                filas.append({"corpus": corpus, "calidad": nombre_calidad, "medida": nombre,
                              "principal": col in principales, "spearman": rho,
                              "ic_bajo": bajo, "ic_alto": alto, "valores_k": len(g)})
    corr = pd.DataFrame(filas)
    corr.to_csv(RESULTADOS / "correlaciones.csv", index=False, float_format="%.4f")

    resumen_friedman = []
    for nombre_calidad in CALIDADES.values():
        sub = corr[(corr["calidad"] == nombre_calidad) & corr["principal"]]
        matriz = sub.pivot(index="corpus", columns="medida", values="spearman")
        fila = {"calidad": nombre_calidad, "corpus": matriz.shape[0]}
        if matriz.notna().all().all():
            estadistico = friedmanchisquare(*[matriz[c] for c in matriz.columns])
            # Rango 1 = la correlación más alta en ese corpus.
            rangos = matriz.apply(lambda r: pd.Series(rankdata(-r.to_numpy()), index=r.index), axis=1)
            fila.update(chi2=estadistico.statistic, p=estadistico.pvalue,
                        p_exacto=friedman_p_exacto(rangos.to_numpy()))
            fila.update({f"rango_medio: {c}": v for c, v in rangos.mean().items()})
        else:
            fila.update(chi2=np.nan, p=np.nan, p_exacto=np.nan, nota="alguna correlación no está definida")
        resumen_friedman.append(fila)
    pd.DataFrame(resumen_friedman).to_csv(RESULTADOS / "friedman.csv", index=False,
                                          float_format="%.4f")

    R, R2 = P["semilla"]["R"], P["semilla"]["R_comprobacion"]
    dif = (tabla[f"sem_R{R}"] - tabla[f"sem_R{R2}"]).abs()
    semilla = tabla.assign(diferencia=dif).groupby("corpus", sort=False)["diferencia"].agg(
        ["mean", "max"]).rename(columns={"mean": "media_abs", "max": "max_abs"})
    semilla.to_csv(RESULTADOS / f"semilla_R.csv", float_format="%.4f")

    lineas = ["# Análisis (paso 05)", "", "## Correlación de Spearman con la calidad externa", ""]
    vista = corr[corr["principal"]].copy()
    vista["valor"] = vista.apply(lambda r: f"{r.spearman:.2f} [{r.ic_bajo:.2f}, {r.ic_alto:.2f}]"
                                 if pd.notna(r.spearman) else "no definida", axis=1)
    for nombre_calidad in CALIDADES.values():
        t = vista[vista["calidad"] == nombre_calidad].pivot(index="medida", columns="corpus",
                                                             values="valor")
        lineas += [f"### {nombre_calidad}", "", "| Medida | " + " | ".join(t.columns) + " |",
                   "|---|" + "---|" * len(t.columns)]
        lineas += [f"| {m} | " + " | ".join(t.loc[m]) + " |" for m in t.index] + [""]
    lineas += ["## Friedman entre corpus (complementario)", "",
               pd.DataFrame(resumen_friedman).to_string(index=False), "",
               f"## Diferencia absoluta entre R={R} y R={R2}", "", semilla.to_string(), ""]
    (RESULTADOS / "analisis.md").write_text("\n".join(lineas), encoding="utf-8")
    print("\n".join(lineas))


if __name__ == "__main__":
    main()
