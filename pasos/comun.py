"""Utilidades compartidas por los pasos del experimento."""

from __future__ import annotations

import hashlib
import tomllib
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
CONFIG = RAIZ / "config"
BRUTOS = RAIZ / "datos" / "brutos"
PREPARADOS = RAIZ / "datos" / "preparados"
RESULTADOS = RAIZ / "resultados"


def leer_config(nombre: str) -> dict:
    """Lee ``config/<nombre>.toml``."""
    with open(CONFIG / f"{nombre}.toml", "rb") as f:
        return tomllib.load(f)


def sha256(ruta: Path) -> str:
    """Suma SHA-256 de un archivo, leído por bloques."""
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def leer_sumas(ruta: Path) -> dict[str, str]:
    """Lee un archivo con el formato de ``sha256sum`` (``<suma>  <nombre>``)."""
    if not ruta.exists():
        return {}
    sumas = {}
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        if linea.strip():
            suma, nombre = linea.split(maxsplit=1)
            sumas[nombre.strip()] = suma
    return sumas


def escribir_sumas(ruta: Path, sumas: dict[str, str]) -> None:
    """Escribe las sumas en el formato de ``sha256sum``, ordenadas por nombre."""
    ruta.write_text("".join(f"{s}  {n}\n" for n, s in sorted(sumas.items())), encoding="utf-8")


def verificar(directorio: Path) -> None:
    """Comprueba cada archivo listado en ``<directorio>/SHA256SUMS``; falla ante la primera diferencia."""
    esperadas = leer_sumas(directorio / "SHA256SUMS")
    if not esperadas:
        raise SystemExit(f"No hay sumas registradas en {directorio / 'SHA256SUMS'}")
    for nombre, suma in esperadas.items():
        real = sha256(directorio / nombre)
        if real != suma:
            raise SystemExit(f"Suma distinta para {nombre}: esperada {suma}, obtenida {real}")
    print(f"Verificados {len(esperadas)} archivos en {directorio.relative_to(RAIZ)}")


def vectorizar(df, **ajustes):
    """Limpia y vectoriza ``df['texto']`` con la configuración de partida de clusterpipe.

    ``ajustes`` sustituye campos de ``RunConfig`` (por ejemplo ``max_features``); sin ajustes se
    usa la configuración de partida tal cual.

    Devuelve la matriz TF-IDF de los documentos con texto útil, sus temas de referencia, las
    palabras de cada documento conservado y el número de documentos excluidos.
    """
    import numpy as np
    from clusterpipe.config import RunConfig
    from clusterpipe.text import prepare_corpus
    from clusterpipe.vectorize import fit_vectorize

    cfg = RunConfig(text_cols=["texto"], **ajustes)
    corpus = prepare_corpus(df, cfg)
    vec = fit_vectorize(corpus, cfg)
    filas = vec.nonzero_rows
    posiciones = corpus.kept_idx[filas]
    return {
        "X": vec.X[filas],
        "temas": df["tema"].to_numpy()[posiciones],
        "textos": df["texto"].to_numpy()[posiciones],
        "excluidos": corpus.n_empty + len(vec.zero_rows),
        "adaptado": bool(vec.adapted),
        "cfg": cfg,
    }
