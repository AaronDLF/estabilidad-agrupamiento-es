"""Paso 02: convierte los archivos brutos en una tabla por corpus con columnas id, texto y tema.

Las reglas de preparación (campos que forman el texto y, en MLSUM, qué secciones se conservan y con
qué tema) están en config/preparacion.toml. Además, se extrae de MLSUM la muestra mlsum10k (config/preparacion.toml, [mlsum_muestra]),
que conserva el id del documento original. Cada tabla se guarda en datos/preparados/<corpus>.parquet
y su suma queda registrada en datos/preparados/SHA256SUMS.

    uv run pasos/p02_preparar.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from comun import BRUTOS, PREPARADOS, escribir_sumas, leer_config, sha256, verificar


def wikinews(cfg: dict) -> pd.DataFrame:
    df = pd.read_parquet(BRUTOS / "wikinews_p2p.parquet")
    return pd.DataFrame({"texto": df["sentences"], "tema": df["labels"]})


def sib200(cfg: dict) -> pd.DataFrame:
    partes = [pd.read_parquet(BRUTOS / f"sib200_{p}.parquet") for p in ("train", "validation", "test")]
    df = pd.concat(partes, ignore_index=True)
    return pd.DataFrame({"texto": df["text"], "tema": df["category"]})


def mlsum(cfg: dict) -> pd.DataFrame:
    secciones: dict[str, str] = cfg["secciones"]
    filas = []
    for parte in ("train", "val", "test"):
        with open(BRUTOS / f"mlsum_es_{parte}.jsonl", encoding="utf-8") as f:
            for linea in f:
                d = json.loads(linea)
                tema = secciones.get(d["topic"])
                if tema is not None:
                    texto = f"{d['title']}. {d['text']}" if cfg["incluir_titulo"] else d["text"]
                    filas.append({"url": d["url"], "texto": texto, "tema": tema})
    df = pd.DataFrame(filas)
    # La misma noticia puede aparecer en más de una partición: se conserva una sola vez.
    df = df.drop_duplicates(subset="url").drop(columns="url").reset_index(drop=True)
    return df


PREPARADORES = {"wikinews": wikinews, "sib200": sib200, "mlsum": mlsum}


def main() -> None:
    PREPARADOS.mkdir(parents=True, exist_ok=True)
    reglas = leer_config("preparacion")
    sumas = {}
    for corpus, preparar in PREPARADORES.items():
        df = preparar(reglas.get(corpus, {}))
        df = df[df["texto"].str.strip().astype(bool)].reset_index(drop=True)
        df.insert(0, "id", [f"{corpus}-{i:06d}" for i in range(len(df))])
        ruta = PREPARADOS / f"{corpus}.parquet"
        df.to_parquet(ruta, index=False)
        sumas[ruta.name] = sha256(ruta)
        print(f"{corpus}: {len(df)} documentos, {df['tema'].nunique()} temas")
        if corpus == "mlsum":
            muestra = reglas["mlsum_muestra"]
            posiciones = np.random.default_rng(muestra["semilla"]).choice(
                len(df), size=muestra["n"], replace=False
            )
            sub = df.iloc[np.sort(posiciones)].reset_index(drop=True)
            ruta = PREPARADOS / "mlsum10k.parquet"
            sub.to_parquet(ruta, index=False)
            sumas[ruta.name] = sha256(ruta)
            print(f"mlsum10k: {len(sub)} documentos, {sub['tema'].nunique()} temas")
    escribir_sumas(PREPARADOS / "SHA256SUMS", sumas)
    verificar(PREPARADOS)


if __name__ == "__main__":
    main()
