"""Paso 01: descarga los corpus declarados en config/corpus.toml y registra o verifica sus sumas.

La primera ejecución escribe datos/brutos/SHA256SUMS. Las siguientes comprueban que cada archivo
coincide con la suma registrada, de modo que cualquier cambio en la fuente se detecta.

    uv run pasos/p01_descargar.py
"""

from __future__ import annotations

import shutil
import urllib.request

from comun import BRUTOS, leer_config, leer_sumas, escribir_sumas, sha256, verificar

AGENTE = "experimento-estabilidad/0.1"


def descargar(url: str, destino, intentos: int = 5) -> None:
    """Descarga ``url`` en ``destino`` y comprueba que llegaron todos los bytes anunciados.

    Si la conexión se corta, retoma desde el último byte recibido (cabecera Range). El archivo solo
    toma su nombre definitivo cuando el tamaño coincide con el Content-Length del servidor.
    """
    temporal = destino.with_suffix(destino.suffix + ".parcial")
    total = None
    for _ in range(intentos):
        recibidos = temporal.stat().st_size if temporal.exists() else 0
        cabeceras = {"User-Agent": AGENTE}
        if recibidos:
            cabeceras["Range"] = f"bytes={recibidos}-"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=cabeceras), timeout=120) as r:
                if recibidos and r.status != 206:
                    recibidos = 0  # el servidor ignoró Range: se empieza de nuevo
                largo = r.headers.get("Content-Length")
                if largo is not None:
                    total = recibidos + int(largo)
                with open(temporal, "ab" if recibidos else "wb") as f:
                    shutil.copyfileobj(r, f, length=1 << 20)
        except OSError as error:
            print(f"  conexión interrumpida ({error}); se reintenta")
            continue
        tam = temporal.stat().st_size
        if total is None or tam == total:
            temporal.replace(destino)
            return
        print(f"  recibidos {tam} de {total} bytes; se retoma")
    raise SystemExit(f"No se pudo descargar completo {destino.name} tras {intentos} intentos")


def main() -> None:
    BRUTOS.mkdir(parents=True, exist_ok=True)
    ruta_sumas = BRUTOS / "SHA256SUMS"
    registradas = leer_sumas(ruta_sumas)
    sumas = dict(registradas)
    for corpus, datos in leer_config("corpus").items():
        for nombre, url in datos["archivos"].items():
            destino = BRUTOS / nombre
            if not destino.exists():
                print(f"[{corpus}] descargando {nombre}")
                descargar(url, destino)
            sumas.setdefault(nombre, sha256(destino))
    if not registradas:
        escribir_sumas(ruta_sumas, sumas)
        print(f"Sumas registradas en {ruta_sumas.name} ({len(sumas)} archivos)")
    verificar(BRUTOS)


if __name__ == "__main__":
    main()
