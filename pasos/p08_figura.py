"""Paso 08: figura de las medidas de estabilidad y la calidad externa según k.

Un panel por corpus, con la misma escala vertical. Escribe un documento LaTeX autónomo (pgfplots)
con los valores de resultados/medidas.csv y, si pdflatex está instalado, lo compila.

Entrada: resultados/medidas.csv. Salidas: resultados/figura_medidas.tex y resultados/figura_medidas.pdf.

    uv run pasos/p08_figura.py
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

from comun import RESULTADOS, leer_config

PANELES = [("wikinews", "Wikinews"), ("sib200", "SIB-200"), ("mlsum10k", "MLSUM-10k")]

PREAMBULO = r"""\documentclass{article}
\usepackage[T1]{fontenc}
\usepackage{pgfplots}
\usepgfplotslibrary{groupplots}
\pgfplotsset{compat=1.17}
\definecolor{azul}{HTML}{1757AC}
\definecolor{naranja}{HTML}{F47230}
\definecolor{verde}{HTML}{00B894}
\definecolor{violeta}{HTML}{9887EF}
\pagestyle{empty}
\newsavebox{\figura}
\begin{document}
\begin{lrbox}{\figura}%
\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=3 by 1, horizontal sep=5mm, yticklabels at=edge left},
  width=5.6cm, height=5.6cm, xmin=1.5, ymin=-0.05, ymax=1.03,
  ytick={0,0.2,0.4,0.6,0.8,1}, xtick={2,4,...,16},
  yticklabel style={/pgf/number format/use comma, /pgf/number format/fixed},
  tick label style={font=\footnotesize}, label style={font=\footnotesize},
  title style={font=\footnotesize\bfseries}, xlabel={N\'umero de grupos ($k$)},
  axis lines=left, axis line style={black!50,-}, tick style={black!50},
  ymajorgrids, grid style={black!10}, legend columns=5,
  legend style={draw=none, font=\footnotesize, /tikz/every even column/.append style={column sep=3mm}},
]
"""


# La página toma el tamaño exacto de la figura.
AJUSTE_PAGINA = r"""\pdfpagewidth=\wd\figura
\pdfpageheight=\dimexpr\ht\figura+\dp\figura\relax
\pdfhorigin=0pt
\pdfvorigin=0pt
\hoffset=0pt
\voffset=0pt
\shipout\box\figura
\end{document}
"""


def series(P: dict) -> list[tuple[str, str, str]]:
    """Columna de medidas.csv, nombre en la leyenda y estilo de cada serie."""
    base = "line width=0.8pt, mark size=1.5pt, mark options={solid}, "
    return [
        (f"sem_R{P['semilla']['R']}", "Semilla", base + "azul, mark=*"),
        (f"sub_rho{P['submuestreo']['rho']}", "Submuestreo", base + "naranja, dashed, mark=square*"),
        ("jaccard_media", "Jaccard", base + "verde, dash dot, mark=triangle*"),
        ("prediccion", r"Predicci\'on", base + "violeta, densely dotted, mark=diamond*"),
        ("ari_referencia", "ARI (calidad)", "black, line width=1.8pt, no marks"),
    ]


def main() -> None:
    tabla = pd.read_csv(RESULTADOS / "medidas.csv")
    partes = [PREAMBULO]
    for i, (corpus, titulo) in enumerate(PANELES):
        g = tabla[tabla["corpus"] == corpus].sort_values("k")
        opciones = [f"title={{{titulo}}}", f"xmax={g['k'].max() + 0.5}"]
        if i == 0:
            opciones.append("ylabel={Valor}")
        if i == 1:
            opciones.append(r"legend to name=leyenda")
        partes.append(f"\\nextgroupplot[{', '.join(opciones)}]\n")
        for columna, nombre, estilo in series(leer_config("estabilidad")):
            puntos = " ".join(f"({k},{v:.4f})" for k, v in zip(g["k"], g[columna]))
            partes.append(f"\\addplot[{estilo}] coordinates {{{puntos}}};\n")
            if i == 1:
                partes.append(f"\\addlegendentry{{{nombre}}}\n")
    partes.append("\\end{groupplot}\n\\node[anchor=north] at ([yshift=-11mm]group c2r1.south) "
                  "{\\pgfplotslegendfromname{leyenda}};\n\\end{tikzpicture}%\n\\end{lrbox}\n" + AJUSTE_PAGINA)
    fuente = RESULTADOS / "figura_medidas.tex"
    fuente.write_text("".join(partes), encoding="utf-8")
    if shutil.which("pdflatex") is None:
        print(f"Escrito {fuente.name}; pdflatex no está instalado, no se genera el PDF.")
        return
    with tempfile.TemporaryDirectory() as tmp:
        for _ in range(2):  # la leyenda externa necesita dos pasadas
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                            f"-output-directory={tmp}", str(fuente)], check=True,
                           stdout=subprocess.DEVNULL)
        shutil.copy(Path(tmp) / "figura_medidas.pdf", RESULTADOS / "figura_medidas.pdf")
    print("Escritos figura_medidas.tex y figura_medidas.pdf")


if __name__ == "__main__":
    main()
