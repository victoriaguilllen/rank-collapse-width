# rank-collapse-width

Proyecto de máster sobre *Mind the Gap: a Spectral Analysis of Rank Collapse and Signal Propagation in Attention Layers* (Nait Saada, Naderi & Tanner, ICML 2025, [arXiv:2410.07799](https://arxiv.org/abs/2410.07799)).

## Entorno

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest
```

El código común está en `sims/attention.py`. Para validar contra el código de los autores:

```bash
git clone https://github.com/thizirinait/Mind-the-Gap-a-Spectral-Analysis-of-Rank-Collapse-and-Signal-Propagation-in-Attention-Layers /ruta/ref
REF_REPO=/ruta/ref .venv/bin/python -m pytest tests/test_referencia.py
```

## Informe

En `informe/`: `main.tex` incluye una sección por archivo en `informe/secciones/`, con la notación común en `notacion.tex` y la bibliografía en `refs.bib` (biblatex + biber). Las figuras van en `figuras/` (en la raíz) y se incluyen sin ruta, p. ej. `\includegraphics{exp1_gap_vs_n}`.

```bash
make -C informe pdf   # genera informe/informe.pdf
```

El texto pendiente se marca con `\pendiente{...}` y sale en naranja en el PDF.
