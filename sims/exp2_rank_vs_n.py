"""Exp. 2 (#18): colapso de rango en anchura. Stable rank de la salida de una capa frente a n.

Una sola capa de atención con entrada isométrica (X Xᵀ = I, d = n) y salida
Y = A X W_V, con W_V ~ N(0, 1), exactamente como en el Teorema 2 del paper.
Para cada n se mide:

  - el stable rank de Σ = Y Yᵀ (Σ sᵢ⁴ / s₁⁴), la medida del paper. La entrada
    tiene sr(X Xᵀ) = n, así que un valor cercano a 1 significa colapso;
  - la distancia relativa de Y a la matriz de rango 1 más cercana en norma
    espectral, ‖Y − Y₁‖₂ / ‖Y‖₂ = s₂(Y) / s₁(Y).

    Ojo: en norma de Frobenius esa distancia NO tiende a 0 (se queda en ≈ 0,7):
    lo que sobra fuera de la primera dirección es O(1) en total, pero repartido
    en n − 1 direcciones de tamaño O(1/√n). Por eso el paper usa Σ sᵢ⁴ / s₁⁴.

Se compara A (sin arreglo) con A^⊥ = A − (1/n) 𝟙𝟙ᵀ (con arreglo), en los dos
modelos de atención del exp. 1: (a) A constante de las autoras y (b) A(X) con
softmax y σ = 1. Para cada semilla, con y sin arreglo usan la misma A y la
misma W_V.

Uso:
    python sims/exp2_rank_vs_n.py             # figura en figuras/exp2_rank_vs_n.pdf
    python sims/exp2_rank_vs_n.py --rapido    # n ≤ 256 y 3 semillas, para probar
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from attention import (
    isometric_input,
    markov_attention_matrix,
    random_attention_matrix,
    remove_gap,
    stable_rank_cov,
)

RAIZ = Path(__file__).resolve().parents[1]
MODELOS = {
    "markov": ("$A$ constante (autoras)", "#257de0", "o"),
    "softmax": (r"$A(X)$ softmax, $\sigma = 1$", "#f47230", "s"),
}
VARIANTES = {
    "sin": dict(ls="-", label="sin arreglo ($A$)"),
    "con": dict(ls="--", label=r"con arreglo ($A^\perp$)"),
}
GRIS = "0.45"


def distancia_rango_1(Y):
    """‖Y − Y₁‖₂ / ‖Y‖₂ = s₂ / s₁, con Y₁ la mejor aproximación de rango 1."""
    s = np.linalg.svd(Y, compute_uv=False)
    return float(s[1] / s[0])


def simular(ns, semillas, modelo, sigma=1.0):
    """Devuelve dict variante -> {"sr", "dist"} con arrays (len(ns), semillas)."""
    res = {v: {"sr": np.zeros((len(ns), semillas)), "dist": np.zeros((len(ns), semillas))}
           for v in VARIANTES}
    for i, n in enumerate(ns):
        for j in range(semillas):
            rng = np.random.default_rng([n, j])
            X = isometric_input(n, rng=rng)
            if modelo == "markov":
                A = markov_attention_matrix(n, rng=rng)
            else:
                A = random_attention_matrix(X, sigma=sigma, rng=rng)
            W_V = rng.normal(size=(n, n))
            for v, M in (("sin", A), ("con", remove_gap(A))):
                Y = M @ X @ W_V
                res[v]["sr"][i, j] = stable_rank_cov(Y)
                res[v]["dist"][i, j] = distancia_rango_1(Y)
    return res


def dibujar(res, ns, salida):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax_sr, ax_d) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    ns = np.asarray(ns, dtype=float)
    ax_sr.plot(ns, ns, color=GRIS, ls=":", lw=1.0)
    ax_sr.annotate("entrada: $n$", (ns[-2], ns[-2]), textcoords="offset points",
                   xytext=(-6, 4), ha="right", fontsize=8, color=GRIS)
    for modelo, (_, color, marcador) in MODELOS.items():
        for v, estilo in VARIANTES.items():
            for ax, metrica in ((ax_sr, "sr"), (ax_d, "dist")):
                r = res[modelo][v][metrica]
                media, std = r.mean(axis=1), r.std(axis=1)
                ax.fill_between(ns, np.maximum(media - std, 1e-12), media + std,
                                color=color, alpha=0.15, lw=0)
                ax.plot(ns, media, color=color, ls=estilo["ls"], marker=marcador, ms=4, lw=1.6)
    for ax in (ax_sr, ax_d):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("longitud de contexto $n$")
        ax.grid(True, which="major", color="0.9", lw=0.6)
    ax_sr.set_title(r"(a) stable rank de $\Sigma = YY^{\top}$, $Y = AXW_V$", fontsize=9)
    ax_d.set_title(r"(b) distancia a rango 1: $\sigma_2(Y)/\sigma_1(Y)$", fontsize=9)

    leyenda = [Line2D([], [], color=c, marker=m, ms=4, lw=2.5, label=t)
               for t, c, m in MODELOS.values()]
    leyenda += [Line2D([], [], color="0.25", ls=e["ls"], lw=1.6, label=e["label"])
                for e in VARIANTES.values()]
    fig.legend(handles=leyenda, loc="lower center", ncol=4, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    salida.parent.mkdir(exist_ok=True)
    fig.savefig(salida, bbox_inches="tight")
    fig.savefig(salida.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ns", type=int, nargs="+", default=[2**k for k in range(4, 12)])
    p.add_argument("--semillas", type=int, default=10)
    p.add_argument("--sigma", type=float, default=1.0, help="σ de W_Q, W_K en el modelo softmax")
    p.add_argument("--rapido", action="store_true", help="n = 16…256 y 3 semillas")
    p.add_argument("--salida", type=Path, default=RAIZ / "figuras" / "exp2_rank_vs_n.pdf")
    a = p.parse_args()
    if a.rapido:
        a.ns, a.semillas = [16, 32, 64, 128, 256], 3

    res = {m: simular(a.ns, a.semillas, m, a.sigma) for m in MODELOS}

    print(f"Media sobre {a.semillas} semillas: sr(Σ) | s₂/s₁ | sr(Σ)/n")
    for m in MODELOS:
        print(f"\n[{m}]          sin arreglo                 con arreglo")
        for i, n in enumerate(a.ns):
            fila = f"  n={n:5d}"
            for v in VARIANTES:
                sr, dist = res[m][v]["sr"][i].mean(), res[m][v]["dist"][i].mean()
                fila += f"   {sr:8.2f} | {dist:.2e} | {sr / n:.3f}"
            print(fila)
        sin = res[m]["sin"]["sr"].mean(axis=1) - 1
        print(f"  pendiente log(sr(Σ) − 1) vs log n, sin arreglo: "
              f"{np.polyfit(np.log(a.ns), np.log(sin), 1)[0]:.2f}")

    dibujar(res, a.ns, a.salida)
    print(f"\nFigura guardada en {a.salida}")


if __name__ == "__main__":
    main()
