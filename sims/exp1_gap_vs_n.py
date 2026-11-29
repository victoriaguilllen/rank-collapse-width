"""Exp. 1 (#18): valores singulares σ₁ y σ₂ de la matriz de atención frente a n.

Para cada n (de 16 a 2048) y cada semilla se genera una matriz de atención y se
calculan sus dos mayores valores singulares. Se comparan dos modelos:

  (a) A constante (no depende de X): softmax de logits N(-log 2/2, log 2), el
      modelo de las autoras. Aquí la teoría da el límite exacto:
      σ₁(A) → 1 y √n·σ₂(A) → 2 (Bordenave–Caputo–Chafaï).
  (b) A(X) = softmax(X W_Q W_Kᵀ Xᵀ / √d) con entrada isométrica (X Xᵀ = I,
      d = n) y W_Q, W_K ~ N(0, σ²), σ = 1. Hay gap (σ₂ = O(1/√n)), pero la
      constante no es 2: solo comparamos la pendiente −1/2 en escala log-log.

Uso:
    python sims/exp1_gap_vs_n.py             # figura en figuras/exp1_gap_vs_n.pdf
    python sims/exp1_gap_vs_n.py --rapido    # n ≤ 256 y 3 semillas, para probar
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from attention import isometric_input, markov_attention_matrix, random_attention_matrix

RAIZ = Path(__file__).resolve().parents[1]
MODELOS = {
    "markov": "(a) $A$ constante (modelo de las autoras)",
    "softmax": r"(b) $A(X)$ con softmax, $\sigma = 1$",
}
# Misma paleta que exp3 (validada con el script de dataviz): σ₁ y σ₂.
COLORES = {"s1": "#257de0", "s2": "#f47230"}
GRIS = "0.45"


def matriz(modelo, n, rng, sigma):
    if modelo == "markov":
        return markov_attention_matrix(n, rng=rng)
    X = isometric_input(n, rng=rng)
    return random_attention_matrix(X, sigma=sigma, rng=rng)


def simular(ns, semillas, modelo, sigma=1.0):
    """Devuelve dict con arrays (len(ns), semillas) de σ₁ y σ₂."""
    s1 = np.zeros((len(ns), semillas))
    s2 = np.zeros((len(ns), semillas))
    for i, n in enumerate(ns):
        for j in range(semillas):
            rng = np.random.default_rng([n, j])
            s = np.linalg.svd(matriz(modelo, n, rng, sigma), compute_uv=False)
            s1[i, j], s2[i, j] = s[0], s[1]
    return {"s1": s1, "s2": s2}


def pendiente(ns, y):
    """Pendiente del ajuste lineal de log y frente a log n."""
    return np.polyfit(np.log(ns), np.log(y), 1)[0]


def dibujar(res, ns, salida):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    ns = np.asarray(ns, dtype=float)
    for ax, (modelo, titulo) in zip(axes, MODELOS.items()):
        for clave, marcador in (("s1", "o"), ("s2", "s")):
            r = res[modelo][clave]
            media, std = r.mean(axis=1), r.std(axis=1)
            ax.fill_between(ns, media - std, media + std, color=COLORES[clave], alpha=0.18, lw=0)
            ax.plot(ns, media, color=COLORES[clave], marker=marcador, ms=4, lw=1.6)
        ax.axhline(1, color=GRIS, lw=0.8, ls=":")
        if modelo == "markov":
            ax.plot(ns, 2 / np.sqrt(ns), color=GRIS, ls="--", lw=1.2)
        else:
            # recta de pendiente −1/2 que pasa por la media de σ₂ en el n mayor
            c = res[modelo]["s2"].mean(axis=1)[-1] * np.sqrt(ns[-1])
            ax.plot(ns, c / np.sqrt(ns), color=GRIS, ls="--", lw=1.2)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_title(titulo, fontsize=9)
        ax.set_xlabel("longitud de contexto $n$")
        ax.grid(True, which="major", color="0.9", lw=0.6)
    axes[0].set_ylabel("valor singular")

    leyenda = [
        Line2D([], [], color=COLORES["s1"], marker="o", ms=4, lw=1.6, label=r"$\sigma_1(A)$"),
        Line2D([], [], color=COLORES["s2"], marker="s", ms=4, lw=1.6, label=r"$\sigma_2(A)$"),
        Line2D([], [], color=GRIS, ls="--", lw=1.2, label=r"teoría $2/\sqrt{n}$ (a) · pendiente $-1/2$ (b)"),
    ]
    fig.legend(handles=leyenda, loc="lower center", ncol=3, frameon=False, fontsize=8,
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
    p.add_argument("--sigma", type=float, default=1.0, help="σ de W_Q, W_K en el modelo (b)")
    p.add_argument("--rapido", action="store_true", help="n = 16…256 y 3 semillas")
    p.add_argument("--salida", type=Path, default=RAIZ / "figuras" / "exp1_gap_vs_n.pdf")
    a = p.parse_args()
    if a.rapido:
        a.ns, a.semillas = [16, 32, 64, 128, 256], 3

    res = {m: simular(a.ns, a.semillas, m, a.sigma) for m in MODELOS}

    print(f"Media ± std sobre {a.semillas} semillas")
    for m in MODELOS:
        print(f"\n[{m}]      n      σ₁              σ₂              √n·σ₂")
        for i, n in enumerate(a.ns):
            s1, s2 = res[m]["s1"][i], res[m]["s2"][i]
            esc = np.sqrt(n) * s2
            print(f"  {n:13d}  {s1.mean():.4f}±{s1.std():.4f}  {s2.mean():.4f}±{s2.std():.4f}"
                  f"  {esc.mean():.3f}±{esc.std():.3f}")
        medias = res[m]["s2"].mean(axis=1)
        grandes = np.asarray(a.ns) >= 64
        texto = f"  pendiente log σ₂ vs log n: {pendiente(a.ns, medias):.3f} (todos los n)"
        if grandes.sum() >= 2:
            texto += f", {pendiente(np.asarray(a.ns)[grandes], medias[grandes]):.3f} (n ≥ 64)"
        print(texto + "; teoría: −0,5")

    dibujar(res, a.ns, a.salida)
    print(f"\nFigura guardada en {a.salida}")


if __name__ == "__main__":
    main()
