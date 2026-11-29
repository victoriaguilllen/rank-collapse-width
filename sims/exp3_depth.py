"""Exp. 3 (#19): stable rank capa a capa en una red solo de atención, con y sin arreglo.

Entrada isométrica (X Xᵀ = I, d = n), L = 32 capas, LayerNorm después de cada
capa y varias semillas (media ± desviación típica). Se comparan dos modelos de
atención:

  (a) A constante (no depende de X): softmax de logits N(-log 2/2, log 2). Es la
      `ConstantAttention` que usan las autoras en casi todas sus figuras
      (configuraciones "A + LN" y "A⊥ + LN"); aquí se aplica la teoría del gap.
  (b) A(X) = softmax(X W_Q W_Kᵀ Xᵀ / √d) con W_Q, W_K ~ N(0, 1) (σ = 1).

W_V ~ N(0, 1) como en el paper. Como referencia se dibuja también la red con
A = I ("Identity A" de las autoras): el rango baja aunque no haya gap, solo por
el producto de las W_V.

Métrica: stable rank de X_ℓ X_ℓᵀ (Σ sᵢ⁴ / s₁⁴), la que usan el paper y su
código, para que las figuras se puedan comparar con las suyas.

Para cada semilla, todas las variantes usan exactamente los mismos W_V.

Uso:
    python sims/exp3_depth.py                # figura en figuras/exp3_depth.pdf
    python sims/exp3_depth.py --rapido       # n pequeños y 2 semillas, para probar
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from attention import (
    attention_only_network,
    init_attention_network,
    isometric_input,
    stable_rank_cov,
)

RAIZ = Path(__file__).resolve().parents[1]
MODELOS = {
    "markov": "(a) $A$ constante (modelo de las autoras)",
    "softmax": r"(b) $A(X)$ con softmax, $\sigma = 1$",
}
# Paleta categórica de referencia (slots 1–3), uno por valor de n.
COLORES = ["#257de0", "#f47230", "#00b894"]


def simular(n, L, seeds, attention):
    """Devuelve dict variante -> array (len(seeds), L + 1) con sr(X_ℓ X_ℓᵀ).

    Variantes: "sin" y "con" arreglo, y "identidad" (A = I, mismos W_V).
    """
    res = {"sin": [], "con": [], "identidad": []}
    for seed in seeds:
        rng = np.random.default_rng([n, seed])
        X = isometric_input(n, rng=rng)
        layers = init_attention_network(L, n, n, attention=attention, sigma=1.0, rng=rng)
        for nombre, fix in (("sin", False), ("con", True)):
            Xs = attention_only_network(X, fix=fix, layernorm=True, layers=layers)
            res[nombre].append([stable_rank_cov(x) for x in Xs])
        Xs = attention_only_network(X, identity=True, layernorm=True, layers=layers)
        res["identidad"].append([stable_rank_cov(x) for x in Xs])
    return {k: np.array(v) for k, v in res.items()}


VARIANTES = {
    "sin": dict(ls="-", marker="o", lw=1.6, label="sin arreglo ($A$)"),
    "con": dict(ls="--", marker="s", lw=1.6, label=r"con arreglo ($A^\perp$)"),
    "identidad": dict(ls=":", marker=None, lw=1.2, label="referencia $A = I$"),
}


def dibujar(resultados, ns, L, salida):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    capas = np.arange(L + 1)
    for ax, (modelo, titulo) in zip(axes, MODELOS.items()):
        for color, n in zip(COLORES, ns):
            for nombre, estilo in VARIANTES.items():
                r = resultados[modelo][n][nombre]
                media, std = r.mean(axis=0), r.std(axis=0)
                ax.plot(capas, media, color=color, ls=estilo["ls"], lw=estilo["lw"],
                        marker=estilo["marker"], ms=3, markevery=4)
                if nombre != "identidad":
                    ax.fill_between(capas, np.maximum(media - std, 1), media + std,
                                    color=color, alpha=0.15, lw=0)
        ax.set_yscale("log")
        ax.set_title(titulo, fontsize=9)
        ax.set_xlabel(r"capa $\ell$")
        ax.set_xlim(0, L)
        ax.grid(True, which="major", color="0.9", lw=0.6)
    axes[0].set_ylabel(r"stable rank de $X_\ell X_\ell^{\top}$")
    from matplotlib.lines import Line2D

    por_n = [Line2D([], [], color=c, lw=2.5, label=f"$n = {n}$") for c, n in zip(COLORES, ns)]
    por_variante = [Line2D([], [], color="0.25", ls=e["ls"], lw=e["lw"], marker=e["marker"],
                           ms=3, label=e["label"]) for e in VARIANTES.values()]
    fig.legend(handles=por_n + por_variante, loc="lower center", ncol=6, frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, -0.02), handlelength=2.6)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    salida.parent.mkdir(exist_ok=True)
    fig.savefig(salida, bbox_inches="tight")
    fig.savefig(salida.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ns", type=int, nargs="+", default=[64, 256, 1024])
    p.add_argument("--L", type=int, default=32)
    p.add_argument("--semillas", type=int, default=5)
    p.add_argument("--rapido", action="store_true", help="n = 32, 64, 128 y 2 semillas")
    p.add_argument("--salida", type=Path, default=RAIZ / "figuras" / "exp3_depth.pdf")
    a = p.parse_args()
    if a.rapido:
        a.ns, a.semillas = [32, 64, 128], 2

    seeds = range(a.semillas)
    resultados = {m: {n: simular(n, a.L, seeds, m) for n in a.ns} for m in MODELOS}

    print(f"sr(X Xᵀ) medio en las capas 1, 8 y {a.L} ({a.semillas} semillas)")
    for m in MODELOS:
        for n in a.ns:
            for nombre in VARIANTES:
                r = resultados[m][n][nombre].mean(axis=0)
                print(f"  {m:8s} n={n:5d} {nombre:9s}: "
                      f"{r[1]:8.2f} {r[min(8, a.L)]:8.2f} {r[a.L]:8.2f}")

    dibujar(resultados, a.ns, a.L, a.salida)
    print(f"Figura guardada en {a.salida}")


if __name__ == "__main__":
    main()
