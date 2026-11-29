"""Figura de la sección 2 del informe: resume los exp. 1 y 2 en una sola figura.

  (a) σ₁(A) y σ₂(A) frente a n (exp. 1), con la curva teórica 2/√n.
  (b) Stable rank de Σ = Y Yᵀ, Y = A X W_V, con y sin arreglo (exp. 2).

En los dos paneles: modelo de las autoras (azul) y softmax con σ = 1 (naranja).
Reutiliza las simulaciones de exp1_gap_vs_n.py y exp2_rank_vs_n.py; las figuras
completas de cada experimento se siguen generando con esos scripts.

Uso:
    python sims/fig_seccion2.py            # figuras/seccion2_gap_rango.pdf
    python sims/fig_seccion2.py --rapido
"""

import argparse
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import exp1_gap_vs_n as exp1
import exp2_rank_vs_n as exp2

RAIZ = Path(__file__).resolve().parents[1]
MODELOS = {
    "markov": ("modelo de las autoras", "#257de0", "o"),
    "softmax": (r"softmax, $\sigma_{qk} = 1$", "#f47230", "s"),
}
GRIS = "0.45"


def banda(ax, ns, r, color, **kw):
    media, std = r.mean(axis=1), r.std(axis=1)
    ax.fill_between(ns, np.maximum(media - std, 1e-12), media + std, color=color, alpha=0.15, lw=0)
    ax.plot(ns, media, color=color, ms=3.5, lw=1.5, **kw)


def dibujar(r1, r2, ns, salida):
    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.6))
    ns = np.asarray(ns, dtype=float)
    for m, (_, color, marcador) in MODELOS.items():
        banda(ax1, ns, r1[m]["s1"], color, marker=marcador, ls="-")
        banda(ax1, ns, r1[m]["s2"], color, marker=marcador, ls="-")
        banda(ax2, ns, r2[m]["sin"]["sr"], color, marker=marcador, ls="-")
        banda(ax2, ns, r2[m]["con"]["sr"], color, marker=marcador, ls="--")
    ax1.plot(ns, 2 / np.sqrt(ns), color=GRIS, ls=":", lw=1.2)
    ax1.annotate(r"$\sigma_1 \to 1$", (ns[4], 1.0), textcoords="offset points",
                 xytext=(0, 5), ha="center", fontsize=8, color="0.2")
    ax1.annotate(r"$\sigma_2$", (ns[2], 0.45), fontsize=8, color="0.2")
    ax1.annotate(r"teoría $2/\sqrt{n}$", (ns[1], 2 / np.sqrt(ns[1])),
                 textcoords="offset points", xytext=(-8, -26), fontsize=8, color=GRIS)
    ax2.plot(ns, ns, color=GRIS, ls=":", lw=1.0)
    ax2.annotate("entrada ($n$)", (ns[-3], ns[-3]), textcoords="offset points",
                 xytext=(-4, 4), ha="right", fontsize=8, color=GRIS)
    ax2.annotate(r"con arreglo ($A^\perp$)", (ns[-3], 30), fontsize=8, color="0.2", ha="right")
    ax2.annotate("sin arreglo", (ns[-1], 1.0), textcoords="offset points",
                 xytext=(0, 5), ha="right", fontsize=8, color="0.2")
    for ax in (ax1, ax2):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("longitud de contexto $n$")
        ax.grid(True, which="major", color="0.9", lw=0.6)
    ax1.set_ylim(0.03, 1.8)
    ax1.set_title(r"(a) valores singulares de $A$", fontsize=8.5)
    ax2.set_title(r"(b) stable rank de $\Sigma = YY^{\top}$", fontsize=8.5)
    leyenda = [Line2D([], [], color=c, marker=mk, ms=3.5, lw=2, label=t)
               for t, c, mk in MODELOS.values()]
    fig.legend(handles=leyenda, loc="lower center", ncol=2, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    salida.parent.mkdir(exist_ok=True)
    fig.savefig(salida, bbox_inches="tight")
    fig.savefig(salida.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--semillas", type=int, default=10)
    p.add_argument("--rapido", action="store_true", help="n = 16…256 y 3 semillas")
    p.add_argument("--cache", type=Path, help="guarda/lee los resultados aquí (para retocar la figura sin resimular)")
    p.add_argument("--salida", type=Path, default=RAIZ / "figuras" / "seccion2_gap_rango.pdf")
    a = p.parse_args()
    ns = [16, 32, 64, 128, 256] if a.rapido else [2**k for k in range(4, 12)]
    semillas = 3 if a.rapido else a.semillas
    if a.cache and a.cache.exists():
        r1, r2 = pickle.loads(a.cache.read_bytes())
    else:
        r1 = {m: exp1.simular(ns, semillas, m) for m in MODELOS}
        r2 = {m: exp2.simular(ns, semillas, m) for m in MODELOS}
        if a.cache:
            a.cache.write_bytes(pickle.dumps((r1, r2)))
    dibujar(r1, r2, ns, a.salida)
    print(f"Figura guardada en {a.salida}")


if __name__ == "__main__":
    main()
