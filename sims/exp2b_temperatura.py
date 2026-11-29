"""Exp. 2b (#18, opcional): efecto de la temperatura de la softmax en el gap y el colapso.

Atención softmax A = softmax(X W_Q W_Kᵀ Xᵀ / (√d · τ)) con entrada isométrica
(X Xᵀ = I, d = n) y W_Q, W_K ~ N(0, 1). Dividir los logits por τ equivale a
cambiar la escala de los pesos: τ ↔ σ_qk = 1/√τ.

  - τ pequeña: logits grandes, A más "picuda" (cada token mira a pocos).
  - τ grande: logits pequeños, A más uniforme (cerca de (1/n) 𝟙𝟙ᵀ).

Para cada n, semilla y τ se usan los mismos W_Q, W_K y W_V; solo cambia τ. Se
mide σ₂(A) y el stable rank de Σ = Y Yᵀ con Y = A X W_V (sin arreglo).

Uso:
    python sims/exp2b_temperatura.py           # figura en figuras/exp2b_temperatura.pdf
    python sims/exp2b_temperatura.py --rapido  # n ≤ 256 y 2 semillas, para probar
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from attention import isometric_input, random_attention_matrix, stable_rank_cov

RAIZ = Path(__file__).resolve().parents[1]
TEMPERATURAS = [0.25, 0.5, 1.0, 2.0, 4.0]
# Rampa ordinal azul (pasos 250→700 de la paleta de referencia), validada con
# validate_palette.js --ordinal: τ pequeña = claro, τ grande = oscuro.
AZULES = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]
GRIS = "0.45"


def simular(ns, semillas, temperaturas):
    """Devuelve dict τ -> {"s2", "sr"} con arrays (len(ns), semillas)."""
    res = {t: {"s2": np.zeros((len(ns), semillas)), "sr": np.zeros((len(ns), semillas))}
           for t in temperaturas}
    for i, n in enumerate(ns):
        for j in range(semillas):
            rng = np.random.default_rng([n, j])
            X = isometric_input(n, rng=rng)
            W_Q, W_K, W_V = (rng.normal(size=(n, n)) for _ in range(3))
            for t in temperaturas:
                A = random_attention_matrix(X, W_Q=W_Q, W_K=W_K, temperature=t)
                res[t]["s2"][i, j] = np.linalg.svd(A, compute_uv=False)[1]
                res[t]["sr"][i, j] = stable_rank_cov(A @ X @ W_V)
    return res


def dibujar(res, ns, salida):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax_s2, ax_sr) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    ns = np.asarray(ns, dtype=float)
    for color, (t, r) in zip(AZULES, res.items()):
        for ax, clave in ((ax_s2, "s2"), (ax_sr, "sr")):
            media, std = r[clave].mean(axis=1), r[clave].std(axis=1)
            ax.fill_between(ns, np.maximum(media - std, 1e-12), media + std,
                            color=color, alpha=0.15, lw=0)
            ax.plot(ns, media, color=color, marker="o", ms=3.5, lw=1.6)
    ax_s2.plot(ns, 2 / np.sqrt(ns), color=GRIS, ls="--", lw=1.0)
    ax_s2.annotate(r"$2/\sqrt{n}$", (ns[-1], 2 / np.sqrt(ns[-1])), textcoords="offset points",
                   xytext=(2, 6), ha="right", fontsize=8, color=GRIS)
    for ax in (ax_s2, ax_sr):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("longitud de contexto $n$")
        ax.grid(True, which="major", color="0.9", lw=0.6)
    ax_s2.set_title(r"(a) $\sigma_2(A)$", fontsize=9)
    ax_sr.set_title(r"(b) stable rank de $\Sigma = YY^{\top}$, $Y = AXW_V$", fontsize=9)

    leyenda = [Line2D([], [], color=c, marker="o", ms=3.5, lw=1.6, label=f"$\\tau = {t:g}$")
               for c, t in zip(AZULES, res)]
    fig.legend(handles=leyenda, loc="lower center", ncol=len(leyenda), frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    salida.parent.mkdir(exist_ok=True)
    fig.savefig(salida, bbox_inches="tight")
    fig.savefig(salida.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ns", type=int, nargs="+", default=[2**k for k in range(4, 12)])
    p.add_argument("--semillas", type=int, default=5)
    p.add_argument("--temperaturas", type=float, nargs="+", default=TEMPERATURAS)
    p.add_argument("--rapido", action="store_true", help="n = 16…256 y 2 semillas")
    p.add_argument("--salida", type=Path, default=RAIZ / "figuras" / "exp2b_temperatura.pdf")
    a = p.parse_args()
    if a.rapido:
        a.ns, a.semillas = [16, 32, 64, 128, 256], 2
    if len(a.temperaturas) > len(AZULES):
        p.error(f"como mucho {len(AZULES)} temperaturas (una por tono de la rampa)")

    res = simular(a.ns, a.semillas, a.temperaturas)

    print(f"Media sobre {a.semillas} semillas: √n·σ₂(A) | sr(Σ)")
    print("       n " + "".join(f"     τ={t:<5g}        " for t in a.temperaturas))
    for i, n in enumerate(a.ns):
        fila = f"  {n:6d} "
        for t in a.temperaturas:
            fila += f"  {np.sqrt(n) * res[t]['s2'][i].mean():6.2f} | {res[t]['sr'][i].mean():6.2f}"
        print(fila)
    print("Pendiente log σ₂ vs log n (n ≥ 64):")
    grandes = np.asarray(a.ns) >= 64
    for t in a.temperaturas:
        if grandes.sum() >= 2:
            y = res[t]["s2"].mean(axis=1)[grandes]
            print(f"  τ = {t:g}: {np.polyfit(np.log(np.asarray(a.ns)[grandes]), np.log(y), 1)[0]:.2f}")

    dibujar(res, a.ns, a.salida)
    print(f"\nFigura guardada en {a.salida}")


if __name__ == "__main__":
    main()
