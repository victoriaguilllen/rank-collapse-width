"""Exp. 4 (#19): norma del gradiente respecto a W_V de una capa fija, con y sin arreglo.

Como en `gradients_norms.py` de las autoras, se mide ‖∂X_L/∂W_V^ℓ‖_F para una
capa ℓ fija (ℓ = 2 por defecto, como en su README) y profundidades L = ℓ, ..., L_max.
Mismos modelos que el exp. 3: entrada isométrica (d = n), W_V ~ N(0, 1),
atención de las autoras ("markov", no depende de X) y atención softmax A(X) con
σ = 1, cada una sin arreglo, con arreglo y con A = I como referencia (mismos W_V).

Diferencia con el exp. 3: el modelo de las autoras va SIN LayerNorm
(configuraciones "A" y "A⊥" de su código). La LayerNorm reescala cada capa y
borra justo el efecto que se quiere medir: sin ella, el gradiente sin arreglo
crece con la profundidad y con arreglo no. La softmax va CON LayerNorm, porque
sin ella los logits crecen capa a capa, la softmax se satura y salen valores
sin sentido (10⁶⁰ o 0).

Estimación de la norma (hay que mencionarlo en la memoria)
-----------------------------------------------------------
El jacobiano ∂X_L/∂W_V^ℓ tiene (n·d) × d² entradas: con n = d = 1024 son 10¹²
y no cabe en memoria (las autoras lo calculan entero, con n ≤ 150). Usamos que,
si E ∈ R^{d×d} tiene entradas N(0, 1) independientes,

    E ‖J E‖²_F = ‖J‖²_F,

donde J E es la derivada direccional de X_L en la dirección E. Con k direcciones
aleatorias, ‖J‖_F ≈ sqrt(media de ‖J E_i‖²). Cada J E se calcula con
diferenciación automática en modo forward (torch.func.jvp), y una sola pasada da
J E para todas las profundidades L a la vez. Es el estimador de Hutchinson
aplicado a Jᵀ J. `norma_gradiente_exacta` hace la misma cuenta con las d²
direcciones de la base, y los tests comprueban que las dos coinciden.

Uso:
    python sims/exp4_gradients.py            # figura en figuras/exp4_gradients.pdf
    python sims/exp4_gradients.py --rapido   # n pequeños y 2 semillas, para probar
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D

from attention import init_attention_network, isometric_input

RAIZ = Path(__file__).resolve().parents[1]
MODELOS = {
    "markov": "(a) $A$ constante (modelo de las autoras), sin LayerNorm",
    "softmax": r"(b) $A(X)$ con softmax, $\sigma = 1$, con LayerNorm",
}
LAYERNORM = {"markov": False, "softmax": True}
VARIANTES = {
    "sin": dict(fix=False, identity=False, ls="-", marker="o", lw=1.6, label="sin arreglo ($A$)"),
    "con": dict(fix=True, identity=False, ls="--", marker="s", lw=1.6,
                label=r"con arreglo ($A^\perp$)"),
    "identidad": dict(fix=False, identity=True, ls=":", marker=None, lw=1.2,
                      label="referencia $A = I$"),
}
COLORES = ["#257de0", "#f47230", "#00b894"]  # mismos colores por n que en el exp. 3


# ----------------------------------------------------------------- red en torch


def _a_torch(layers):
    return [{k: torch.as_tensor(v, dtype=torch.float64) for k, v in layer.items()
             if k != "identity"} for layer in layers]


def _layer_norm(X, eps=1e-12):
    # Igual que attention.layer_norm: filas centradas y de norma 1
    Xc = X - X.mean(dim=1, keepdim=True)
    return Xc / torch.sqrt((Xc**2).sum(dim=1, keepdim=True) + eps)


def _atencion(X, layer, identity):
    n = X.shape[0]
    if identity:
        return torch.eye(n, dtype=X.dtype)
    if "G" in layer:
        return torch.softmax(layer["G"], dim=1)
    d_k = layer["W_Q"].shape[1]
    return torch.softmax((X @ layer["W_Q"]) @ (X @ layer["W_K"]).T / np.sqrt(d_k), dim=1)


def red_torch(X, layers, *, fix=False, identity=False, layernorm=True, W_V=None, ell=None):
    """Lo mismo que attention.attention_only_network, en torch.

    `layers` son tensores (de `_a_torch`). Si se da W_V, sustituye al W_V de la
    capa `ell` (contando desde 1), para poder derivar respecto a él.
    Devuelve la lista [X_0, ..., X_L].
    """
    n = X.shape[0]
    Xs = [X]
    for i, layer in enumerate(layers, start=1):
        A = _atencion(X, layer, identity)
        if fix and not identity:
            A = A - 1.0 / n
        W = W_V if (W_V is not None and i == ell) else layer["W_V"]
        X = A @ X @ W
        if layernorm:
            X = _layer_norm(X)
        Xs.append(X)
    return Xs


def _derivadas_direccionales(X, layers, ell, direcciones, **kw):
    """Para cada dirección E, ‖∂X_L/∂W_V^ℓ · E‖²_F para L = ℓ, ..., L_max."""
    Xt = torch.as_tensor(X, dtype=torch.float64)
    capas = _a_torch(layers)
    W0 = capas[ell - 1]["W_V"]

    def salida(W):
        return torch.stack(red_torch(Xt, capas, W_V=W, ell=ell, **kw)[ell:])

    cuadrados = []
    for E in direcciones:
        _, tangente = torch.func.jvp(salida, (W0,), (E,))
        cuadrados.append((tangente**2).sum(dim=(1, 2)))
    return torch.stack(cuadrados)  # (número de direcciones, L_max − ℓ + 1)


def norma_gradiente(X, layers, ell, *, k=8, rng=None, **kw):
    """Estimación de ‖∂X_L/∂W_V^ℓ‖_F para L = ℓ, ..., L_max con k direcciones aleatorias."""
    d = layers[0]["W_V"].shape[0]
    g = torch.Generator().manual_seed(int(np.random.default_rng(rng).integers(2**31)))
    direcciones = [torch.randn(d, d, generator=g, dtype=torch.float64) for _ in range(k)]
    return _derivadas_direccionales(X, layers, ell, direcciones, **kw).mean(0).sqrt().numpy()


def norma_gradiente_exacta(X, layers, ell, **kw):
    """‖∂X_L/∂W_V^ℓ‖_F exacta, sumando sobre las d² direcciones de la base (solo d pequeño)."""
    d = layers[0]["W_V"].shape[0]
    base = torch.eye(d * d, dtype=torch.float64).reshape(d * d, d, d)
    return _derivadas_direccionales(X, layers, ell, base, **kw).sum(0).sqrt().numpy()


# ----------------------------------------------------------------- experimento


def simular(n, L, ell, seeds, attention, k, layernorm=True):
    """dict variante -> array (len(seeds), L − ℓ + 1) con ‖∂X_L/∂W_V^ℓ‖_F."""
    res = {v: [] for v in VARIANTES}
    for seed in seeds:
        rng = np.random.default_rng([n, seed])
        X = isometric_input(n, rng=rng)
        layers = init_attention_network(L, n, n, attention=attention, sigma=1.0, rng=rng)
        for nombre, v in VARIANTES.items():
            res[nombre].append(norma_gradiente(
                X, layers, ell, k=k, rng=[n, seed, 1], fix=v["fix"], identity=v["identity"],
                layernorm=layernorm))
    return {v: np.array(r) for v, r in res.items()}


def dibujar(resultados, ns, L, ell, salida):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    profundidades = np.arange(ell, L + 1)
    for ax, (modelo, titulo) in zip(axes, MODELOS.items()):
        for color, n in zip(COLORES, ns):
            for nombre, e in VARIANTES.items():
                r = np.log10(resultados[modelo][n][nombre])
                media, std = r.mean(axis=0), r.std(axis=0)
                ax.plot(profundidades, 10**media, color=color, ls=e["ls"], lw=e["lw"],
                        marker=e["marker"], ms=3, markevery=4)
                if nombre != "identidad":
                    ax.fill_between(profundidades, 10 ** (media - std), 10 ** (media + std),
                                    color=color, alpha=0.15, lw=0)
        ax.set_yscale("log")
        ax.set_title(titulo, fontsize=8)
        ax.set_xlabel("profundidad $L$")
        ax.set_xlim(ell, L)
        ax.grid(True, which="major", color="0.9", lw=0.6)
    axes[0].set_ylabel(rf"$\|\partial X_L / \partial W_V^{{{ell}}}\|_F$")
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
    p.add_argument("--L", type=int, default=32, help="profundidad máxima")
    p.add_argument("--ell", type=int, default=2, help="capa cuyo W_V se deriva")
    p.add_argument("--semillas", type=int, default=5)
    p.add_argument("--k", type=int, default=8, help="direcciones aleatorias por estimación")
    p.add_argument("--rapido", action="store_true", help="n = 32, 64, 128 y 2 semillas")
    p.add_argument("--salida", type=Path, default=RAIZ / "figuras" / "exp4_gradients.pdf")
    a = p.parse_args()
    if a.rapido:
        a.ns, a.semillas = [32, 64, 128], 2
        a.salida = a.salida.with_name(a.salida.stem + "_rapido.pdf")

    seeds = range(a.semillas)
    resultados = {m: {n: simular(n, a.L, a.ell, seeds, m, a.k, layernorm=LAYERNORM[m])
                      for n in a.ns} for m in MODELOS}

    cols = [a.ell, min(a.ell + 6, a.L), a.L]
    print(f"‖∂X_L/∂W_V^{a.ell}‖_F (media geométrica, {a.semillas} semillas) para L = {cols}")
    for m in MODELOS:
        for n in a.ns:
            for nombre in VARIANTES:
                r = 10 ** np.log10(resultados[m][n][nombre]).mean(axis=0)
                print(f"  {m:8s} n={n:5d} {nombre:9s}: "
                      + " ".join(f"{r[c - a.ell]:10.3e}" for c in cols))

    dibujar(resultados, a.ns, a.L, a.ell, a.salida)
    print(f"Figura guardada en {a.salida}")


if __name__ == "__main__":
    main()
