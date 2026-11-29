"""Capa de atención aleatoria en inicialización y utilidades espectrales.

Notación (como en el paper): X ∈ R^{n×d} son n tokens de dimensión d,
A ∈ R^{n×n} es la matriz de atención (estocástica por filas).
"""

import numpy as np


def random_attention_matrix(
    X,
    d_k=None,
    *,
    sigma=1.0,
    temperature=1.0,
    rng=None,
    W_Q=None,
    W_K=None,
):
    """Matriz de atención A = softmax(X W_Q W_Kᵀ Xᵀ / (√d_k · temperature)).

    Si no se pasan, W_Q y W_K ∈ R^{d×d_k} se muestrean con entradas
    i.i.d. N(0, σ²), como en la ec. (1) del paper (σ = σ_qk). Con entrada
    isométrica (X Xᵀ = I) los logits son O(1) y hay gap espectral:
    σ₁(A) → 1 y σ₂(A) = O(1/√n).

    El límite √n·σ₂(A) → 2 de Bordenave–Caputo–Chafaï es para logits i.i.d.
    (`markov_attention_matrix`), no para este modelo: aquí los logits
    X W_Q W_Kᵀ Xᵀ están correlacionados y la constante es otra (con σ = 1 se
    mide √n·σ₂ ≈ 3,1; con σ pequeño, ≈ 2,6·σ²).

    Ojo con la escala de X: con filas de norma ≈ √d (p. ej. X gaussiana) hay
    que usar sigma ≈ 1/√d (la `xavier_normal` del repo de los autores) para
    que los logits sigan siendo O(1).

    Parámetros
    ----------
    X : array (n, d)
    d_k : dimensión de queries/keys (por defecto d)
    sigma : desviación típica de las entradas de W_Q y W_K (σ_qk)
    temperature : divide los logits; >1 suaviza A, <1 la concentra
    rng : np.random.Generator o semilla, para reproducibilidad
    W_Q, W_K : pesos fijos (d, d_k), los dos o ninguno; si se dan, se ignoran sigma y rng

    Devuelve
    --------
    A : array (n, n), entradas positivas y filas que suman 1
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"X debe ser una matriz (n, d); tiene forma {X.shape}")
    if (W_Q is None) != (W_K is None):
        raise ValueError("Pasa W_Q y W_K juntos, o ninguno")
    d = X.shape[1]
    if d_k is None:
        d_k = W_Q.shape[1] if W_Q is not None else d

    rng = np.random.default_rng(rng)
    if W_Q is None:
        W_Q = rng.normal(0.0, sigma, size=(d, d_k))
    if W_K is None:
        W_K = rng.normal(0.0, sigma, size=(d, d_k))

    logits = (X @ W_Q) @ (X @ W_K).T / (np.sqrt(d_k) * temperature)
    logits -= logits.max(axis=1, keepdims=True)  # softmax numéricamente estable
    A = np.exp(logits)
    A /= A.sum(axis=1, keepdims=True)
    return A


def stable_rank(X):
    """Stable rank ‖X‖²_F / ‖X‖²₂ = Σ σᵢ² / σ₁².

    Está entre 1 (rango 1) y rank(X). Devuelve 0.0 para la matriz nula.
    """
    s = np.linalg.svd(np.asarray(X, dtype=float), compute_uv=False)
    if s.size == 0 or s[0] == 0:
        return 0.0
    return float(np.sum(s**2) / s[0] ** 2)


def stable_rank_cov(X):
    """sr(Σ) con Σ = X Xᵀ (métrica del paper y de su código): Σ sᵢ(X)⁴ / s₁(X)⁴.

    Es lo mismo que stable_rank(X @ X.T), pero sin formar X Xᵀ, que eleva al
    cuadrado el número de condición.
    """
    s = np.linalg.svd(np.asarray(X, dtype=float), compute_uv=False)
    if s.size == 0 or s[0] == 0:
        return 0.0
    return float(np.sum(s**4) / s[0] ** 4)


# --------------------------------------------------------------------------
# Issue #17: entrada isométrica, arreglo del gap y red solo de atención
# --------------------------------------------------------------------------

# Logits del modelo de "atención constante" de las autoras (ConstantAttention
# con distribution_A="chafai"): G_ij ~ N(-log 2 / 2, log 2). Así e^{G_ij} tiene
# media 1 y varianza 1, y por la ley circular de matrices de Markov
# (Bordenave–Caputo–Chafaï) √n·σ₂(A) → 2.
MARKOV_MEAN = -np.log(2) / 2
MARKOV_STD = np.sqrt(np.log(2))


def _softmax_rows(logits):
    logits = logits - logits.max(axis=1, keepdims=True)
    A = np.exp(logits)
    return A / A.sum(axis=1, keepdims=True)


def isometric_input(n, d=None, rng=None):
    """X ∈ R^{n×d} con X Xᵀ = I_n (filas ortonormales), d ≥ n.

    Son las n primeras filas de una matriz ortogonal d×d uniforme (Haar), como
    `generate_isometric_input` de las autoras con d = n/γ.
    """
    d = n if d is None else d
    if d < n:
        raise ValueError(f"Hace falta d ≥ n para que X Xᵀ = I (n={n}, d={d})")
    rng = np.random.default_rng(rng)
    q, r = np.linalg.qr(rng.normal(size=(d, d)))
    q = q * np.sign(np.diag(r))  # signos fijados → q es Haar
    return q[:n]


def markov_attention_matrix(n, rng=None, G=None):
    """Matriz de atención que no depende de X: A = softmax por filas de G.

    G ∈ R^{n×n} con entradas N(-log 2 / 2, log 2), el modelo "chafai" de las
    autoras. Es el caso en el que se aplica directamente el resultado de
    Bordenave–Caputo–Chafaï: σ₁(A) → 1 y √n·σ₂(A) → 2.
    """
    if G is None:
        G = np.random.default_rng(rng).normal(MARKOV_MEAN, MARKOV_STD, size=(n, n))
    return _softmax_rows(np.asarray(G, dtype=float))


def remove_gap(A):
    """Arreglo del paper: A^⊥ = A − (1/n) 𝟙𝟙ᵀ.

    Si A es estocástica por filas, A^⊥ 𝟙 = 0: se quita la dirección 𝟙, que es
    la que lleva el valor singular 1 y provoca el colapso.
    """
    A = np.asarray(A, dtype=float)
    return A - 1.0 / A.shape[1]


ATTENTIONS = ("softmax", "markov", "identity")


def init_attention_network(
    L, n, d, *, attention="softmax", sigma=1.0, sigma_V=1.0, rng=None
):
    """Pesos aleatorios de una red de L capas solo de atención.

    Cada capa es un dict con:
      - "W_V" ∈ R^{d×d}, entradas N(0, σ_V²), como en el paper (observación 3.3)
        y la `normal` de las autoras. Con σ_V = 1, X ↦ X W_V multiplica la norma
        de las filas por ≈ √d, que compensa el ≈ 2/√n que quita A^⊥ cuando
        d = n. La escala no cambia el stable rank, pero sí la norma de los
        gradientes (cota T^(L−1) de la proposición 3.6). Para que W_V conserve
        la norma, sigma_V = 1/√d.
      - attention="softmax": "W_Q", "W_K" ∈ R^{d×d}, N(0, σ²) como en
        `random_attention_matrix`. A depende de la entrada de la capa.
      - attention="markov": "G" ∈ R^{n×n}, logits fijos de `markov_attention_matrix`.
        A no depende de X (es la `ConstantAttention` que usan las autoras).
      - attention="identity": A = I (configuración "Identity A" de las autoras).
        Sirve de referencia: el rango también baja en profundidad, por el
        producto de las W_V, aunque A no tenga gap.
    """
    rng = np.random.default_rng(rng)
    layers = []
    for _ in range(L):
        layer = {}
        if attention == "softmax":
            layer["W_Q"] = rng.normal(0.0, sigma, size=(d, d))
            layer["W_K"] = rng.normal(0.0, sigma, size=(d, d))
        elif attention == "markov":
            layer["G"] = rng.normal(MARKOV_MEAN, MARKOV_STD, size=(n, n))
        elif attention == "identity":
            layer["identity"] = True
        else:
            raise ValueError(f"attention debe ser uno de {ATTENTIONS}, no {attention!r}")
        layer["W_V"] = rng.normal(0.0, sigma_V, size=(d, d))
        layers.append(layer)
    return layers


def layer_attention(X, layer):
    """Matriz de atención A de una capa (antes del arreglo)."""
    if layer.get("identity"):
        return np.eye(X.shape[0])
    if "G" in layer:
        return markov_attention_matrix(X.shape[0], G=layer["G"])
    return random_attention_matrix(X, W_Q=layer["W_Q"], W_K=layer["W_K"])


def layer_norm(X, eps=1e-12):
    """LayerNorm por filas sin parámetros, reescalada para que cada fila tenga norma 1.

    Centra cada fila y la divide por su norma: es `nn.LayerNorm(d,
    elementwise_affine=False)` dividida por √d (salvo el eps). El factor no
    cambia el stable rank, pero mantiene la entrada de cada capa a la escala de
    la entrada isométrica, así que con σ = 1 los logits siguen siendo O(1).
    El eps va en la escala de norma 1; el 1e-5 de torch, aplicado aquí,
    deformaría filas que ya son pequeñas (A^⊥ las encoge ≈ 2/√n).
    """
    X = np.asarray(X, dtype=float)
    Xc = X - X.mean(axis=1, keepdims=True)
    return Xc / np.sqrt(np.sum(Xc**2, axis=1, keepdims=True) + eps)


def attention_only_network(
    X,
    L=None,
    fix=False,
    *,
    layernorm=False,
    skip=False,
    identity=False,
    layers=None,
    rng=None,
    **init_kwargs,
):
    """Propaga X por una red solo de atención: X_{ℓ+1} = A_ℓ X_ℓ W_V^ℓ.

    Sin MLP. Con fix=True cada A_ℓ se sustituye por remove_gap(A_ℓ). Las
    opciones reproducen las configuraciones de las autoras:
      - layernorm=True: `layer_norm` a la salida de cada capa ("A + LN").
      - skip=True: X_{ℓ+1} = X_ℓ + A_ℓ X_ℓ W_V^ℓ ("A + skip").
      - skip="upscaled": X_{ℓ+1} = X_ℓ + A_ℓ X_ℓ W_V^ℓ / √d ("A + upscaled skip").
      - identity=True: A_ℓ = I con los mismos W_V que `layers` ("Identity A"),
        la referencia sin gap. Con identity=True se ignora fix.
    La LayerNorm va después de la suma residual, como en su código.

    Si la salida de una capa se anula o deja de ser finita, lanza
    FloatingPointError. Pasa, por ejemplo, con atención "softmax", arreglo y sin
    LayerNorm: la softmax se satura o se vuelve uniforme y A^⊥ X se va a 0.

    Parámetros
    ----------
    X : array (n, d), entrada (normalmente `isometric_input`)
    L : número de capas; se ignora si se pasan `layers`
    fix : si True, usa A^⊥ = A − (1/n) 𝟙𝟙ᵀ en cada capa
    layernorm : si True, aplica `layer_norm` después de cada capa
    skip : False, True o "upscaled" (conexión residual)
    identity : si True, A_ℓ = I en todas las capas
    layers : pesos de `init_attention_network`; si se dan, la red es determinista
        y se puede comparar con y sin arreglo usando exactamente los mismos pesos
    rng, **init_kwargs : para muestrear los pesos si no se pasan
        (attention, sigma, sigma_V). Si se dan `layers`, no se admiten.

    Devuelve
    --------
    Xs : lista [X_0, X_1, ..., X_L]
    """
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    if skip not in (False, True, "upscaled"):
        raise ValueError(f"skip debe ser False, True o 'upscaled', no {skip!r}")
    if layers is None:
        if L is None:
            raise ValueError("Hay que dar L o layers")
        layers = init_attention_network(L, n, d, rng=rng, **init_kwargs)
    elif init_kwargs or rng is not None:
        sobran = sorted(init_kwargs) + (["rng"] if rng is not None else [])
        raise ValueError(
            f"Con layers no se usan {', '.join(sobran)}: los pesos ya están muestreados"
        )
    escala_skip = 1 / np.sqrt(d) if skip == "upscaled" else 1.0
    Xs = [X]
    for ell, layer in enumerate(layers, start=1):
        A = np.eye(n) if identity else layer_attention(X, layer)
        if fix and not identity:
            A = remove_gap(A)
        salida = A @ X @ layer["W_V"]
        X = X + escala_skip * salida if skip else salida
        if layernorm:
            X = layer_norm(X)
        if not np.all(np.isfinite(X)) or not np.any(X):
            raise FloatingPointError(
                f"La salida de la capa {ell} es {'nula' if np.all(np.isfinite(X)) else 'no finita'}. "
                "Con atención softmax y arreglo, prueba layernorm=True."
            )
        Xs.append(X)
    return Xs
