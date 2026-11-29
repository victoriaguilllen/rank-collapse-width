import numpy as np
import pytest

from attention import (
    MARKOV_MEAN,
    MARKOV_STD,
    attention_only_network,
    init_attention_network,
    isometric_input,
    layer_attention,
    layer_norm,
    markov_attention_matrix,
    random_attention_matrix,
    remove_gap,
    stable_rank,
    stable_rank_cov,
)


@pytest.mark.parametrize("n,d", [(32, 32), (16, 40)])
def test_isometric_input(n, d):
    X = isometric_input(n, d, rng=0)
    assert X.shape == (n, d)
    np.testing.assert_allclose(X @ X.T, np.eye(n), atol=1e-12)


def test_isometric_input_exige_d_mayor_que_n():
    with pytest.raises(ValueError):
        isometric_input(10, 5)


def test_remove_gap_quita_la_direccion_de_unos():
    X = isometric_input(50, rng=0)
    A = random_attention_matrix(X, rng=1)
    Ap = remove_gap(A)
    np.testing.assert_allclose(Ap @ np.ones(50), 0, atol=1e-12)
    np.testing.assert_allclose(Ap + 1 / 50, A)


def test_remove_gap_de_la_uniforme_es_cero():
    n = 20
    np.testing.assert_allclose(remove_gap(np.full((n, n), 1 / n)), 0, atol=1e-15)


def test_markov_es_estocastica_y_reproducible():
    A = markov_attention_matrix(64, rng=3)
    assert np.all(A > 0)
    np.testing.assert_allclose(A.sum(axis=1), 1)
    np.testing.assert_array_equal(A, markov_attention_matrix(64, rng=3))


def test_markov_logits_con_media_y_varianza_de_las_autoras():
    # e^G con G ~ N(-log2/2, log2) tiene media 1 y varianza 1
    G = np.random.default_rng(0).normal(MARKOV_MEAN, MARKOV_STD, size=400_000)
    assert np.exp(G).mean() == pytest.approx(1, abs=0.01)
    assert np.exp(G).var() == pytest.approx(1, abs=0.05)


def test_markov_gap_espectral():
    # Bordenave–Caputo–Chafaï: σ₁(A) → 1 y √n·σ₂(A) → 2.
    # La convergencia es lenta y con colas pesadas: usamos la mediana de 5 semillas.
    n = 1024
    s1, s2 = [], []
    for seed in range(5):
        s = np.linalg.svd(markov_attention_matrix(n, rng=seed), compute_uv=False)
        s1.append(s[0])
        s2.append(np.sqrt(n) * s[1])
    assert np.median(s1) == pytest.approx(1, abs=0.02)
    assert np.median(s2) == pytest.approx(2, rel=0.15)


def test_layer_norm_filas_centradas_y_de_norma_uno():
    X = np.random.default_rng(0).normal(size=(10, 30)) * 1e-3
    Y = layer_norm(X)
    np.testing.assert_allclose(Y.mean(axis=1), 0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(Y, axis=1), 1, atol=1e-6)


@pytest.mark.parametrize("attention", ["softmax", "markov"])
def test_red_coincide_con_la_formula(attention):
    n, d, L = 12, 20, 3
    X = isometric_input(n, d, rng=0)
    layers = init_attention_network(L, n, d, attention=attention, rng=1)
    for fix in (False, True):
        Xs = attention_only_network(X, fix=fix, layers=layers)
        assert len(Xs) == L + 1
        np.testing.assert_array_equal(Xs[0], X)
        x = X
        for layer in layers:
            A = layer_attention(x, layer)
            if fix:
                A = A - 1 / n
            x = A @ x @ layer["W_V"]
        np.testing.assert_allclose(Xs[-1], x)


def test_pesos_de_la_red():
    n, d = 8, 300
    (layer,) = init_attention_network(1, n, d, sigma=2.0, sigma_V=3.0, rng=0)
    assert layer["W_Q"].std() == pytest.approx(2.0, rel=0.02)
    assert layer["W_V"].std() == pytest.approx(3.0, rel=0.02)
    (layer,) = init_attention_network(1, n, d, attention="markov", rng=0)
    assert set(layer) == {"G", "W_V"} and layer["G"].shape == (n, n)
    with pytest.raises(ValueError):
        init_attention_network(1, n, d, attention="otra")


def test_red_reproducible_con_semilla():
    X = isometric_input(16, rng=0)
    a = attention_only_network(X, 4, rng=5)[-1]
    np.testing.assert_array_equal(a, attention_only_network(X, 4, rng=5)[-1])


def test_sin_arreglo_colapsa_y_con_arreglo_no():
    # Modelo de las autoras ("A" frente a "A⊥ + LN"): sin arreglo, el rango
    # colapsa a 1 en pocas capas; con arreglo se mantiene muy por encima.
    n, L = 128, 8
    X = isometric_input(n, rng=0)
    layers = init_attention_network(L, n, n, attention="markov", rng=1)
    sin = attention_only_network(X, layers=layers)
    con = attention_only_network(X, fix=True, layernorm=True, layers=layers)
    assert stable_rank(sin[-1]) < 1.01
    assert stable_rank(con[-1]) > 3


def test_identidad_y_referencia_sin_gap():
    n = 64
    X = isometric_input(n, rng=0)
    layers = init_attention_network(6, n, n, attention="identity", rng=1)
    np.testing.assert_array_equal(layer_attention(X, layers[0]), np.eye(n))
    Xs = attention_only_network(X, layers=layers)
    # Con A = I solo queda el producto de las W_V: el rango baja igualmente
    assert stable_rank(Xs[-1]) < stable_rank(X) / 4


@pytest.mark.parametrize("skip,escala", [(True, 1.0), ("upscaled", 1 / np.sqrt(20))])
def test_conexion_residual(skip, escala):
    n, d = 12, 20
    X = isometric_input(n, d, rng=0)
    layers = init_attention_network(2, n, d, attention="markov", rng=1)
    x = X
    for layer in layers:
        x = x + escala * layer_attention(x, layer) @ x @ layer["W_V"]
    np.testing.assert_allclose(attention_only_network(X, skip=skip, layers=layers)[-1], x)


def test_softmax_con_arreglo_sin_layernorm_avisa():
    X = isometric_input(64, rng=0)
    with pytest.raises(FloatingPointError, match="layernorm"):
        attention_only_network(X, 12, fix=True, rng=1)
    # con LayerNorm funciona
    attention_only_network(X, 12, fix=True, layernorm=True, rng=1)


def test_layers_junto_con_otros_parametros_da_error():
    X = isometric_input(8, rng=0)
    layers = init_attention_network(2, 8, 8, rng=0)
    with pytest.raises(ValueError, match="sigma"):
        attention_only_network(X, layers=layers, sigma=2.0)
    with pytest.raises(ValueError, match="rng"):
        attention_only_network(X, layers=layers, rng=3)


def test_stable_rank_cov_es_el_de_X_Xt():
    X = np.random.default_rng(0).normal(size=(30, 12))
    assert stable_rank_cov(X) == pytest.approx(stable_rank(X @ X.T))
    assert stable_rank_cov(np.eye(7)) == pytest.approx(7)
    assert stable_rank_cov(np.diag([2.0, 1.0])) == pytest.approx(1 + 1 / 16)
    assert stable_rank_cov(np.zeros((3, 3))) == 0.0


def test_flag_identity_reutiliza_los_W_V():
    n = 16
    X = isometric_input(n, rng=0)
    layers = init_attention_network(3, n, n, rng=1)
    x = X
    for layer in layers:
        x = x @ layer["W_V"]
    for fix in (False, True):
        np.testing.assert_allclose(
            attention_only_network(X, fix=fix, identity=True, layers=layers)[-1], x
        )
