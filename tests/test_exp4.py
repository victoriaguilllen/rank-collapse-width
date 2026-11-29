import numpy as np
import pytest
import torch

from attention import attention_only_network, init_attention_network, isometric_input
from exp4_gradients import _a_torch, norma_gradiente, norma_gradiente_exacta, red_torch


@pytest.mark.parametrize("attention", ["softmax", "markov"])
@pytest.mark.parametrize("fix,identity", [(False, False), (True, False), (False, True)])
def test_red_torch_igual_que_numpy(attention, fix, identity):
    n, d, L = 10, 14, 4
    X = isometric_input(n, d, rng=0)
    layers = init_attention_network(L, n, d, attention=attention, rng=1)
    esperado = attention_only_network(X, fix=fix, identity=identity, layernorm=True, layers=layers)
    obtenido = red_torch(torch.as_tensor(X), _a_torch(layers), fix=fix, identity=identity)
    for a, b in zip(esperado, obtenido):
        np.testing.assert_allclose(b.numpy(), a, rtol=1e-10, atol=1e-12)


def test_norma_exacta_coincide_con_el_jacobiano_completo():
    n, d, L, ell = 5, 5, 3, 2
    X = isometric_input(n, d, rng=0)
    layers = init_attention_network(L, n, d, rng=1)
    capas = _a_torch(layers)
    Xt = torch.as_tensor(X)

    def salida(W):
        return torch.stack(red_torch(Xt, capas, fix=True, W_V=W, ell=ell)[ell:])

    J = torch.autograd.functional.jacobian(salida, capas[ell - 1]["W_V"])
    esperado = J.reshape(L - ell + 1, -1).norm(dim=1).numpy()
    np.testing.assert_allclose(norma_gradiente_exacta(X, layers, ell, fix=True), esperado, rtol=1e-10)


@pytest.mark.parametrize("attention", ["softmax", "markov"])
def test_estimacion_con_direcciones_aleatorias(attention):
    # E‖J E‖² = ‖J‖²: con muchas direcciones la estimación se acerca a la exacta
    n, d, L, ell = 6, 6, 4, 2
    X = isometric_input(n, d, rng=0)
    layers = init_attention_network(L, n, d, attention=attention, rng=1)
    exacta = norma_gradiente_exacta(X, layers, ell, fix=True)
    estimada = norma_gradiente(X, layers, ell, k=2000, rng=0, fix=True)
    np.testing.assert_allclose(estimada, exacta, rtol=0.05)
