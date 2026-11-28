import numpy as np

from sim.neural_network import RedeNeuralCarrinho


def test_forward_batch_igual_a_rede_por_rede():
    np.random.seed(0)
    redes = [RedeNeuralCarrinho() for _ in range(5)]
    sensores = np.random.rand(5, 8)
    acoes = RedeNeuralCarrinho.forward_batch(redes, sensores)
    for rede, s, a in zip(redes, sensores, acoes):
        _, saida = rede.ativacoes(s)
        assert np.isclose(a[0], (saida[0] - 0.5) * 2)
        assert np.isclose(a[1], saida[1])


def test_vetor_ida_e_volta():
    rede = RedeNeuralCarrinho()
    v = rede.para_vetor()
    assert v.shape == (156,)
    copia = RedeNeuralCarrinho.de_vetor(v)
    np.testing.assert_array_equal(copia.para_vetor(), v)
    v[0] += 1  # a cópia não divide memória com o vetor
    assert copia.W1[0, 0] != v[0]


def test_crossover_so_usa_pesos_dos_pais():
    np.random.seed(1)
    a, b = RedeNeuralCarrinho(), RedeNeuralCarrinho()
    va, vb = a.para_vetor(), b.para_vetor()
    a.crossover(b)
    filho = a.para_vetor()
    assert np.all((filho == va) | (filho == vb))
    assert np.any(filho != va) and np.any(filho != vb)


def test_mutar_mexe_em_todos_os_pesos():
    rede = RedeNeuralCarrinho()
    antes = rede.para_vetor()
    rede.mutar(0.1)
    assert np.all(rede.para_vetor() != antes)
