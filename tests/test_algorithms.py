from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from sim.algorithms import ALGORITMOS, ORDEM, ALEATORIO

N = 80


def _sim_falso(algoritmo, geracao=0, gens_sem_melhora=0):
    redes, origens = algoritmo.populacao_inicial(N)
    return SimpleNamespace(cerebros=redes, origens=origens, populacao_size=N,
                           geracao=geracao, gens_sem_melhora=gens_sem_melhora)


def test_ordem_cobre_todos():
    assert sorted(ORDEM) == sorted(ALGORITMOS)


@pytest.mark.parametrize('chave', ORDEM)
def test_proxima_geracao_tem_80_redes_com_origem_da_legenda(chave):
    np.random.seed(0)
    algo = ALGORITMOS[chave]()
    sim = _sim_falso(algo)
    assert len(sim.cerebros) == N
    assert {t for t, _ in sim.origens} == {ALEATORIO}

    tipos_validos = {t for t, _ in algo.legenda}
    for _ in range(3):
        fitness = np.random.rand(N) * 100
        redes, origens, info = algo.proxima_geracao(sim, fitness)
        assert len(redes) == len(origens) == N
        assert {t for t, _ in origens} <= tipos_validos
        assert 'detalhe' in info
        sim.cerebros, sim.origens = redes, origens


def test_genetico_mantem_os_10_melhores_sem_mudanca():
    np.random.seed(0)
    algo = ALGORITMOS['genetico']()
    sim = _sim_falso(algo, geracao=40)
    fitness = np.arange(N, dtype=float)
    redes, origens, _ = algo.proxima_geracao(sim, fitness)
    contagem = Counter(t for t, _ in origens)
    assert contagem == {'sobrevivente': 10, 'aleatorio': 10, 'mutado': contagem['mutado'],
                        'cruzado': contagem['cruzado']}
    assert contagem['mutado'] + contagem['cruzado'] == 60
    for k, i in enumerate(range(N - 1, N - 11, -1)):
        np.testing.assert_array_equal(redes[k].para_vetor(), sim.cerebros[i].para_vetor())


def test_genetico_aumenta_o_ruido_quando_empaca():
    algo = ALGORITMOS['genetico']()
    taxas = [algo.parametros(_sim_falso(algo, geracao=50, gens_sem_melhora=s))[0] for s in (0, 15, 30, 60)]
    assert taxas == sorted(taxas) and taxas[0] < taxas[-1]


def test_busca_aleatoria_guarda_o_recorde():
    np.random.seed(0)
    algo = ALGORITMOS['aleatorio']()
    sim = _sim_falso(algo)
    fitness = np.zeros(N)
    fitness[7] = 50
    redes, _, _ = algo.proxima_geracao(sim, fitness)
    np.testing.assert_array_equal(redes[0].para_vetor(), sim.cerebros[7].para_vetor())


def test_es_centro_e_media_ponderada_dos_melhores():
    np.random.seed(0)
    algo = ALGORITMOS['es']()
    sim = _sim_falso(algo)
    redes, _, _ = algo.proxima_geracao(sim, np.random.rand(N))
    sim.cerebros = redes
    fitness = np.random.rand(N)
    redes2, _, _ = algo.proxima_geracao(sim, fitness)
    melhores = np.argsort(fitness, kind='stable')[::-1][:algo.MU]
    esperado = algo.pesos @ np.array([sim.cerebros[i].para_vetor() for i in melhores])
    np.testing.assert_allclose(redes2[0].para_vetor(), esperado)
