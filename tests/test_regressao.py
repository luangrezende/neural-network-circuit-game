"""O algoritmo genético da v2 tem que repetir o treino da v1 para a mesma semente."""

import numpy as np

from sim.simulation import SimuladorBase


def test_genetico_semente_8_igual_a_v1():
    np.random.seed(8)
    sim = SimuladorBase('genetico')
    for _ in range(40):
        sim.rodar_tentativa()
        if sim.vencedor is not None:
            break
        sim.evoluir_geracao()
    assert sim.vencedor is not None
    assert sim.geracao + 1 == 15
    assert sim.record_global_volta == 424
