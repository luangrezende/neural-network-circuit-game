"""Compara os algoritmos sem abrir janela: várias sementes, uma linha por execução.

    python benchmark.py                                   todos os algoritmos, sementes 1-3, Interlagos
    python benchmark.py --track original --algos genetico es --seeds 1 2 3 4 5 --max-gens 200

Cada execução para quando um carro completa as voltas do objetivo ou quando chega a --max-gens.
"""

import argparse
import csv
import os
import time

ALGORITMOS = ['aleatorio', 'subida', 'genetico', 'es']


def rodar(algo, semente, max_gens):
    import numpy as np
    from sim.simulation import SimuladorBase

    np.random.seed(semente)
    sim = SimuladorBase(algo)
    inicio = time.time()
    for _ in range(max_gens):
        sim.rodar_tentativa()
        if sim.vencedor is not None:
            break
        sim.evoluir_geracao()
    terminou = sim.vencedor is not None
    # a geração vencedora não passa por evoluir_geracao, então a distância dela vem dos carros
    distancias = sim.historico_dist_melhor + [max(c.voltas_completas for c in sim.carrinhos)] * terminou
    return {
        'algo': algo,
        'seed': semente,
        'generations': sim.geracao + 1 if terminou else sim.geracao,
        'finished': terminou,
        'first_lap_gen': sim.primeira_volta_geracao or '',
        'best_laps': round(max(distancias, default=0.0), 2),
        'best_lap_frames': sim.record_global_volta or '',
        'seconds': round(time.time() - inicio, 1),
    }


def main():
    p = argparse.ArgumentParser(description='Run training without a window and compare algorithms.')
    p.add_argument('--track', default='interlagos')
    p.add_argument('--algos', nargs='+', default=ALGORITMOS, choices=ALGORITMOS)
    p.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3])
    p.add_argument('--max-gens', type=int, default=150)
    p.add_argument('--csv', help='also write the rows to this file')
    args = p.parse_args()

    os.environ['NNCG_TRACK'] = args.track

    linhas = []
    cab = f'{"algo":<10} {"seed":>4} {"gens":>5} {"done":>5} {"1st lap":>8} {"laps":>6} {"lap fr":>7} {"secs":>6}'
    print(cab)
    print('-' * len(cab))
    for algo in args.algos:
        for semente in args.seeds:
            r = rodar(algo, semente, args.max_gens)
            linhas.append(r)
            print(f'{r["algo"]:<10} {r["seed"]:>4} {r["generations"]:>5} {"yes" if r["finished"] else "no":>5} '
                  f'{r["first_lap_gen"]!s:>8} {r["best_laps"]:>6} {r["best_lap_frames"]!s:>7} {r["seconds"]:>6}',
                  flush=True)

    if args.csv:
        with open(args.csv, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(linhas[0]))
            w.writeheader()
            w.writerows(linhas)


if __name__ == '__main__':
    main()
