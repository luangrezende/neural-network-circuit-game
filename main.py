"""Abre a janela do simulador.

    python main.py                          Interlagos, algoritmo genético
    python main.py --track original --algo es --seed 3
"""

import argparse
import os

ALGORITMOS = ['aleatorio', 'subida', 'genetico', 'es']


def main():
    p = argparse.ArgumentParser(description='Cars learning to drive with small neural networks.')
    p.add_argument('--track', default='interlagos',
                   help='track name in tracks/ (interlagos, original, custom) or a path to a .json')
    p.add_argument('--algo', default='genetico', choices=ALGORITMOS,
                   help='learning algorithm; keys 1-4 switch it while running')
    p.add_argument('--seed', type=int, help='random seed, to repeat a run exactly')
    p.add_argument('--speed', type=int, default=1, choices=[1, 2, 4, 8, 16, 32],
                   help='simulation steps per drawn frame (+/- change it while running)')
    args = p.parse_args()

    # A pista é lida quando o pacote sim é importado, então a escolha tem que vir antes do import.
    os.environ['NNCG_TRACK'] = args.track

    import numpy as np
    from sim.visualization import SimuladorAprendizado

    if args.seed is not None:
        np.random.seed(args.seed)
    simulador = SimuladorAprendizado(args.algo)
    simulador.semente = args.seed
    simulador.idx_velocidade = simulador.VELOCIDADES.index(args.speed)
    simulador.iniciar_animacao()


if __name__ == '__main__':
    main()
