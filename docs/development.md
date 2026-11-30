# Development

Reference for [Neural Network Circuit Game](../README.md).

## Code layout

```
.
├── main.py               # opens the window (--track, --algo, --seed, --speed)
├── benchmark.py          # runs training without a window and compares algorithms
├── track_editor.py       # draw a track, saves tracks/custom.json
├── config.json           # physics, rewards, population, colours
├── tracks/               # interlagos.json, original.json, custom.json
├── tests/                # pytest
└── sim/
    ├── neural_network.py # 8-14-2 network, mutation, crossover, weights as a vector
    ├── algorithms.py     # random search, hill climbing, genetic algorithm, evolution strategy
    ├── simulation.py     # training loop (no UI)
    ├── track.py          # track geometry, distance field, car physics
    └── visualization.py  # matplotlib window
```

The core (`track.py`, `simulation.py`, `neural_network.py`, `algorithms.py`) is plain Python and NumPy with no
rendering. `SimuladorBase` in `sim/simulation.py` runs a generation and scores every car; the selected algorithm
then returns the next 80 networks together with where each one came from, which the window uses to colour the
cars. `SimuladorAprendizado` in `sim/visualization.py` adds the window: the track, trails and chart are drawn once
per generation and kept as a background, and each frame only redraws the cars, the text on the track and the network on top (blitting).
While the camera follows the leader the track view moves every frame, so the track axes are redrawn each frame
instead.
Collision uses a precomputed distance field of the track, and the forward pass runs for all cars in one batched
NumPy call.

`tkinter` is used only by the track editor, for copy and paste of the track name.

## Adding an algorithm

An algorithm is a class in `sim/algorithms.py` with:

- `chave`, `titulo`, `resumo` (two or three sentences; the panel wraps them to its width) and `legenda` (origin
  type and label for each car colour it uses);
- `populacao_inicial(n)` returning `(networks, origins)`;
- `proxima_geracao(sim, fitness)` returning `(networks, origins, info)`, where `info` may hold `taxa` (noise size),
  `modo` (phase name) and `detalhe` (a short note on what it did).

Register it in `ALGORITMOS` and `ORDEM`; the position in `ORDEM` is its key in the window. New origin types need a
colour in `cores_origem` in `config.json`.

## Tracks

A track is a JSON file in `tracks/`:

| Key | |
|---|---|
| `nome` | Name shown on screen |
| `pontos_controle` | Closed list of `[x, y]` points (last equals first), joined by a Catmull-Rom spline |
| `pontos_por_segmento` | Spline points between two control points (default 40) |
| `largura_pista` | Track width |
| `largada`, `chegada` | Start and finish line: centre, width, angles |

`NNCG_TRACK` (set by `main.py --track`) picks the file before the `sim` package is imported. `interlagos.json`
was generated from the OpenStreetMap raceway ways of Autódromo José Carlos Pace: the oneway segments were chained
into the lap, projected to metres, resampled every 80 m, rotated to fit the window and moved so the start line is
on the main straight.

## Configuration

All simulation parameters live in `config.json`:

| Section | Key parameters |
|---|---|
| `carros` | max speed, speed change per step (acceleration and braking), turn angle, car size |
| `deteccao_volta` | how far from the line and how much of the lap counts as a lap |
| `simulacao` | population size, target laps, survivors and newcomers for the genetic algorithm, no-progress window |
| `recompensas` | weights for wall distance, speed, centreline progress; lap reward, lap-time bonus, personal-best bonus |
| `penalidades` | off-track, wall-ahead, wrong-way and too-slow penalties, how they grow per lap, continuous-loss rule |

What each reward and penalty does, with the current values, is in
[How a car is scored](../README.md#how-a-car-is-scored).
| `visualizacao` | sensor rays on at start |
| `tema`, `cores_origem` | window colours, car colour per origin |
| `cores_ui` | track editor colours and the per-car event log |

## Tests

```bash
pip install -r requirements.txt -r requirements-dev.txt
ruff check --select F .
pytest -q
```

`tests/test_regressao.py` checks that the genetic algorithm with seed 8 on the original track still finishes in
generation 15 with a 424-frame lap, exactly as in v1. The same tests run on every push (`.github/workflows/tests.yml`).

## Building the executable

Pushing a tag like `v2.0.0` runs `.github/workflows/release.yml`, which builds a single-file executable with
PyInstaller (`neural_network_circuit_game.spec`) on Windows and attaches it to a GitHub Release as a `.zip`.
To build locally:

```bash
pip install pyinstaller
pyinstaller neural_network_circuit_game.spec
```
