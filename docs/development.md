# Development

Reference for [Neural Network Circuit Game](../README.md).

## Code layout

```
.
├── main.py               # entry point
├── track_editor.py       # interactive track editor
├── config.json           # simulation hyperparameters
├── track.json            # active track (control points + width)
├── requirements.txt
└── sim/
    ├── neural_network.py # feedforward net + genetic operators
    ├── simulation.py     # genetic algorithm loop (no UI)
    ├── track.py          # track geometry, SDF, car physics
    └── visualization.py  # matplotlib rendering layer
```

The simulation core (`sim/track.py`, `sim/simulation.py`, `sim/neural_network.py`) is plain Python and NumPy with
no rendering. `SimuladorBase` in `sim/simulation.py` owns the genetic loop; `SimuladorAprendizado` in
`sim/visualization.py` extends it with Matplotlib real-time rendering (blitting). Collision uses a precomputed
signed distance field of the track, and the network's forward pass runs for all cars in one batched NumPy call.

`tkinter` is used only by the track editor, for copy and paste of the track name.

## Configuration

All simulation parameters live in `config.json`:

| Section | Key parameters |
|---|---|
| `carros` | max speed, turn angle, car size |
| `deteccao_volta` | how far from the line and how much of the lap counts as a lap |
| `simulacao` | population size, target laps, top survivors, random newcomers per generation |
| `recompensas` | weights for centerline adherence, speed, lap progress |
| `penalidades` | collision penalty, wrong-way penalty, slow-car penalty |
| `visualizacao` | sensor overlay |
| `cards`, `cores_ui` | panel sizes and colours |

## Building the executable

Pushing a tag like `v1.2.0` runs `.github/workflows/release.yml`, which builds a single-file executable with
PyInstaller (`neural_network_circuit_game.spec`) on Windows and attaches it to a GitHub Release as a `.zip`.
To build locally:

```bash
pip install pyinstaller
pyinstaller neural_network_circuit_game.spec
```
