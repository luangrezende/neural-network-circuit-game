# Neural Network Circuit Game

[![Download](https://img.shields.io/github/v/release/luangrezende/neural-network-circuit-game?label=Download%20Windows%20EXE&style=for-the-badge&logo=github&color=2ea043)](https://github.com/luangrezende/neural-network-circuit-game/releases/latest)

Watch 80 cars learn to drive Interlagos, or a track you draw, and switch between four learning algorithms while it
runs to see how each one finds better drivers. About 2,700 lines of Python and NumPy, with no deep-learning
framework.

![Generations on Interlagos: car colours show where each network came from](docs/media/v2-interlagos.gif)

*Interlagos, genetic algorithm. White cars survived from the last generation, blue ones are mutated copies, lilac
ones mix two parents and orange ones are brand new. The yellow car is the leader, and the panels below follow it.*

Every car is a small neural network reading seven distance sensors. The whole population drives at once; when the
last car stops, each one gets a score and the chosen algorithm builds the next 80 networks from those scores. There
is no backpropagation: weights only change by copying, mixing and adding noise.

**Status:** hobby project (v2.0.0, November 2026), maintained when I have time. Runs from source on Python 3.11+ and
as a Windows executable; [issues](https://github.com/luangrezende/neural-network-circuit-game/issues) are welcome.
[MIT licensed](LICENSE).

## What you see on screen

| On the track | Meaning |
|---|---|
| Car colour | Where its network came from: white kept or copied as is, blue mutated, lilac crossed from two parents, orange brand new. The legend with counts is in the algorithm panel |
| Yellow car with a ring | The leader right now. The bottom panels show its controls and its network |
| White rays | The leader's 7 sensors. The tip turns red when a wall is close |
| White lines | The path of the best car in each of the last few generations, the newest brightest |
| Faint red x | Every place a car has left the track so far. Hot spots are the hard corners |
| 25% / 50% / 75% | How far around the lap a car has got. Small arrows show the driving direction |

Scroll the mouse wheel over the track to zoom in where the pointer is, and press `0` to see the whole track again.
The *follow the leader* button (or `f`) puts the camera on the leading car so you can watch it drive; scrolling
while following changes how close the camera is.

![The camera following the leader](docs/media/v2-follow.gif)

When a generation ends, a box sums it up: how far the best car got, how many crashed or stalled, and what the
algorithm did to build the next one. The chart at the bottom left tracks the best and average distance, in laps,
for every generation.

## Four ways to learn

Press `1` to `4` at any time to restart training with another algorithm. They share the track, the cars and the
score; only the step from one generation to the next changes.

| Key | Algorithm | How the next generation is built |
|---|---|---|
| `1` | Random search | 79 new random networks plus the best one ever seen. It does not learn, which makes it a good baseline |
| `2` | Hill climbing | One champion, 79 copies of it with random noise. The best car becomes the next champion |
| `3` | Genetic algorithm | The 10 best survive; 60 children copy or mix two of them with mutation; 10 random newcomers keep variety. Noise grows when progress stalls |
| `4` | Evolution strategy | One centre network and 79 noisy versions of it. The new centre is a weighted average of the 10 best, so it moves in the direction that raised the score: a gradient estimate without backpropagation |

`benchmark.py` runs them without a window. On Interlagos, 3 seeds each, up to 250 generations:

| Algorithm | First lap, generation (seeds 1 / 2 / 3) | 10 laps, generation (seeds 1 / 2 / 3) |
|---|---|---|
| Random search | never (best car: 8% of a lap) | never |
| Hill climbing | 69 / 123 / 38 | 75 / 125 / 56 |
| Genetic algorithm | 109 / 114 / never (64% of a lap) | 163 / 124 / never |
| Evolution strategy | 248 / 220 / 124 | never (4.6 laps) / 227 / 182 |

Random search never gets past the first corner. On this track the simple hill climber is the fastest, and the
genetic algorithm and the evolution strategy each miss once in 250 generations: one seed can change the result a
lot, which is part of what is worth watching. Reproduce it with
`python benchmark.py --seeds 1 2 3 --max-gens 250`.

## Getting started

### Windows executable

Download the latest `.zip` from [Releases](https://github.com/luangrezende/neural-network-circuit-game/releases/latest),
extract it and run `neural-network-circuit-game.exe`. No Python needed. The executable is not code-signed, so
Windows SmartScreen may ask you to confirm. Options such as `--track original` also work on the `.exe`.

### From source

Python 3.11 or newer:

```bash
git clone https://github.com/luangrezende/neural-network-circuit-game.git
cd neural-network-circuit-game
python -m venv .venv
.venv\Scripts\activate        # Linux / macOS: source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

On Windows, `run.cmd` does the same, using [uv](https://docs.astral.sh/uv/) when it is installed.

```bash
python main.py --track original --algo es --seed 3 --speed 4
```

| Option | Default | |
|---|---|---|
| `--track` | `interlagos` | `interlagos`, `original`, `custom` (from the editor) or a path to a track `.json` |
| `--algo` | `genetico` | `aleatorio`, `subida`, `genetico` or `es` (keys `1` to `4`) |
| `--seed` | random | Same seed, same training run |
| `--speed` | `1` | Simulation steps per drawn frame: 1, 2, 4, 8, 16 or 32 |

### Keys

| Key | |
|---|---|
| `1` to `4` | Restart with another algorithm |
| `space` | Pause |
| `+` / `-` | Speed up or slow down (1x to 32x) |
| `n` | Finish the current generation instantly |
| `s` / `t` / `d` | Sensor rays, trails, crash marks on or off |
| `f` | Follow the leader with the camera |
| mouse wheel / `0` | Zoom in and out / whole track |
| `h` | Help |
| `q` | Quit |

Training ends when a car completes 10 laps. Run from source, it then saves the winning network's weights, the
generation, the algorithm and the best lap time to `resultados.json`.

### Draw your own track

```bash
python track_editor.py
python main.py --track custom
```

Click to place control points, set the width with the slider and save. The start line sits between the first two
points, and the editor writes `tracks/custom.json`.

## The neural network

```
8 inputs (7 distance sensors + speed)
        ↓
   14 hidden units  (sigmoid)
        ↓
 2 outputs: steer (-1..+1), throttle (0..1)  (sigmoid)
```

156 weights in total. Population size, rewards, penalties and car physics are all in `config.json`; the code
layout, the track format and how the executable is built are in [docs/development.md](docs/development.md).

## Why not NEAT-Python or ML-Agents?

[NEAT-Python](https://github.com/CodeReclaimers/neat-python) evolves the network's shape as well as its weights, and
[Unity ML-Agents](https://github.com/Unity-Technologies/ml-agents) trains agents with reinforcement learning inside
a game engine. Use them for real projects. This one is meant to be read and watched: a fixed 8-14-2 network, four
short learning loops side by side, physics and collision in NumPy, all small enough to follow in an afternoon.

## Credits

The Interlagos layout (Autódromo José Carlos Pace, São Paulo) comes from
[OpenStreetMap](https://www.openstreetmap.org/), © OpenStreetMap contributors, under the
[ODbL](https://opendatacommons.org/licenses/odbl/). It is scaled to 1 unit = 20 m and widened so the cars fit.

## License

[MIT](LICENSE).
