# game-of-life

Conway's Game of Life and a small cellular-automata toolkit, vectorized in NumPy.

The board is a 2-D array with **toroidal** (wrap-around) boundaries. One
generation is two array operations — count every cell's neighbours with a single
convolution, then apply a lookup table — so there is no Python loop over cells.
Conway's Life is the default rule; any `B{birth}/S{survival}` rulestring works.

![The Gosper glider gun streaming gliders across a toroidal board](figures/glider_gun.gif)

## The rule

Life is the totalistic rule **B3/S23** on a square grid where each cell has eight
neighbours:

- a **dead** cell with **exactly 3** live neighbours is **born**;
- a **live** cell with **2 or 3** live neighbours **survives**;
- every other cell is dead next generation.

That is all of it. The variety — still lifes, oscillators, gliders, guns —
emerges entirely from those two numbers.

## The convolution trick

The only real work per generation is counting each cell's live neighbours. Doing
that cell by cell is an eight-fold nested loop; instead, convolve the board with

```
1 1 1
1 0 1
1 1 1
```

using `scipy.signal.convolve2d(..., boundary="wrap")`. The centre is zero so a
cell never counts itself, and `boundary="wrap"` makes the edges periodic in one
call — the whole neighbour count is a single vectorized operation. The rule is
then two boolean lookup tables (one for birth counts, one for survival counts)
indexed by the neighbour array, which is why an arbitrary `B/S` rule costs no
more than Life:

```python
alive    = board.astype(bool)
born     = ~alive & birth_lut[neighbours]      # dead cell, birth count
survives =  alive & survival_lut[neighbours]   # live cell, survival count
next     = born | survives
```

## Quick start

```python
from life import Grid

# A glider on a 20x20 toroidal board.
g = Grid.empty((20, 20)).place("glider")
g.step(4)
print(g.population)        # 5 — a glider is five cells, forever

# A glider returns to its start shape shifted by (+1, +1) every 4 generations.
import numpy as np
start = Grid.empty((30, 30)).place("glider")
moved = start.evolved(4).cells
assert np.array_equal(moved, np.roll(np.roll(start.cells, 1, 0), 1, 1))
```

## Patterns

The pattern library stores each shape as `(row, col)` coordinates, grouped by
behaviour:

| kind        | patterns                          | behaviour                                   |
|-------------|-----------------------------------|---------------------------------------------|
| still lifes | `block`, `beehive`, `loaf`        | never change                                |
| oscillators | `blinker`, `toad`, `beacon`       | period 2                                    |
|             | `pulsar`                          | period 3                                    |
| spaceships  | `glider`                          | translates `(+1, +1)` every 4 generations   |
|             | `lwss` (lightweight spaceship)    | translates 2 cells every 4 generations      |
| guns        | `gosper_glider_gun`               | emits one glider every 30 generations       |

![A montage of the named patterns](figures/patterns.png)

```python
from life import get_pattern, to_board, pattern_names

pattern_names()            # ['beacon', 'beehive', 'blinker', 'block', ...]
get_pattern("pulsar")      # (48, 2) array of live-cell coordinates
board = to_board("lwss", pad=2)   # render a pattern onto its own board
```

The **Gosper glider gun** is the interesting one: its population is *unbounded*.
The gun itself is 36 cells and returns to that configuration every 30
generations, but each cycle releases a 5-cell glider that sails away. Measured on
a 100×100 board over the first six emissions, the population is exactly:

```
generation:  0   30   60   90  120  150  180
population: 36   41   46   51   56   61   66     (+5 every 30 generations)
```

## Rulesets

Beyond Life, any two-state totalistic rule is available. Rulestrings parse in
either order and any case (`b3/s23`, `S23/B3`), and round-trip through
`Rule.format()`.

| preset          | rulestring       | note                                    |
|-----------------|------------------|-----------------------------------------|
| `LIFE`          | `B3/S23`         | Conway's Life                           |
| `HIGHLIFE`      | `B36/S23`        | adds birth on 6 (has a replicator)      |
| `DAY_AND_NIGHT` | `B3678/S34678`   | symmetric under swapping live/dead      |
| `SEEDS`         | `B2/S`           | nothing survives; everything explodes   |

```python
from life import Grid, HIGHLIFE, Rule

g = Grid.random((60, 60), density=0.3, seed=2026, rule=HIGHLIFE)
g.step(50)

Rule.parse("B36/S23") == HIGHLIFE      # True
```

## Examples

Each script runs headless (Matplotlib's Agg backend) and writes into `figures/`:

```bash
python examples/glider_gun.py     # -> figures/glider_gun.gif   (the animation above)
python examples/oscillators.py    # -> figures/patterns.png     (the montage above)
python examples/random_soup.py    # -> figures/random_soup.png
```

`random_soup.py` evolves a seeded 100×100 field at 30% density and plots its
population over time. It decays from **2950** live cells to **808** over 300
generations — a 73% drop — then flattens as the field freezes into blocks,
beehives and blinkers:

![Population of a random soup decaying and settling](figures/random_soup.png)

## Tests

The suite checks the **rules**, not just that the code runs. Every assertion is
exact and deterministic:

- the vectorized neighbour count equals a brute-force per-cell count on random
  boards, and is genuinely toroidal;
- still lifes are unchanged after 1 and after 100 generations;
- `blinker`, `toad`, `beacon` have period 2 (and differ after 1 step); `pulsar`
  has period 3;
- the glider is its start shifted `(+1, +1)` after exactly 4 generations; the
  LWSS is shifted 2 cells after 4;
- the Gosper gun's population grows by exactly 5 every 30 generations;
- rulestrings round-trip, and non-Life presets (HighLife's birth-on-6, Seeds
  having no survivors) behave as documented.

```bash
pip install -r requirements.txt
python -m pytest -q          # 41 passed
```

## Layout

```
life/
  grid.py       toroidal board + vectorized step (the engine)
  rules.py      Rule type, B/S parsing, named presets
  patterns.py   named patterns as coordinates
  plotting.py   headless board / montage / GIF helpers
tests/          rule-validating pytest suite
examples/       runnable scripts that save figures & GIFs
```

## Install

```bash
git clone https://github.com/Wei-Chen-7/game-of-life
cd game-of-life
pip install -r requirements.txt
```

Requires Python ≥ 3.10. Depends on NumPy, SciPy, Matplotlib and Pillow.

## License

MIT — see [LICENSE](LICENSE).
