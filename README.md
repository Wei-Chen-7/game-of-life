# game-of-life

Conway's Game of Life and a small cellular-automata toolkit, vectorized in NumPy.

The board is a 2-D array with **toroidal** (wrap-around) boundaries. One
generation is two array operations — count every cell's neighbours with a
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

The centre is zero so a cell never counts itself. Put a one there and the kernel
becomes separable: add up three rows, then three columns, and subtract the cell
again at the end. That is five array operations on small integers, and it gives
the same counts as `scipy.signal.convolve2d(..., boundary="wrap")` many times
faster. Copying the board into a frame one cell larger, filled from the opposite
edges, makes the edges periodic.

The rule is then two boolean lookup tables (one for birth counts, one for
survival counts) indexed by the neighbour array, which is why an arbitrary `B/S`
rule costs no more than Life:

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

| kind        | patterns                                              | behaviour                                   |
|-------------|-------------------------------------------------------|---------------------------------------------|
| still lifes | `block`, `beehive`, `loaf`, `tub`, `boat`, `ship`, `pond` | never change                            |
| oscillators | `blinker`, `toad`, `beacon`                           | period 2                                    |
|             | `pulsar`                                              | period 3                                    |
| spaceships  | `glider`                                              | translates `(+1, +1)` every 4 generations   |
|             | `lwss` (lightweight spaceship)                        | translates 2 cells every 4 generations      |
| guns        | `gosper_glider_gun`                                   | emits one glider every 30 generations       |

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

## Loading patterns from the wild

Life patterns are distributed as **RLE**, so any pattern from LifeWiki or Golly
can be pasted in directly:

```python
from life import Grid, parse_rle

pattern = parse_rle("""
#N Gosper glider gun
x = 36, y = 9, rule = B3/S23
24bo$22bobo$12b2o6b2o12b2o$11bo3bo4b2o12b2o$2o8bo5bo3b2o$2o8bo3bob2o
4bobo$10bo5bo7bo$11bo3bo$12b2o!
""")

pattern.name          # 'Gosper glider gun'
pattern.population    # 36
grid = Grid.empty((100, 100)).place(pattern.coordinates(), top=1, left=1)
```

`format_rle` writes the format back out. This doubles as a check on the pattern
library: the test suite decodes the canonical gun file above and asserts it
equals the coordinates typed into `life/patterns.py`, so the hand-entered
patterns are validated against an outside source rather than against themselves.

## What a soup leaves behind

`life.census` names the debris left by a random field. It evolves the soup until
the board repeats a state, splits it into clumps, evolves each clump on its own
to measure its period and how far it travels, and matches the result against the
pattern library up to translation, the eight square symmetries and any phase.

![A settled soup and a tally of the objects in twelve soups](figures/census.png)

Two details matter more than they look:

- **Objects two cells apart are not independent.** The dead cell between them
  counts live neighbours from both, so it can come alive and the pair evolves as
  one object. Clumps are therefore grouped by dilating the board before
  labelling.
- **The board is a torus, but `scipy.ndimage` labelling is not.** An object
  straddling the array edge was being split into phantom fragments — including
  lone cells that cannot exist in a settled board. The board is rolled so the
  seam falls in the middle of its largest empty band, and on a board too crowded
  for a clean cut, labels that touch across the seam are merged.

A seeded 100×100 soup at 30% density settles into a **period-2 cycle at
generation 1056** with a constant population of 283, leaving 46 objects with
nothing left reacting. Across 12 soups (80×80, 35% density) the ordering matches
the known Life statistics:

```
block   33%   blinker 15%   beehive 10%   loaf 5%   boat 4%   tub 1%
```

About a third of the objects are not named: mostly genuine still lifes outside
the library (long boats, barges, ships at 8–12 cells) and pairs of objects close
enough to be grouped together. They are counted and bucketed rather than quietly
dropped, so the totals account for every clump on the board.

## Langton's ant

A different automaton on the same board, and the toolkit's other rule: on a white
cell turn right, on a black cell turn left, flipping each cell as you leave it.
Nothing in those two sentences mentions a highway.

![Langton's ant: a chaotic blob at 5,000 steps, and a highway at 20,000](figures/langtons_ant.png)

```python
from life import LangtonsAnt, find_highway

find_highway(max_steps=20_000)     # (9895, (2, -2))
LangtonsAnt().step(20_000).population   # 1872 black cells
```

Measured on an empty 600×600 board starting at the centre: the trail is chaotic
for **9,895 steps**, and from there the ant repeats a **104-step cycle**, moving
`(2, -2)` and laying down exactly **12 black cells** every cycle, forever. The
tests pin all four numbers and also check that the chaotic phase is *not*
periodic, so the result is a measurement rather than a constant someone typed in.

Unlike Life, the ant is inherently sequential — each step depends on the cell the
last one landed on — so its loop is a real Python loop over steps. It is still
quick: 20,000 steps run in well under a second.

## Examples

Each script runs headless (Matplotlib's Agg backend) and writes into `figures/`:

```bash
python examples/glider_gun.py     # -> figures/glider_gun.gif   (the animation above)
python examples/oscillators.py    # -> figures/patterns.png     (the montage above)
python examples/random_soup.py    # -> figures/random_soup.png
python examples/soup_census.py    # -> figures/census.png
python examples/langtons_ant.py   # -> figures/langtons_ant.png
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
  having no survivors) behave as documented;
- the canonical RLE gun file decodes to the built-in gun, and every named
  pattern survives a format/parse round trip;
- the census reports a hand-built board object for object, and handles objects
  that interact or straddle the torus seam;
- Langton's ant reaches its highway at step 9895 and then adds 12 cells per
  104-step cycle.

```bash
pip install -r requirements.txt
python -m pytest -q          # 127 passed
```

## Layout

```
life/
  grid.py       toroidal board + vectorized step (the engine)
  rules.py      Rule type, B/S parsing, named presets
  patterns.py   named patterns as coordinates
  rle.py        RLE import/export for patterns from the wild
  census.py     identify the objects a settled soup leaves behind
  ant.py        Langton's ant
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
