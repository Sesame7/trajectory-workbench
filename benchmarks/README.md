# Comparing coverage planners

Run from the project root in the development environment. Point `--source` at
an extracted v0.5.0 tree to test the previous release with the same driver.

```sh
python benchmarks/coverage.py single --source artifacts/v050 --output artifacts/v050.csv
python benchmarks/coverage.py single --output artifacts/single.csv
python benchmarks/coverage.py local --output artifacts/local.csv
```

The default set includes nine strip surveys and four disc surveys. Each uses
10 m spacing, a 10 m strip or a contained disc of radius 5 m, 5 m/s, transit
reduction and a return to the start. `fixed` holds the angle at 0° to isolate
routing. `single` chooses the best single angle. `local` compares layouts
from that same start and includes approach and return travel.

## Reproduce the obstacle comparisons

Use a local [AC300 directory](https://github.com/UNCCharlotte-CS-Robotics/AreaCoverage-dataset/tree/89e8c06eabe89e3a24d25becf647110cbae33fc0/AC300).
The driver reads the XY rings in `outer_polygon` and `holes`. These sites
share a 100 m square boundary and have one to fifteen polygonal obstacles.
Use the same option on each command and choose separate output names.

- `--ac300 path/to/AC300` adds the 15 development cases, AC1 through AC15
  with suffix `_0000`.
- `--holdout path/to/AC300` runs only the 30 independent cases, suffixes
  `_0007` and `_0017` at each obstacle count. The algorithm was frozen at
  `2aed408` before testing these cases.
- Add `--target 100` to repeat the angle searches at a stricter target.

For a fixed-angle comparison, run `fixed` against both source trees.
Pair rows by site and footprint. Percentages below are medians of per-map
path reductions, including ties, over the AC300 strip cases alone. Counts
give the number of shorter paths. Each angle search can change its start,
so only the fixed-angle comparison isolates changes to the pass order.

| Comparison at 98% | Development | Held out |
| --- | ---: | ---: |
| Fixed 0°, v0.5.0 to v0.6.0 | 6.10% (14/15) | 1.74% (25/30) |
| Single angle, v0.5.0 to v0.6.0 | 5.68% (14/15) | 1.72% (28/30) |
| v0.6.0 single angle to local sweeps | 4.03% (12/15) | 4.29% (23/30) |
| v0.5.0 single angle to v0.6.0 local sweeps | 9.93% (14/15) | 6.71% (29/30) |

All angle searches reached 98% on these maps. Local sweeps reduced coverage
on 16 of the 30 held-out sites by up to 0.83 percentage points compared
with the new single-angle plan. Seven routes had more conflicts at a 3 m
turn radius. Every selected plan in this sample had at least one such
conflict. Median planning time rose from 372 to 495 ms in this run.

At a 100% target, both v0.6.0 strategies covered 10 of 30 held-out sites
completely. The planner prioritizes the smallest shortfall on the rest.
Local sweeps shortened three routes. Median savings were zero.

## Why the planner keeps a single-angle option

Local layouts split at inward corners of the centre domain, including holes.
They try a perpendicular direction or the long axis of a bounding rectangle
when that reduces the pass count in a region. The search compares up to four
layouts on each of two grids, including combinations of disjoint regions.
All passes share the same transit space. Coverage is measured on the original
target, including both sides of each split.

The L-shaped site dropped from 14 to 8 passes at full coverage. On the comb,
changing direction in four wings cut travel from 2,380.0 to 2,295.7 m.
On Short wings an 11-pass layout covered 100% but took 943.9 m. The 17-pass
single direction won at the 98% target with 98.81% coverage in 937.7 m.
