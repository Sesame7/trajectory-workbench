# Comparing coverage planners

Run from the project root with the development environment active. Use an
extracted v0.5.0 source tree to compare releases without switching branches.

```sh
python benchmarks/coverage.py single --source artifacts/v050 --output artifacts/v050.csv
python benchmarks/coverage.py single --output artifacts/single.csv
python benchmarks/coverage.py local --output artifacts/local.csv
```

Each command runs nine strip surveys plus four disc surveys. Use `fixed`
on both versions to isolate pass ordering at 0°. Use `--target 100` on
`single` and `local` to prioritize coverage. Append `--ac300 path/to/AC300`
to include [AC300](https://github.com/UNCCharlotte-CS-Robotics/AreaCoverage-dataset/tree/main/AC300)
cases `AC1_0000` through `AC15_0000`, one per obstacle count. The script
reads local coordinates from `outer_polygon` and `holes`.

All routes use 10 m spacing, a 10 m strip or a contained disc of radius 5 m,
5 m/s, transit reduction and a return to the start. Match rows by site and footprint.
The single-angle search chooses its own start. Local alternatives use the
winning single-angle start and include any approach and return travel.

Local sweeps test cuts through inward corners, including hole corners, in
the winning direction and its perpendicular. Pockets can use a perpendicular
sweep or the long axis of their bounding rectangle. Up to four layouts per
direction compete, including a combination of disjoint pockets. A cut must
reduce the number of passes in its pocket to be tried. Every layout is routed
and scored over the whole site.

## Initial comparison

These are paired results on the 15 AC300 strip cases, using the same input
coordinates across runs. Each percentage is the median of the per-site
reductions, including ties. The sample is small and was used during development.

| Comparison | Shorter routes | Path reduction | Transit reduction |
| --- | ---: | ---: | ---: |
| Fixed 0°, v0.5.0 to improved routing | 14/15 | 6.10% | 17.82% |
| Single angle, v0.5.0 to improved routing | 14/15 | 5.68% | 19.43% |
| Improved single angle to local sweeps | 12/15 | 4.03% | 8.16% |
| v0.5.0 single angle to local sweeps | 14/15 | 9.93% | 27.27% |

All three planners reached the 98% target on every sampled map with angle
comparison. Improved routing changed the winning angle on five maps.
Local sweeps gave up as much as 1.40 percentage
points of coverage versus the improved single angle. Four routes had more
conflicts in the 3 m turn check. In this run median planning time rose from
387 ms to 657 ms with local sweeps. Timings exclude turn diagnostics.

At a 100% target both new planners covered three sites completely. The
others were ranked by smallest shortfall first. Only two routes got shorter
with local sweeps and median savings were zero.

The L-shaped site dropped from 14 to 8 passes at full coverage. On the comb,
changing direction in four wings cut travel from 2,380.0 to 2,295.7 m. On Short wings,
an 11-pass layout covered 100% but took 943.9 m. The 17-pass single direction
won at the 98% target with 98.81% coverage in 937.7 m.
