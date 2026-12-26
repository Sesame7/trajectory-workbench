# Trajectory Workbench

Plan a survey, follow three targets through a crossing or simplify an XY track.
This local Streamlit app includes examples, timestamp playback and CSV import
and export. All maps use the same scale on both axes.

[Run locally](#run-locally) · [Coverage](#coverage) · [Trajectory](#trajectory) · [Tracking](#tracking) · [Benchmarks](benchmarks/README.md)

![Two routes on the same L-shaped site. Both cover the full area. Rotating the upper passes cuts the route from 1,220 m to 1,064.3 m.](docs/coverage.svg)

**Where does the route save 155.7 m?** On this built-in example,
rotating the passes in the upper arm saves 135.7 m of transit and 20 m of
survey travel. Both routes return to the same start. The model assumes
instant turns. [Check a turn radius](#check-a-turn-radius) to find conflicts.

## Run locally

Use standard **CPython 3.14**. Download and extract **Source code (zip)** from
the [latest release](https://github.com/Sesame7/trajectory-workbench/releases/latest)
or clone the repository. Open the folder containing `app.py` and run these
commands in Windows PowerShell.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS or Linux use `python3.14 -m venv .venv` and `.venv/bin/python` for
the remaining commands. Open [localhost:8501](http://localhost:8501).

Choose a workspace and data source, adjust settings, then press **Run**.
Changing inputs returns to the preview. **Reset** restores the initial example.

| Workspace | Try first |
| --- | --- |
| Trajectory | **Figure eight → Simplification** retains 60 of 401 original samples. Choose **Piecewise maneuver → Compare all** to compare estimators. |
| Tracking | Run **Three-target crossing → Complete tracker**. Seek to 30 s to inspect a crossing. |
| Coverage | Try **L-shaped site → Return to start** to compare two routes, or **Rectangle → Example recording** to compare a plan with a log. |

Turn on **Playback** to play, pause, seek or step between samples. **Data**
contains tables and downloads. **Events** appears for analyses that report
events. **Diagnostics** adds input statistics, model details or route comparisons.

## Coverage

To reproduce the comparison above, choose **L-shaped site** with the **Strip**
footprint. Keep the width and spacing at 10 m and the minimum coverage at 98%.
Select **Local**, enable **Reduce transit** and **Return to start**, then press
**Run**. Switch between **Local sweeps** and **Single angle** above the map.
Both reach 100% here.

On [30 held-out sites with obstacles](benchmarks/README.md#reproduce-the-obstacle-comparisons),
local sweeps shortened 23 routes at a 98% coverage target. The median saving
across all 30 was 4.29%. Seven routes had more conflicts at a 3 m turn
radius. Raising the target to 100% brought the median saving to zero.

To draw a site, use **Edit area**. Drag a vertex or obstacle, click an edge
to add a vertex, or draw a new boundary or obstacle. **Apply area** checks
the rings and switches to **Polygon (WKT)**. Copy the WKT to reuse the site
in another session. Use Cartesian metres and close every ring in WKT.

### Plan a route

Parallel lanes alternate direction. The plan and any recording share the
same **Working footprint**.

- **Strip** uses fixed lane spacing. The centre can reach the boundary.
  Square ends extend half the **Swath width** beyond each pass.
- **Disc** sweeps a circle of the **Working radius** along each pass.
  **Keep disc inside** insets the entire planned route by at least one radius
  from edges and holes. Preview shows the centre limits. Lanes fit within
  these limits at or below **Max lane spacing**. The inset uses conservative
  straight corners and must remain one connected polygon with positive area.
  Turn this option off to allow overhang and use fixed spacing.
- **Add edge passes** follows the disc centre limits around the perimeter and
  holes. It skips stretches already followed by a lane. This can close gaps at
  round ends, with more travel and repeat coverage.
- **Return to start** adds a route back around obstacles. Transit and return
  count toward distance and time with the tool off.
- **Reduce transit** compares row order with visiting the nearest reachable
  pass end. For up to 256 passes, a local search also reverses blocks and
  moves individual passes. The start stays fixed. The comparison counts
  any return trip and preserves all survey passes.

Try **Irregular site → Disc** with a 5 m radius, 10 m max spacing, **Fixed**
at 0° and **Return to start**. **Reduce transit** cuts 864.6 m while keeping 88.47%
coverage. Turn on **Add edge passes** to reach 99.92%. Check the extra
distance and repeat coverage in **Metrics**.

### Choose a sweep strategy

| Strategy | Directions tested |
| --- | --- |
| Fixed | Use the chosen angle, measured counterclockwise from the X axis. |
| Best angle | Compare the included angle, a 15° grid and the axes of the minimum-area bounding rectangle. |
| Local | On concave sites and sites with holes, also try up to eight layouts with different directions in parts of the site. Each starts at the best single-angle plan's start. |

Both searches prefer the shortest route meeting **Minimum coverage**. If none
qualifies, they favor the highest coverage. A shorter route can leave more
gaps and still meet the target. Inspect coverage and overlap in **Diagnostics**.

Local sweeps are available on grids of up to 256 passes. Purple passes show
where the direction changes. Transit can cross the dotted splits. Clearance
and edge passes follow physical boundaries. When a local layout wins, switch
plans to update the map, playback, metrics and planned CSV without rerunning.
Otherwise the single-angle route stays selected.

**Playback** follows the plan at constant speed. The footprint grows on
survey passes. A dotted disc marks transit. Metrics and downloads always
cover the complete run. Each direction supports up to 2,000 lanes.

Coverage uses the original area excluding holes. Repeat coverage counts
each location swept by at least two passes once. Area rate divides unique
covered area by elapsed time. Survey distance ratio compares survey length
with total route length.

### Check a turn radius

The planner uses straight legs and instant heading changes. After **Run**,
enter a **Turn radius** in **Diagnostics** to test circular arcs tangent to
the adjoining legs. The check flags reversals, legs too short for adjacent
turns and arcs leaving the permitted centre area. It includes transit and
return, treating the start and finish as stops. When both plans are available,
compare their conflict counts and inspect the displayed plan's turns.

Try the default **Rectangle**. Two 5 m quarter-turns fit between lanes 10 m
apart. A 6 m radius needs more space. Use the reported times to inspect
conflicts in **Playback**. The check leaves the route, coverage and CSV unchanged.

### Compare a recording

Use **Data → Download planned route CSV** as a template for **Recorded CSV**.
Supply at least two samples per selected route in the same coordinate frame.
The optional `pass_id` labels the segment **ending** at each sample. Leave
the first row and transit segments blank. Consecutive segments with the same
nonblank ID form one pass. Without this column all travel counts as one pass
and repeat coverage is unknown.

The [example recording](examples/coverage.csv) skips a lane and shifts another
by 2 m. With the default rectangle, the plan covers 100% and the log covers
85%. **Plan only** marks the 1,440 m² missed by the log. **Recorded only**
marks extra coverage. The recorded route sweeps 240 m² at least twice.

**Difference** and **Recorded** follow recorded samples while showing
full-run footprints. **Plan** uses the planned clock and cumulative footprint.
Switching between plans preserves the recorded time and resets plan playback.
Straight segments connect logged positions across gaps. **Events** reports
centre travel outside the target or across holes, including transit.
For a disc, **Diagnostics** also reports the shortest centre distance to any
edge. The comparison flags recordings that fall below the planned clearance.

## Trajectory

- Resample by linear interpolation, smooth with a centered window, or simplify
  with LTTB using sample-count or time-based buckets. Smoothing works by sample
  index. Outlier rules flag later samples and optional cleanup drops those rows.
  Pattern detection looks for a single closed figure eight.
- **State estimation** offers Alpha-Beta, Kalman CV and Kalman CA. **Compare
  all** uses the same input for all three. Synthetic examples report errors
  against ground truth. For CSV input, correction is the distance from a
  measurement to its estimate.
- **Show prediction** forecasts from the playback cursor. **Missed detections**
  demonstrates coasting and reacquisition over a configurable gap.
- Trajectory downloads contain the full output XY series for reimport.
  Comparisons provide one file per estimator.

## Tracking

**Which target supplied each observation?** In **Three-target crossing**,
choose **Complete tracker**, **Hungarian** and an 8 m gate. Keep the default
simulation settings (seed 7). Two targets meet at the origin at 30 s.
Both paths look continuous, yet the tracks exchange observations for one
scan. The previous pairing returns at 30.5 s.

![Two estimated tracks cross. At 30 s track 2 uses target 2 and track 5 uses target 1. The next scan restores the earlier pairing.](docs/crossing.svg)

<details>
<summary>Reproduce the assignment table in Python</summary>

Run from the project root. The tracker receives anonymous measurements.
Join the simulator labels afterwards to check each assignment. A missing
label here means the track had no update on that scan.

```python
from algorithms.tracking import track_measurements
from data.multi_target import generate_multi_target

demo = generate_multi_target(seed=7)
run = track_measurements(demo.measurements, demo.timestamps)
states = run.tracks.merge(demo.labels, on="measurement_id", how="left")
pair = states[states.track_id.isin(["track-2", "track-5"])]
sources = pair.pivot(index="timestamp", columns="track_id", values="truth_target_id")
print(sources.loc[29:31])
```

</details>

**Complete tracker** predicts with Kalman CV, gates by distance and matches
observations one-to-one with Hungarian or greedy assignment. Unmatched
observations start tentative tracks. Three consecutive hits confirm a track.
A tentative track is deleted on its first miss. Confirmed tracks coast and are
deleted after five consecutive misses.

Scan metrics follow playback. **Diagnostics** summarizes the full run.
**Data** exports `track_states.csv`, `lifecycle_events.csv` and
`associations.csv` for all scans, including deleted tracks. Prediction-only
states have blank measurement IDs.

The synthetic example also offers **Euclidean gating** and **Data association**
with fixed initial states. Truth and clutter labels are for evaluation only.

## CSV format

Use UTF-8 with a header, finite XY coordinates in metres and either numeric
seconds or ISO 8601 datetimes. Datetimes normalize to UTC. An omitted time
zone means UTC. Convert geographic coordinates to a local Cartesian frame first.

| Input | Columns and ordering |
| --- | --- |
| [Trajectory CSV](examples/trajectory.csv) | `track_id,timestamp,x,y` in strictly increasing time order within each track. IDs are text. |
| [Recorded CSV](examples/coverage.csv) | Same as trajectory, plus optional `pass_id`. Select one route for comparison. |
| [Measurement CSV](examples/measurements.csv) | `timestamp,x,y` and optional unique `measurement_id`. Equal timestamps form one scan. Scan groups must be in increasing order. |

Measurement IDs are generated when omitted. CSV files describe observed scans.
Gaps affect prediction time. Only observed scans count toward lifecycle misses.

## Development

With the virtual environment active, run

```sh
python -m pip install -e ".[dev]"
python -m pytest
python -m ruff check .
python -m ruff format --check .
python -m pyright
```

`app.py` coordinates the workspaces. `ui/` and `visualization/` handle
interaction and plots. `algorithms/`, `core/` and `data/` contain the
numerical methods, shared contracts and data handling. See [DESIGN.md](DESIGN.md)
for interface conventions and the [coverage benchmark](benchmarks/README.md)
to compare planners on the same sites.

[MIT License](LICENSE)
