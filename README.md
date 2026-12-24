# Trajectory Workbench

A local Streamlit workbench for planning polygon surveys, analyzing XY
trajectories and tracking moving targets. Try a built-in example or load your
own data. All workspaces share an equal-scale plot and timestamp playback.

## Run locally

Use standard **CPython 3.14**. From this checkout on Windows PowerShell, run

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
| Coverage | Choose **Rectangle → Example recording**. Look for missed work in **Difference** and overlap in **Recorded**. |

Turn on **Playback** to play, pause, seek or step between samples. **Data**
contains tables and downloads. **Events** appears for analyses that report
events. **Diagnostics** adds input statistics, model details or route comparisons.

## Coverage

Choose a built-in area or enter one closed **Polygon (WKT)** in Cartesian
metres. Interior rings are holes. **Lane spacing** sets the route. **Swath
width** sets the working width for both the plan and the recording.

- **Compare sweep angles** tests the chosen direction, a 15° grid and the axes
  of the minimum-area bounding rectangle. It selects the shortest route meeting
  the coverage target, or the highest coverage if none qualifies. Inspect the
  candidates in **Diagnostics**. Try **Concave area** at the defaults to save
  160 m with full coverage.
- Survey passes have square ends extending half a width beyond each endpoint.
  Only the footprint inside the target counts. Repeat coverage counts each
  location swept by two or more passes once. Both percentages exclude holes.
- Area rate divides unique covered area by elapsed time, including stops and
  transit. Survey distance ratio divides survey length by total route length.
- The plan uses constant speed and a point vehicle. Boundary travel is allowed.
  Turn radius and clearance are outside the model. A direction can have up to
  2,000 lanes.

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

**Plan** moves continuously between waypoints. **Difference** and **Recorded**
follow the recorded samples. Footprints and metrics cover the full run.
Straight segments connect logged positions across gaps. **Events** reports
travel outside the target or across holes, including transit.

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
for interface conventions.

[MIT License](LICENSE)
