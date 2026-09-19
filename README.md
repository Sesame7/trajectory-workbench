# Trajectory Workbench

Trajectory Workbench is a lightweight local web application for demonstrating and experimenting with 2D time-series trajectory processing, analysis, tracking, pattern recognition, and coverage planning algorithms.

The project is intentionally simple. It is an engineering workbench for algorithm demonstration and experimentation, not a production distributed system.

## V0.1 goals

V0.1 must provide a small but complete end-to-end application that can:

- start locally with Streamlit;
- load at least one deterministic synthetic trajectory dataset;
- display trajectories on an equal-scale 2D Cartesian plot;
- let the user select a function, algorithm, and parameters from a consistent sidebar;
- run and visualize four representative algorithm demos:
  - LTTB trajectory simplification;
  - constant-velocity Kalman filtering;
  - figure-eight trajectory pattern detection;
  - lawn-mower coverage planning for a polygonal area;
- display relevant metrics, events, tables, or diagnostics below the main visualization;
- include deterministic tests for the core algorithms;
- document setup and launch steps clearly.

Do not expand V0.1 beyond these acceptance criteria unless required to make the defined demos work correctly.

## Technology baseline

- Python: `>=3.14,<3.15`
- UI: Streamlit
- Visualization: Plotly
- Numerical computing: NumPy
- Tabular/time-series data: pandas
- Scientific algorithms: SciPy
- Geometry: Shapely
- Tests: pytest
- Lint/format: Ruff
- Type checking: Pyright/Pylance-compatible type hints

No database, authentication, REST API, frontend framework, GPU dependency, message queue, or plugin framework is required for V0.1.

## Platform

Primary development and validation target:

- Windows 10/11 x64
- CPython 3.14.x, standard GIL build

The application should remain portable where practical, but Windows is the first-class target for V0.1.

## Project structure

```text
trajectory-workbench/
├── app.py
├── AGENTS.md
├── DESIGN.md
├── README.md
├── pyproject.toml
├── .gitignore
├── .streamlit/
│   └── config.toml
├── core/
│   ├── track.py
│   ├── statistics.py
│   └── result.py
├── algorithms/
│   ├── simplification.py
│   ├── filtering.py
│   ├── patterns.py
│   ├── resampling.py
│   ├── smoothing.py
│   ├── outliers.py
│   └── coverage.py
├── data/
│   ├── csv_import.py
│   ├── generators.py
├── visualization/
│   └── trajectory_plot.py
└── tests/
```

Data generation, algorithms, plotting, and the Streamlit UI are separate modules.
The V0.1 datasets are generated locally; no downloads or external services are needed.

## Core data model

The common trajectory representation should be a pandas `DataFrame` containing at least:

- `track_id`
- `timestamp`
- `x`
- `y`

Optional fields may include:

- `vx`
- `vy`
- `speed`
- `heading`
- algorithm-specific metadata

Algorithms should use Cartesian XY coordinates internally. Geographic sources such as GPS or ADS-B can be projected into local coordinates in future versions.

Polygonal planning areas should use Shapely geometry.

## Result model

A lightweight shared result object is encouraged so the UI can render different algorithms consistently. A suitable starting point is:

```python
from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass(slots=True)
class AlgorithmResult:
    tracks: pd.DataFrame | None = None
    events: pd.DataFrame | None = None
    metrics: dict[str, float | int | str] = field(default_factory=dict)
    geometry: Any | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
```

Keep it lightweight. Do not build a large class hierarchy around it.

## Setup

Install standard, GIL-enabled **CPython 3.14.x**. From PowerShell in this project directory:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

If the `py` launcher is unavailable, use the full path to your installed Python
3.14 executable in the first command. Activation is optional; the explicit paths
above also work when PowerShell blocks activation scripts. On macOS/Linux, use
`python3.14` to create the environment and `.venv/bin/python` for subsequent commands.

## Run

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open [the local workbench](http://localhost:8501). Stop the server with `Ctrl+C`.
The sidebar follows **Dataset → Function → Algorithm → Parameters → Run / Reset**.
Changing controls displays a preview until you press **Run** again, so previous
results are never shown against new inputs. **Reset** restores the initial demo.
Use Plotly's toolbar or wheel to zoom, drag to pan, and double-click to reset the
view. XY axes use equal scale, in metres; timestamps are in seconds.

### Four demonstrations

| Demo | Dataset and function | What to inspect |
| --- | --- | --- |
| LTTB | Figure eight → Simplification → Run | Original samples versus 60 selected points; endpoint preservation, reduction, path lengths. |
| Kalman | Noisy constant velocity → Filtering → Run | Raw measurements, known ground truth and filter estimate; position RMSE before/after. The dataset defaults to 3 m measurement noise. |
| Figure eight | Figure eight → Pattern detection → Run | Detected crossing, two-lobe balance, shape score and event interval. Select Circle or Open wave for negative examples. |
| Lawn mower | Rectangle, Concave area or Area with obstacle → Coverage planning → Run | Blue survey passes, dashed transit, start/end markers; route length, duration and swath coverage. Try changing the sweep angle. |

Metrics remain directly below the plot. **Events**, **Data** and **Diagnostics**
tabs expose event intervals, processed samples and algorithm assumptions. All
randomness is controlled by the visible seed; the default is `7`.

### Phase 1A: Playback / Timeline

Static plots remain the default. Enable **Playback** directly below the plot to
inspect trajectory history up to the selected time, with a marker at the latest
recorded position. **Play / Pause**, **Previous / Next**, the elapsed-time slider,
and **0.5x / 1x / 2x / 5x** speed controls share one timeline. The current absolute
timestamp is shown below the slider. Pause to scrub the timeline; Previous / Next
also pause at a recorded sample. Reaching the end stops playback, and Play at the
end starts again from the beginning.

Playback uses actual timestamp differences and elapsed wall time. Streamlit
refreshes only the plot/control fragment about five times per second while playing;
it does not rerun algorithms or use a blocking loop. Samples are not interpolated:
the marker holds at the most recent observation during gaps. Coverage routes can
also be inspected after Run; their sparse vertices therefore produce larger jumps.
Axes retain full-trajectory bounds and equal XY scale while playing.

Original, ground-truth and processed paths are clipped to the same timestamp.
Pattern markers appear when their detected interval has completed. Metrics and
Events/Data/Diagnostics continue to describe the **full algorithm run**, not a new
analysis of the partial trajectory. Disable Playback to return to the complete
static result. Changing dataset/parameters, running an algorithm again, or Reset
stops playback and restores the static view.

`core/playback.py` contains the UI-independent clock, numeric/datetime timeline,
timestamp slicing and latest-position helpers. The shared timeline can combine
staggered tracks for future workflows; the current UI still uses the existing
single-trajectory demos. `ui/playback.py` owns only Streamlit interaction and timer
state. Playback is local-session inspection, not a real-time replay guarantee;
browser/server scheduling can skip intermediate display frames.

### Phase 1B: Local CSV import

Choose **Data source → CSV** and select a local UTF-8, comma-separated file with
the exact header names `track_id,timestamp,x,y` (column order may vary). For example:

```csv
track_id,timestamp,x,y
target-1,0,10,20
target-1,0.5,12,21
target-1,2,17,25
```

IDs remain text, including leading zeros. XY values must be finite numbers in
metres. Timestamps must all be numeric seconds or all be pandas-compatible datetime
strings; ISO 8601 is recommended, such as `2026-01-01T12:00:00Z`. Datetimes are
normalized to UTC; timestamps without a timezone are interpreted as UTC.

Every track is validated before import. Times must be strictly increasing in each
track's file order, with no duplicates or missing values. Rows from different
tracks may be interleaved. Invalid files display a validation error; the importer
does not sort, repair, interpolate, or drop invalid samples. Additional columns
are ignored in this phase; only the four core columns are imported.

Use **Selected track** for multi-track files. The sidebar shows total rows, track
count, selected row count and selected time range. The selected track is available
immediately for the equal-scale plot and Playback, and supports the existing
simplification, filtering and pattern-detection workflows through **Run**. File or
track changes reset playback and hide results from other inputs. The Data and
Events tabs label datetime values as UTC.

The local Streamlit process reads the file into memory; it never modifies the
source file or sends it to an external import service. CSV parsing and validation
live in `data/csv_import.py`, independent of Streamlit. One track is displayed at
a time; geographic projection, preprocessing and multi-track playback are outside
this phase. The native Streamlit upload-size limit applies (200 MB by default).

### Phase 1C-1: Statistics and resampling

**Selected track statistics** below the plot/results describe the original selected
synthetic or CSV track, independently of Run and playback. They show point count,
start/end time, duration, path length, net displacement, mean/min/max sampling
interval and mean/max speed, with explicit units. Mean speed is total path length
divided by duration; max speed is the largest consecutive-sample distance/time.
An existing `speed` column is not used. Empty/single-point inputs have zero duration
and length, and unavailable intervals/speeds are reported as N/A.

Choose **Function → Preprocessing → Uniform-time resampling**, set **Target interval
(s)** and press **Run**. X/Y are linearly interpolated at times anchored to the first
sample. Both original endpoints are retained exactly: if the duration is not a
multiple of the target interval, the final interval is shorter. For example, a
5-second track resampled every 2 seconds yields elapsed times `0, 2, 4, 5`.

The original and resampled paths appear together on the same equal-scale plot,
including during Playback. Result metrics report input/output counts, requested
interval, actual mean/min/max output intervals and runtime. The Data tab contains
the resampled track; Diagnostics describes the interpolation/endpoint policy.
Changing inputs or interval hides stale results until Run, as in the existing demos.

The reusable `trajectory_statistics` helper in `core/statistics.py` and
`resample_uniform` in `algorithms/resampling.py` use the existing single-track
validation and support numeric seconds and pandas datetimes. No input sorting,
repair, smoothing or extrapolation occurs. Resampling retains `track_id` and the
four core columns only; optional fields are omitted rather than assigned invented
interpolation rules. Empty/single-point inputs retain their core rows. The UI
accepts intervals of at least 1 ms; output is limited to 100,000 points, and intervals
too small for the timestamp precision are rejected. No dependencies were added.

### Phase 1C-2: Smoothing

Choose **Function → Smoothing** for XY preprocessing, then select **Moving Average**
or **Savitzky–Golay** in Algorithm and press **Run**. Both work with synthetic and
selected CSV tracks. Moving Average exposes **Window size (samples)**;
Savitzky–Golay also exposes **Polynomial order**. Windows must be positive odd
integers no larger than the track. Polynomial order must be an integer from zero
through window size minus one. Invalid combinations display an error; parameters
are never silently adjusted. Empty tracks and oversized windows are rejected.
Window 1 is identity (Savitzky–Golay requires order 0), including single-point tracks.

The reusable `smooth_moving_average` and `smooth_savgol` functions in
`algorithms/smoothing.py` smooth X and Y independently. Moving Average uses centered
windows, averaging available samples where a window meets a boundary.
Savitzky–Golay uses SciPy's `savgol_filter` with `mode="interp"`, fitting the first
and last windows for edge values. **Both restore the original first and last XY
positions after filtering.** Every timestamp, track ID and row order is preserved,
including numeric timestamps and datetime timezones; input data is never modified.
Only the four core columns are returned, avoiding stale optional velocity/speed fields.

These are offline, sample-index filters: windows may use future samples, and irregular
timestamps do not change their weights. They do not perform time-weighted smoothing
or implicit resampling. Pinning endpoints retains any endpoint noise; Savitzky–Golay
can overshoot and need not reduce path length. No automatic tuning is performed.

Original and smoothed trajectories share the equal-scale plot and existing Playback.
Playback reveals the already computed full-track result, with the current-position
marker still on the original sample. Compact result metrics show input/output
counts, path length before/after, mean Euclidean displacement from original samples
(including endpoints), and runtime. Selected-track statistics continue to describe
the input. Data contains the smoothed result; Diagnostics records the conventions.
Changing method or parameters clears stale results. No dependencies were added.

### Phase 1C-3: Outlier detection

Choose **Function → Outlier detection**. Enable Position jump, Speed and/or
Acceleration independently, set thresholds in m, m/s and m/s², then **Run**.
At least one rule must be enabled; thresholds must be finite and non-negative.
The reusable `detect_outliers` in `algorithms/outliers.py` validates one track and
uses original timestamped XY data. Numeric seconds and pandas datetimes work alike.
Existing optional speed/velocity columns do not drive detection.

For sample `i`, position jump is the distance from `i-1` to `i`; speed is that
distance divided by the actual time interval `dt[i]`. Acceleration is the norm of
the change in consecutive **velocity vectors**, divided by their midpoint time
separation `(dt[i-1] + dt[i]) / 2`, so turns as well as speed changes count.
**The later sample `i` is flagged when any enabled threshold is strictly exceeded.**
Acceleration uses three observations and flags the third. The first sample is
never tested; the first two have no acceleration; the last can be flagged.
Empty/single tracks have no detections, and unavailable maxima display N/A.

Rules run once on original observations, with no recursive detection after removal.
A spike can flag both its incoming and return segments, plus the following sample
under acceleration. These flags identify threshold violations, not proof of which
measurement caused them. Flags from multiple rules count as one anomalous sample.
Events lists each flagged sample's zero-based input position, timestamp, XY, rules,
and measured jump/speed/acceleration; Diagnostics records the thresholds/conventions.

Orange X markers identify anomalies on the unchanged original plot. Enable **Show
cleaned trajectory** and Run to obtain unchanged retained rows in Data, preserving
timestamps, track IDs and other original columns. Retained samples appear as blue
points, without new connecting lines across removed samples. No interpolation,
resampling or repair is performed; the source is never modified. Playback clips
original/retained samples and anomaly markers to the same timestamp, while its
current-position marker continues to identify the latest original sample.
Metrics show input/anomaly/retained counts, relevant original speed/acceleration
maxima, and runtime; selected-track statistics still describe the original input.

The deterministic **Position spike** synthetic dataset adds `(50, -40) m` to the
middle sample of a constant-velocity track, retaining ground truth and seeded noise.
Use its default 401 points with a 10 m jump threshold to see the spike and return
sample flagged. Existing datasets, smoothing and resampling are unchanged.

### Algorithm conventions and limits

- **Input contract:** one pandas DataFrame per track, with `track_id`, `timestamp`,
  `x`, `y`. Coordinates must be finite; timestamps must be strictly increasing
  numeric seconds or pandas datetimes. Empty/short tracks have explicit behavior.
  The synthetic data also carries `x_true` and `y_true` for error comparison.
- **LTTB:** buckets follow time order, while triangle areas use physical XY.
  X may be non-monotonic. Output contains original rows, including the endpoints;
  requesting more points than the input returns an unchanged copy. This method
  does not guarantee a geometric error bound.
- **Kalman:** NumPy implementation of state `[x, y, vx, vy]`, using actual elapsed
  time, position measurements, a continuous white-acceleration process model and
  the Joseph covariance update. Initial position is the first measurement;
  velocity starts at zero with a 10 m/s prior standard deviation. Measurement
  noise is in m; process noise is the square root of acceleration spectral
  density, in m/s^1.5. RMSE is Euclidean position error against known truth.
  A constant-velocity model can lag on curved tracks; improvement is verified on
  the suitable noisy constant-velocity example.
- **Figure eight:** an explainable heuristic for **one complete closed cycle**,
  not a general pattern classifier or a detector of intervals in long tracks.
  It checks endpoint proximity relative to the XY bounding-box diagonal,
  two dominant nearby lobes, opposite winding and lobe-area balance. Faces below
  5% of the largest lobe are ignored as jitter. Optional Savitzky–Golay smoothing
  is used only for detection and is explicitly plotted; `1` disables it. Shape
  score is closure quality times lobe balance, not a probability. Heavy noise,
  partial cycles and multiple cycles are outside this heuristic's intended use.
- **Coverage:** one valid Shapely Polygon, including concavity and holes. Parallel
  lanes are clipped to the area and alternate direction. Blocked transit uses a
  shortest visible-vertex route inside the polygon. The vehicle is a point;
  boundary travel is allowed, with no turn radius or obstacle clearance.
  Duration assumes the selected constant speed for both survey and transit.
  Coverage is the union of square-ended survey swaths of the chosen width,
  intersected with the area; transit is excluded. Narrow protrusions or rotated
  corners may remain uncovered, and the measured percentage reports that.
  Inputs creating more than 2,000 lanes are rejected to bound this local demo.

## Test

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Lint

```powershell
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
```

Tests cover deterministic algorithm behavior, invalid/short inputs, Kalman RMSE
improvement and a closed-form update, positive/negative pattern examples, polygon
containment/spacing, equal plot scale, and all four workflows with Streamlit AppTest.

## Development guidance

Before implementing or modifying the project:

1. Read `AGENTS.md` for engineering and autonomy rules.
2. Read `DESIGN.md` before changing UI or visualization behavior.
3. Keep V0.1 scope constrained to the acceptance criteria above.
4. Prefer the simplest implementation that is correct, testable, and easy to demonstrate.
