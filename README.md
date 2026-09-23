# Trajectory Workbench

Trajectory Workbench is a lightweight local web application for demonstrating and experimenting with 2D time-series trajectory processing, analysis, tracking, pattern recognition, and coverage planning algorithms.

The project is intentionally simple. It is an engineering workbench for algorithm demonstration and experimentation, not a production distributed system.

## Current capabilities — Phase 2B-2

Phases 1 and 2 extend the original V0.1 demonstrations with trajectory inspection,
preprocessing, state estimation, comparison and prediction in the same local Streamlit workbench:

- deterministic synthetic datasets and local CSV import with single-track selection;
- equal-scale Cartesian XY plots and timestamp-based playback/timeline controls;
- selected-track statistics for time, distance, sampling intervals and speed;
- uniform-time resampling, Moving Average and Savitzky–Golay XY smoothing;
- position-jump, speed and acceleration outlier rules with optional row removal;
- existing LTTB, Kalman CV, figure-eight and polygon coverage demonstrations;
- Alpha-Beta, Kalman CV and Kalman CA with shared state-estimation metrics;
- a piecewise maneuver scenario and optional three-estimator comparison;
- causal short-term CV/CA prediction from the selected estimator, including during playback;
- single-track missed-detection coasting and reacquisition on an explicit update timeline;
- compact metrics and Events/Data/Diagnostics, with deterministic automated tests.

The UI identifies the current development milestone as **Phase 2B-2**. Package
metadata remains `0.1.0`, matching the existing `v0.1.0` release tag; the additions
since that release are documented here. **0.2.0 is recommended for the next release**
to reflect the expanded capabilities. Scope remains local Cartesian analysis of one selected track at a
time, plus the existing polygon planning demos.

## Technology baseline

- Python: `>=3.14,<3.15`
- UI: Streamlit `>=1.53`
- Visualization: Plotly
- Numerical computing: NumPy
- Tabular/time-series data: pandas
- Scientific algorithms: SciPy
- Geometry: Shapely
- Tests: pytest
- Lint/format: Ruff
- Type checking: Pyright/Pylance-compatible type hints

No database, authentication, REST API, frontend framework, GPU dependency, message queue, or plugin framework is required.

Streamlit 1.53 is the minimum for the `xsmall` container/column gaps used by the
compact UI ([release notes](https://docs.streamlit.io/develop/quick-reference/release-notes/2026#version-1530)).

## Platform

Primary development and validation target:

- Windows 10/11 x64
- CPython 3.14.x, standard GIL build

Windows is the primary validation target; the application remains portable where practical.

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
│   ├── playback.py
│   ├── statistics.py
│   └── result.py
├── algorithms/
│   ├── simplification.py
│   ├── filtering.py
│   ├── estimation.py
│   ├── prediction.py
│   ├── coasting.py
│   ├── patterns.py
│   ├── resampling.py
│   ├── smoothing.py
│   ├── outliers.py
│   └── coverage.py
├── data/
│   ├── csv_import.py
│   └── generators.py
├── ui/
│   ├── playback.py
│   └── statistics.py
├── visualization/
│   └── trajectory_plot.py
└── tests/
    ├── test_algorithms.py
    ├── test_app.py
    ├── test_comparison.py
    ├── test_coasting.py
    ├── test_csv_import.py
    ├── test_estimation.py
    ├── test_outliers.py
    ├── test_playback.py
    ├── test_prediction.py
    ├── test_resampling.py
    ├── test_smoothing.py
    └── test_time_lttb.py
```

Data generation, algorithms, plotting, and the Streamlit UI are separate modules.
Each source package also contains `__init__.py` (omitted from the tree above).
Synthetic datasets are generated locally; CSV files are supplied by the user.
No dataset downloads or external services are needed.

Keep local preview logs, PID files, screenshots and scratch CSVs in `artifacts/`,
which is ignored by Git. Virtual environments, Python/pytest/Ruff caches, build
output and Streamlit secrets are also ignored. Intentional test fixtures and
documentation images belong outside `artifacts/` so they can be reviewed and tracked.

## Core data model

The common trajectory representation is a pandas `DataFrame` containing at least:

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

`core/result.py` defines the shared `AlgorithmResult` dataclass. It contains optional
track/event DataFrames, a metrics dictionary, a dictionary of named Shapely
geometries, and metadata. Algorithms return these results without importing
Streamlit or Plotly; the UI and visualization helpers render them consistently.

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
The sidebar groups **Controls → Data / Analysis / Parameters**. Choose Synthetic
or CSV in Data, then a dataset or uploaded track; choose Function and Algorithm
under Analysis, set Parameters, and press **Run**. Polygon datasets expose coverage
planning; trajectory datasets and CSV tracks expose the trajectory functions.
Changing analysis inputs displays a preview until you press **Run** again, so previous
results are never shown against new inputs. **Reset** restores the initial demo.
Each analysis runs on the selected original input; results are not automatically
chained into subsequent preprocessing or analysis operations.
Use Plotly's toolbar or wheel to zoom, drag to pan, and double-click to reset the
view. XY axes use equal scale, in metres; timestamps are numeric seconds or datetimes.

### Original V0.1 demonstrations

| Demo | Dataset and function | What to inspect |
| --- | --- | --- |
| LTTB | Figure eight → Simplification → Run | Original samples versus 60 selected points; endpoint preservation, reduction, path lengths. |
| Kalman | Noisy constant velocity → Filtering → Run | Raw measurements, known ground truth and filter estimate; position RMSE before/after. The dataset defaults to 3 m measurement noise. |
| Figure eight | Figure eight → Pattern detection → Run | Detected crossing, two-lobe balance, shape score and event interval. Select Circle or Open wave for negative examples. |
| Lawn mower | Rectangle, Concave area or Area with obstacle → Coverage planning → Run | Blue survey passes, dashed transit, start/end markers; route length, duration and swath coverage. Try changing the sweep angle. |

Metrics remain directly below the plot. **Events**, **Data** and **Diagnostics**
tabs expose event intervals, processed samples and algorithm assumptions. All
randomness is controlled by the visible seed; the default is `7`.

### LTTB bucket strategies

Under **Simplification**, set **Target points** and choose **Bucket strategy**:

- **Equal sample count** is the unchanged standard/default XY LTTB behavior.
- **Equal time span (exact count)** is a **project-specific time-balanced LTTB
  variant**, not a claim of a new original algorithm. It divides the range from
  the first interior timestamp to the last interior timestamp into `N-2` equal-time
  buckets. Buckets include their left boundary; only the last includes its right
  boundary. Each occupied bucket selects the largest XY triangle using the previous
  selection and the next occupied bucket's XY centroid (or the final endpoint).
  Empty buckets are skipped initially. Their missing quota is filled repeatedly
  from the largest temporal gap between selected samples that still contains
  unselected rows, choosing the largest XY triangle against that gap's endpoints.
  Initial bucket selections are retained. Equal gaps favor the earlier gap;
  equal triangle areas favor the earlier sample.

Both strategies preserve endpoints, original rows/columns and timestamp order,
without interpolation. They return exactly `min(N, input count)` rows; `N` must be
at least 2. Requests at or above input size return an unchanged copy. Numeric
seconds and datetime timestamps are supported. Existing simplification metrics
are retained, with mean/max selected sampling intervals in seconds (N/A below two
points). Mean interval is fixed by duration and output count, so it is the same
for both strategies at the same target count.

Compare both strategies on **Irregular sampling → Simplification**, using the same
target count and noise/seed. This deterministic wave has dense observations at
0–20 s, sparse observations at 20–45 s, a gap with no observations between 45 and
80 s, then observations through 120 s. The selected path and original appear on
the existing equal-scale plot and share Playback. Actual observation gaps cannot
be filled without inventing samples; neither strategy guarantees a geometric error
bound or a maximum selected time interval.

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
it does not rerun algorithms or use a blocking loop. Playback itself does not
interpolate positions: the marker holds at the most recent observation during gaps.
Resampling is a separate operation that explicitly interpolates X/Y. Coverage routes can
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
staggered tracks for future workflows; the current UI displays one selected track
and its results, including estimator comparison. `ui/playback.py` owns only
Streamlit interaction and timer state. Playback is local-session inspection, not a real-time replay guarantee;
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
simplification, filtering, state estimation/comparison, pattern detection,
resampling, smoothing and outlier detection workflows through **Run**, with
statistics shown immediately. File or track changes reset playback and hide
results from other inputs. The Data and
Events tabs label datetime values as UTC.

The local Streamlit process reads the file into memory; it never modifies the
source file or sends it to an external import service. CSV parsing and validation
live in `data/csv_import.py`, independent of Streamlit. Geographic projection,
live ingestion and multi-track playback remain outside the current scope. The native
Streamlit upload-size limit applies (200 MB by default); an empty CSV is rejected.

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

### Phase 2A-1: State-estimation foundation

Choose **Function → State estimation**, then **Alpha-Beta**, **Kalman CV** or
**Kalman CA**, set the noise/gain parameters and **Run**. Each consumes the same
timestamped XY measurements, preserving row order, track IDs and timestamps, and
returns `x, y, vx, vy`; CA additionally returns `ax, ay`. Positions use metres,
velocity m/s and acceleration m/s². Numeric seconds and datetime timestamps work
alike, with the actual elapsed interval used at every update. The existing
**Filtering → Constant-velocity Kalman filter** demo and its public `kalman_cv`
function retain their behavior and legacy metrics.

- **Alpha-Beta:** fixed position/velocity gains `alpha` and `beta`, each in `(0, 1]`.
  Predict `p + v*dt`, correct position by `alpha*residual`, and correct velocity by
  `beta*residual/dt`. Defaults are 0.35 and 0.08. The first measurement initializes
  position; velocity starts at zero. Gains are not adjusted automatically for
  changing sampling rates.
- **Kalman CV:** uses the existing filter unchanged through a metrics adapter.
  Measurement noise std is in m; continuous white-acceleration process noise std
  is in m/s^1.5. Defaults remain 3 and 0.2 respectively.
- **Kalman CA:** state `[x, y, vx, vy, ax, ay]` with a continuous white-jerk process
  model. Measurement noise std is in m (default 3); jerk process noise std is the
  square root of jerk spectral density in m/s^2.5 (default 0.02). Measurement std
  must be positive; process noise can be zero. It starts at the first measurement
  with zero velocity/acceleration and prior stds of 10 m/s and 1 m/s². Covariance
  uses the Joseph update; matrices and initialization priors are not UI controls.

Run methods individually or enable **Compare estimators** on **Noisy constant velocity**.
The **Constant acceleration** scenario starts at `(0, 20) m`, with velocity
`(1.5, 0.65) m/s` and acceleration `(0.04, -0.02) m/s²`, over 120 seconds. It defaults
to 3 m seeded measurement noise and the CA workflow. All synthetic trajectories
now supply analytical `x_true, y_true, vx_true, vy_true, ax_true, ay_true`, evaluated
from their scenario equations at each timestamp. Truth is independent of noise;
velocity is never obtained by differentiating positions. Existing sample positions,
timestamps and seeded noise are unchanged.

Compact metrics report sample count, position RMSE, velocity RMSE, mean/max
position error and runtime. Errors are Euclidean vector errors over **all samples,
including initialization**, with no warm-up exclusion. Truth is used only for
scoring/plotting, never for estimator updates. Missing position or velocity truth
pairs produce N/A for the corresponding metrics; CSV import keeps only the four
core columns, so CSV estimates have no truth-based scores. Empty tracks return
empty state columns and N/A errors; a single sample retains measured position
with zero velocity (and zero CA acceleration).

Measurements, available ground truth and the selected estimate share the existing
equal-scale plot and Playback. Playback clips the precomputed causal estimates to
the same timestamp, while the current-position marker remains on the latest
measurement. Data contains state estimates and Kalman position uncertainty;
Diagnostics records assumptions. These are filtering estimates; the optional
Phase 2B-1 prediction overlay is described below. Single-estimator mode uses only the selected estimate. Initial
transients, noisy velocity estimates and model mismatch remain possible; neither
fixed gains nor noise settings are automatically tuned. No dependencies were added.

### Phase 2A-2: Piecewise maneuver and estimator comparison

Choose **Piecewise maneuver → State estimation**. This deterministic 120-second
scenario starts at `(0, 20) m` with velocity `(2, 1) m/s` and defaults to 3 m seeded
measurement noise:

| Time interval | Motion | Acceleration (m/s²) |
| --- | --- | --- |
| 0–30 s | Constant velocity `(2, 1) m/s` | `(0, 0)` |
| 30–60 s | Constant acceleration | `(0.1, -0.1)` |
| 60–90 s | New constant velocity `(5, -2) m/s` | `(0, 0)` |
| 90–120 s | Deceleration to `(2, -0.8) m/s`, without reversing | `(-0.1, 0.04)` |

Position and velocity truth are continuous at every boundary. Acceleration changes
instantaneously, taking the **new segment's value** at 30, 60 and 90 s; the 120 s
endpoint retains the final segment's acceleration. All six truth fields are
analytical, evaluated at each timestamp independently of sample spacing and noise.

Enable **Compare estimators** to run Alpha-Beta, Kalman CV and Kalman CA on the
**same input DataFrame**, without regeneration, resampling or estimator chaining.
The Algorithm selector is disabled while comparing. All existing gains and
process-noise controls are available; **Measurement std (m)** is shared by both
Kalman filters, as in the single-estimator workflow. Defaults, units, validation
and estimator implementations are unchanged. Disable comparison to return to the
selected single estimator; changing mode or parameters hides results until Run.

The plot overlays measurements, available ground truth and all three estimates,
distinguished by both line style and color. The compact Metrics table shows
position/velocity RMSE, mean/max position error and each estimator's runtime in
fixed Alpha-Beta / CV / CA order. There is no automatic ranking or “best” label.
Errors cover the **full trajectory, including initialization transients**; missing
truth remains N/A. Runtime measures each complete estimator call, including
validation and metric computation, and varies with machine load.

Playback clips all estimate histories to the same measurement timestamp and keeps
full-run axis bounds and metrics fixed. The current-position marker stays on the
latest measurement. Data contains all output rows with an `estimator` column;
Diagnostics contains each estimator's existing assumptions. Comparison also works
on other synthetic tracks and selected CSV tracks. It is a single-track comparison,
with no tuning, prediction overlay or additional motion models. No dependencies were added.

### Phase 2B-1: Short-term state prediction

In **State estimation**, with comparison disabled, enable **Show prediction** and
set **Prediction horizon (seconds)** (0.1–60 s, default 10 s). Run the estimator
as usual. Prediction controls update the overlay immediately without rerunning the
estimator, discarding its results or resetting the playback position. The existing
comparison and legacy Filtering workflows have no prediction controls or overlays.

The dashed blue **Prediction** starts at the final estimated state in static mode,
or at the current playback timestamp. Alpha-Beta and Kalman CV use constant velocity
(`p + v*dt`); Kalman CA uses constant acceleration (`p + v*dt + a*dt²/2`). Between
observations, the latest state at/before the playback time is propagated to that
exact time using the same model. No future measurements or future estimated states
are used, and no interpolation between estimator states occurs. Numeric seconds,
datetime timestamps, timezones and track IDs are retained. The independent helper
in `algorithms/prediction.py` returns an `AlgorithmResult` with 51 display samples,
including the origin and horizon endpoint; display resolution is not a tuning control.

A compact caption next to the timeline shows prediction origin/end timestamps and
**Endpoint prediction error**, in metres. Scoring uses `x_true/y_true` only, with
linear interpolation between recorded truth timestamps and exact values at recorded
times. It is an approximation between samples, never truth extrapolation or an input
to prediction. Error is N/A without truth (including CSV) or outside its recorded
interval. Static prediction normally ends beyond the dataset and therefore shows N/A;
use Playback to inspect forecasts within the truth interval.

Estimator Metrics/Data/Diagnostics still describe the full estimation run; the
prediction caption follows the playback time. XY scale remains equal. Playback
bounds include the displayed prediction and may expand to keep it visible. A single
initialized sample is usable (zero estimator velocity/acceleration); empty estimates
cannot predict. Prediction holds the selected motion model fixed, without uncertainty
bands, automatic tuning, coasting logic or rolling forecast benchmarks. Model mismatch
and initialization error can dominate longer horizons. No dependencies were added.

### Phase 2B-2: Missed detections, coasting and reacquisition

Choose **Missed detections → State estimation**, select Alpha-Beta, Kalman CV or
Kalman CA, and Run. **Missing interval (s)** controls the half-open interval
`[start, end)` with no measurement rows. Samples controls the complete expected
update timeline over 0–120 s. The seeded constant-velocity target retains separate
analytical position/velocity/acceleration truth throughout the gap. Changing the
gap does not change measurements outside it. This demonstration uses one estimator;
existing datasets retain comparison and short-term prediction controls unchanged.

The reusable `coast_track(measurements, expected_timestamps, ...)` helper requires
an explicit schedule containing all observation times and starting with an actual
measurement. Numeric seconds and pandas datetime schedules are supported. It runs
the existing estimator on actual observations only, preserving the full elapsed
time and Kalman covariance propagation across gaps. Predicted states at missing
update times reuse `predict_state` with only the last available estimated state.
There are no interpolated or invented measurements. Reacquisition uses the ordinary
estimator update, including Alpha-Beta's existing gain divided by observation dt.

Measurements are muted points, truth is a dark dashed line, estimated observations
use blue segments, coasting uses orange dashes, and reacquisition is a diamond.
Playback steps across the complete expected timeline, displaying **Tracked →
Coasting → Reacquired** and coast age at the latest scheduled update. Reacquired
lasts one update; the next observed update is Tracked. The position marker follows
the estimated state, including during the gap. Data exposes `status`, `coast_age_s`
and `measurement_available`; Events records coast start and reacquisition.

The six compact metrics use these conventions:

- **Missing duration:** first missed scheduled update to the returning observation
  (or end of the supplied timeline for an open gap). It may differ slightly from
  the requested interval because observations follow the sampling grid.
- **Missed updates:** scheduled timestamps with no observation.
- **Maximum coast age:** time since the last observation, including immediately
  before reacquisition; state rows reset age to zero on measurement updates.
- **Coasting endpoint error:** prediction error immediately before reacquisition;
  for an open gap, error at the final scheduled time.
- **Reacquisition error:** position error after the returning measurement update.
- **Runtime:** the complete coasting calculation, in milliseconds.

Errors are in metres and use truth for scoring only; missing truth gives N/A.
For multiple gaps supplied to the helper, duration/counts accumulate and error
metrics report maxima. Existing prediction truth interpolation conventions apply.
The UI demonstrates one configured synthetic gap; it does not infer missed updates
from arbitrary CSV spacing. No association, gating, track lifecycle, multiple
targets or uncertainty ellipses are introduced. A schedule cannot precede track
initialization; single-observation and trailing-gap inputs are supported.

### Algorithm conventions and limits

- **Input contract:** one pandas DataFrame per track, with `track_id`, `timestamp`,
  `x`, `y`. Coordinates must be finite; timestamps must be strictly increasing
  numeric seconds or pandas datetimes. Empty/short tracks have explicit behavior.
  Synthetic data carries analytical `x_true`, `y_true`, `vx_true`, `vy_true`,
  `ax_true` and `ay_true` for error comparison.
- **LTTB:** equal-sample or equal-time buckets follow time order, while triangle areas use physical XY.
  X may be non-monotonic. Output contains original rows, including the endpoints;
  requesting more points than the input returns an unchanged copy. This method
  does not guarantee a geometric error bound.
- **Kalman CV:** NumPy implementation of state `[x, y, vx, vy]`, using actual elapsed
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

## Quality checks

The setup command installs pytest and Ruff through `.[dev]`. Pyright is a separate
development tool and is not included in that extra. If needed, install it with
`.\.venv\Scripts\python.exe -m pip install pyright`, then run from the project root:

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m pyright --pythonpath .\.venv\Scripts\python.exe app.py algorithms core data ui visualization tests
```

The explicit Pyright targets exclude local preview artifacts. No shared Pyright
configuration is checked in. Validated type checks use Pyright with Pylance's
bundled third-party stubs; standalone Pyright can report different library typing
diagnostics when those stubs are absent. Use the same interpreter and stub set when
comparing results.

Tests cover deterministic algorithm behavior, invalid/short inputs, Kalman RMSE
improvement and a closed-form update, positive/negative pattern examples, polygon
containment/spacing, CSV validation, numeric/datetime playback, statistics,
resampling, both smoothers, outlier rules/cleaning, analytical maneuver continuity,
all three estimators, identical-input comparison, causal CV/CA prediction, endpoint
truth scoring and Streamlit workflows.
Browser verification exercises plots, playback and file uploads separately.

The legacy **Filtering** workflow calls `algorithms/filtering.py::kalman_cv`.
**State estimation → Kalman CV** calls the same implementation through
`algorithms/estimation.py::estimate_kalman_cv`, which replaces only the metric set
and adds estimator metadata. These are compatibility workflows, not duplicate
Kalman implementations; regression tests preserve their identical state output.

## Development guidance

Before implementing or modifying the project:

1. Read `AGENTS.md` for engineering and autonomy rules.
2. Read `DESIGN.md` before changing UI or visualization behavior.
3. Keep changes within the explicitly requested phase; preserve the existing demos.
4. Prefer the simplest implementation that is correct, testable, and easy to demonstrate.
