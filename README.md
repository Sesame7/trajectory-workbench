# Trajectory Workbench

A local Streamlit workbench for inspecting and experimenting with timestamped 2D
trajectories. **Version 0.3.0 covers Phases 1–3:** single-target data processing and
preprocessing; state estimation, prediction and coasting; and complete multi-target
tracking from anonymous measurements. Original algorithm demonstrations and polygon
coverage planning remain available. Coordinates are Cartesian XY in metres.

## Capabilities

- Deterministic synthetic datasets and local CSV import with single-track selection.
- Anonymous multi-target measurement CSV import for complete Greedy/Hungarian tracking.
- Equal-scale XY plots, timestamp-based playback, and compact trajectory statistics.
- Uniform-time resampling, Moving Average and Savitzky–Golay smoothing, and threshold
  outlier detection with optional cleaning.
- Standard XY LTTB and a project-specific time-balanced, exact-count LTTB variant.
- Alpha-Beta, Kalman CV and Kalman CA estimation with analytical synthetic truth,
  shared error metrics, and optional three-estimator comparison.
- Constant-velocity, constant-acceleration and piecewise-maneuver scenarios.
- Causal short-term prediction from the final state or current playback time.
- Missed-detection coasting and reacquisition with a configurable synthetic gap.
- Three-target simulation, Euclidean gating, and greedy/global one-to-one association.
- Complete multi-target CV tracking from anonymous observations, with initiation,
  lifecycle, scan playback, full-run diagnostics and CSV downloads, and separate
  synthetic evaluation.
- Figure-eight detection and lawn-mower coverage of polygons, including holes.

The UI keeps one shell: **Controls → Data / Analysis / Parameters**, the main plot,
then **Metrics**, **Events**, **Data** and **Diagnostics**. No database, external
service or frontend framework is required.

## Setup and run

Use standard, GIL-enabled **CPython 3.14.x** (`>=3.14,<3.15`). Windows 10/11 x64 is
the primary validation target. From PowerShell in the project directory:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open [the local workbench](http://localhost:8501); stop it with `Ctrl+C`. Activation
is optional. If `py` is unavailable, use the full path to Python 3.14. On macOS/Linux,
use `python3.14` and `.venv/bin/python` instead.

Runtime dependencies are Streamlit, Plotly, NumPy, pandas, SciPy and Shapely.
Streamlit 1.53 or later is required for the compact container spacing. The `dev`
extra installs pytest and Ruff; Pyright is installed separately.

## Workflow

Choose Synthetic, CSV (single-track), or Multi-target CSV under Data, then Function and
Algorithm, set parameters, then **Run**. Changing analysis inputs hides stale
results until Run; **Reset** restores the default demo. Operations always use the
selected original input; preprocessing results are not automatically chained.
Polygon datasets expose coverage planning. Missed detections and Three-target crossing
expose their dedicated demonstrations; other trajectories expose the general functions.

| Try | What to inspect |
| --- | --- |
| Figure eight → Simplification | Original samples versus an exact target count. |
| Irregular sampling → Simplification | Sample-count and time-balanced buckets across sparse regions and a gap. |
| Noisy constant velocity → Filtering | The original Kalman CV demo and before/after position RMSE. |
| Constant acceleration → State estimation → Kalman CA | Estimated position, velocity and acceleration. |
| Piecewise maneuver → State estimation → Compare estimators | All three estimators on identical observations. |
| State estimation → Show prediction | A dashed forecast from the selected state. |
| Missed detections → State estimation | Tracked → Coasting → Reacquired. |
| Three-target crossing → Multi-target tracking | Current-scan predictions, gates and ambiguous candidates near 30 s. |
| Three-target crossing → Complete tracker — Greedy / Hungarian | Tracks created from observations, measurement updates, coasting and lifecycle history. |
| Position spike → Outlier detection | Threshold violations and retained rows. |
| Figure eight → Pattern detection | Crossing and two-lobe detection; Circle/Open wave are negative examples. |
| Rectangle / Concave area / Area with obstacle → Coverage planning | Survey lanes, transit, path length and coverage. |

Synthetic noise uses the visible seed (default `7`). Plotly supports pan, zoom,
hover inspection and reset; physical XY axes retain equal scale.

### CSV import

Upload a local UTF-8 CSV with required columns `track_id,timestamp,x,y`; column
order may vary. Extra columns are ignored. For example:

```csv
track_id,timestamp,x,y
target-1,0,10,20
target-1,0.5,12,21
target-1,2,17,25
```

IDs remain text, including leading zeros. XY must be finite numbers in metres.
Timestamps must be numeric seconds or pandas-compatible datetimes, consistently
within the file. ISO 8601 is recommended. Datetimes normalize to UTC; timezone-free
timestamps are interpreted as UTC. Per-track times must be strictly increasing in
file order, without duplicates or missing values. Different tracks may be interleaved.

Validation errors are shown without sorting, repairing or dropping invalid rows.
For multiple IDs, choose **Selected track**; the sidebar summarizes rows, tracks and
time range. Imported tracks support plotting, playback, preprocessing, estimation,
comparison and prediction. Truth-based metrics show N/A because CSV imports retain
only the four core columns. Files are read into local memory without modifying the
source or using an upload service. Empty input is rejected; Streamlit's upload limit
applies (200 MB by default).

### Multi-target measurement CSV import

Choose **Data source → Multi-target CSV**, upload a UTF-8 CSV, then select
**Complete tracker — Greedy** or **Complete tracker — Hungarian** and Run.
Required columns are `timestamp,x,y`; `measurement_id` is optional:

```csv
timestamp,x,y
0.0,10,20
0.0,50,30
0.5,11,20
0.5,49,31
```

Supplied IDs remain unchanged text (including leading zeros) and must be non-empty
and unique across the file. If absent, IDs are generated as `m000001`, `m000002`, …
in original source-row order. XY must be finite numeric metres. Numeric seconds and
pandas-compatible datetimes use the same parsing/UTC conventions as single-track CSV.
Mixed numeric/datetime values and missing/invalid timestamps are rejected.

Exactly equal parsed timestamps form one scan. Repeated timestamps within a scan
are valid, but scan groups must increase in source order: `0,0,0.5,0.5,1` is valid;
`0,0.5,0` is rejected. There is no sorting, tolerance grouping or repair. The compact
summary shows measurement/scan counts, duration, mean/max measurements per scan,
timestamp type and whether IDs were supplied or generated.

Extra columns are preserved as strings in the importer's separate source DataFrame.
Only `timestamp,measurement_id,x,y` reaches the tracker. Even CSV columns named
`truth_target_id` or `is_clutter` are source metadata only: external CSV never runs
synthetic truth evaluation, and its truth-based metrics show N/A. Equal-scale plotting,
track lifecycle and scan playback use the existing complete tracker. Teaching modes
with supplied priors remain available for the synthetic scenario.

**Only scans with at least one measurement row are represented.** Gaps between
recorded timestamps use actual elapsed time for prediction but do not imply extra
missed scans for lifecycle counting. No empty-scan rows or separate scan schedules
are inferred/imported.

### Playback and statistics

Enable **Playback** below the plot. Play/Pause, Previous/Next, an elapsed-time
slider and 0.5x/1x/2x/5x speeds use actual timestamps. The absolute timestamp is
displayed. Pause to seek; stepping also pauses. Playback stops at the end; Play
then restarts. Changing inputs or running again restores the static view.

The non-blocking Streamlit fragment updates about five times per second. In
scan-based multi-target workflows, scan tables and metrics follow the current scan.
Lifecycle events and created/deleted counts accumulate through that scan. The
complete tracker's full-run diagnostics and CSV downloads cover the entire run.
In other workflows, the result tables and metrics describe the full run.
Normally the position marker holds the latest original sample. Coasting instead
follows scheduled estimated states, and prediction starts at the exact playback
time. Bounds stay fixed during ordinary playback but can expand for predictions.
Browser scheduling may skip display frames; use stepping to inspect brief events.

Selected-track statistics describe the original input: point count, start/end time,
duration, path length, net displacement, mean/min/max sampling intervals and
mean/max speed. Mean speed is path length divided by duration; maximum speed uses
consecutive position/time differences. Unavailable short-track metrics show N/A.

### Preprocessing and simplification

- **Uniform-time resampling:** select Function → Preprocessing and a target interval.
  Linear XY interpolation starts at the first timestamp; both endpoints are retained,
  so the final interval may be shorter. For duration 5 s and interval 2 s, output times
  are `0, 2, 4, 5`. Only core columns are returned. No sorting, repair or extrapolation
  occurs. Minimum UI interval is 1 ms; output is limited to 100,000 points.
- **Smoothing:** Moving Average uses centered windows truncated at boundaries.
  Savitzky–Golay uses SciPy's `mode="interp"`. Both restore original XY endpoints
  and preserve timestamps/IDs, returning core columns only. Window size must be odd,
  positive and no larger than the track; polynomial order must be below window size.
  These offline, sample-index methods may use future samples and do not account for
  irregular time spacing. Savitzky–Golay can overshoot; endpoint noise is retained.
- **Outlier detection:** independently enable position-jump, speed and acceleration
  thresholds. A strict threshold violation flags the later sample. Acceleration uses
  three samples and the change in velocity vectors divided by their midpoint time
  separation, so turns also count. Rules run once on original observations; a spike
  can flag adjacent samples. Optional cleaning retains unchanged rows with no repair
  or interpolation. Events records the rules and values for each detection.
- **LTTB:** Equal sample count retains standard XY behavior. Equal time span (exact
  count) is a project-specific time-balanced variant, not a new original algorithm.
  It divides the interior timestamp range into `N-2` buckets, selecting XY triangles.
  Empty-bucket quota is filled from the largest temporal gaps that still contain
  unselected samples, maximizing triangle area against each gap's endpoints. Earlier
  gaps/samples win ties; initial selections remain. Both strategies retain endpoints
  and exactly `min(N, input size)` original rows in time order, without interpolation.
  Metrics include mean/max selected sampling intervals. Neither strategy guarantees
  a geometric error bound or maximum time interval.

Original and processed results appear together. Numeric and datetime timestamps
are supported; invalid parameters produce errors rather than silent adjustments.

### State estimation and comparison

Under **State estimation**, choose Alpha-Beta, Kalman CV or Kalman CA. All consume
the same timestamped XY contract and use actual elapsed intervals. Outputs retain
`track_id,timestamp,x,y,vx,vy`; CA also provides `ax,ay`.

| Estimator | Model and controls |
| --- | --- |
| Alpha-Beta | Constant velocity; alpha position gain and beta velocity gain. Velocity correction is `beta * residual / dt`. |
| Kalman CV | Constant velocity with continuous white acceleration; measurement std (m), process-noise std (m/s^1.5). |
| Kalman CA | Constant acceleration with continuous white jerk; measurement std (m), jerk-noise std (m/s^2.5). |

Initialization uses the first measured position and zero velocity/acceleration.
Kalman filters use a 10 m/s velocity prior std; CA also uses a 1 m/s² acceleration
prior std. Synthetic truth is analytical and independent of noise, including true
velocity; it is used only for plotting/scoring. Shared metrics report position RMSE,
velocity RMSE, mean/max position error and runtime over **all samples, including
initialization**. Missing truth yields N/A.

**Compare estimators** overlays all three on identical measurements/timestamps and
shows a compact metric table in fixed order, without ranking. Both Kalman filters
share the measurement-noise setting. Playback clips all histories to the same time.
The original **Filtering** workflow remains available: it calls the same Kalman CV
implementation as State estimation, with its original metrics.

The **Piecewise maneuver** scenario has four 30-second segments: constant velocity,
constant acceleration, a new constant velocity, then deceleration. Position and
velocity truth are continuous at boundaries; acceleration takes the new segment's
value. **Constant acceleration** provides a separate deterministic CA scenario.

### Short-term prediction

In single-estimator State estimation, enable **Show prediction** and set the horizon
(0.1–60 s, default 10 s). The dashed forecast uses CV for Alpha-Beta/Kalman CV and CA
for Kalman CA, with 51 internal display points. It starts at the final estimate in
static mode or the exact playback timestamp. Between observations, the latest
available state is propagated forward; no future measurements, future states or
state interpolation are used. Horizon changes update the overlay without rerunning
the estimator or resetting playback.

The timeline caption reports endpoint error in metres when truth covers that time,
otherwise N/A (including CSV and usually static forecasts). Scoring linearly
interpolates recorded truth, never extrapolates it, and never feeds prediction.
This is an approximation between truth samples. Comparison, legacy Filtering and
the dedicated coasting demo do not expose this separate prediction overlay.

### Missed-detection coasting and reacquisition

**Missed detections** uses a noisy constant-velocity target with a configurable
half-open missing interval `[start, end)`. Measurement rows are absent in the gap;
the complete analytical truth and expected-update timeline remain available.
Changing the gap preserves observations outside it.

Choose one estimator and Run. During missing updates, the last available estimated
state propagates causally through the existing prediction helper. No measurements
are invented. Returning observations use normal estimator updates with the full
observation interval, including Kalman covariance propagation. Playback shows
**Tracked → Coasting → Reacquired**, followed by Tracked on the next observation.
Reacquisition resets coast age to zero and lasts one scheduled update.

Muted measurement points, dark dashed truth, blue estimates, orange dashed coasting
and reacquisition diamonds distinguish the results. Events records coast start/end;
Data includes `status`, `coast_age_s` and `measurement_available`. Metrics report:

- Missing duration: first missed scheduled update to return, or timeline end for an
  open gap; this can differ from the configured interval due to the sampling grid.
- Missed expected updates and maximum coast age (time since the last observation,
  including immediately before reacquisition).
- Coasting endpoint error **before** the returning update and reacquisition error
  **after** it, or N/A without truth. Open gaps score their final scheduled state.
- Runtime in milliseconds. For multiple gaps passed to the helper, durations/counts
  accumulate and error metrics report maxima.

The reusable helper accepts numeric/datetime schedules containing all observations
and starting with a measurement; trailing gaps and single observations are supported.
The UI demonstrates one synthetic gap and does not infer missing updates from CSV.

### Multi-target simulation and demonstration modes

**Three-target crossing → Multi-target tracking** simulates 60 seconds at 2 Hz.
Two CV targets cross at 30 s; a third stays isolated. Controls set measurement noise,
detection probability, mean Poisson clutter per scan, seed and gate radius. The same
seed and settings reproduce every scan. Detections are Bernoulli trials and clutter
is uniform in a fixed XY window.

Anonymous measurements contain only `timestamp,measurement_id,x,y`. Observation IDs
are assigned after shuffling each scan and contain no target identity. Synthetic
truth identity and clutter labels are **evaluation-only and unavailable to tracker
decisions**. Truth has analytical position/velocity and lives in separate tables.

The following teaching modes use three supplied prior states without measurement
updates; they remain separate from the complete tracker:

- **Euclidean gating:** retain every pair with XY distance **<= gate radius**.
  Multiple/shared candidates, empty gates and ungated measurements remain visible.
- **Greedy Nearest Neighbor:** select the shortest feasible pair while both IDs are
  unused. Distance ties use track ID, then measurement ID.
- **Hungarian / Global Nearest Neighbor:** maximize feasible match count, then minimize
  total distance. Gate-invalid edges are infeasible; dummy choices allow unmatched
  tracks. Sorted IDs make equal-cost cases repeatable.

Both association methods enforce one-to-one matches without ranking either method.
Plots show current-scan gates, measurements and association lines with historical
trails. Metrics and tables follow the selected scan; static mode shows the final scan.
Correct/incorrect/clutter counts use an explicit prior-to-target mapping only after
association. Incorrect includes clutter assignments. Scan runtime excludes evaluation;
Diagnostics also reports full-run time.

Association demos replay lifecycle metadata independently of the fixed priors. A
prior's first assignment creates a Tentative record; later hits/misses drive it.
Deleted records cannot revive. Unmatched observations do not initiate tracks in these
teaching modes, and the plot continues to show the fixed priors regardless of lifecycle.

### Complete multi-target tracking

Select **Complete tracker — Greedy** or **Complete tracker — Hungarian** under
Multi-target tracking. Both start with no supplied tracks and use this pipeline:

**Anonymous measurements → track initiation → Kalman CV prediction → Euclidean gating
→ Greedy/Hungarian association → measurement update or coasting → lifecycle management
→ persistent tracks.**

On the first scan, each measurement creates a Tentative track. On later scans,
existing active tracks predict, gate, associate and update/coast before unmatched
observations initiate new tracks. Births enter gating on the next scan. Initial
position is the observation and velocity is zero; no synthetic measurements are
inserted during misses.

The shared lifecycle rules are:

- Birth counts as hit one; three consecutive hits confirm a track.
- A Tentative miss deletes immediately. A Confirmed miss enters Coasting.
- Reacquisition returns to Confirmed and resets misses. The fifth consecutive miss
  deletes the track. Deleted IDs are never reused or included in later decisions.

`algorithms.tracking.track_measurements(measurements, timestamps)` also exposes the
core as a Python API. Supply only the four anonymous measurement columns, globally
unique observation IDs and an increasing scan timeline including empty scans.
Numeric seconds and pandas datetimes are supported; extra truth/clutter columns are
rejected. Defaults are Hungarian, an 8 m gate, 3 m measurement std, 0.2 m/s^1.5 process
noise std and 10 m/s initial velocity std. The UI retains these internal noise defaults;
the simulation's noise control changes observations, not filter tuning.

Playback reads recorded states on the scan timeline. Seeking does not mutate or
rerun a live tracker. Blue trails show estimated tracks; muted deleted trails are
history only. Open circles, filled circles and orange diamonds identify Tentative,
Confirmed and Coasting positions. Association lines connect current pre-update
predictions to observations. Truth is explicitly labeled evaluation-only. Events
retains lifecycle transitions through the selected scan; Data shows observations and
unmatched observations that initiate tracks. Diagnostics includes state/covariance
history through the selected scan and a separate full-run summary.

### Full-run tracker diagnostics

The **Diagnostics** tab shows the same full-run figures throughout playback for both
complete tracker modes. The summary uses recorded scans, states, events and
associations, and works with synthetic measurements and CSV inputs without truth.

- **Input:** measurement and scan counts, elapsed time from first to last scan,
  and min, mean and max for intervals in seconds and measurements per scan.
  Intervals are differences between consecutive recorded timestamps. Synthetic
  scans with zero measurements count toward measurements-per-scan statistics.
  For a measurement CSV, those statistics cover observed scans only and the
  zero-measurement scan count is N/A. A single scan has no interval statistics.
- **Tracking:** created/deleted totals, distinct tracks with a confirmation event,
  deleted tracks without a confirmation event, and the number of reacquisition
  events. Accepted association count and mean/max pre-update distance (m) come
  from the assignment history. Distances are N/A when there are no assignments.
  Runtime (ms) measures the tracker run. These figures describe tracker behavior
  and do not classify clutter, missed detections or tracking quality.
- **Per-track summary:** first and final recorded timestamps, final lifecycle state,
  duration in seconds, whether the track ever confirmed, and counts of initializations,
  subsequent measurement updates and Coasting rows. Deleted tracks retain their
  deletion timestamp as the endpoint. Duration describes the recorded track span.

Synthetic truth evaluation remains under the selected scan details.

### Export complete tracker results

After a successful **Complete tracker — Greedy** or **Complete tracker — Hungarian**
run, open **Data → Export full-run results**. The three CSV downloads are available
for both synthetic measurements and imported multi-target CSVs. Each covers the
whole run regardless of playback position.

- `track_states.csv` contains all estimated states, including history for deleted
  tracks and their final Deleted states. Prediction-only rows have blank measurement IDs.
- `lifecycle_events.csv` contains lifecycle transitions in their recorded order.
- `associations.csv` contains accepted one-to-one assignments and distances in metres.
  Runs with no matches still produce the column headers.

Files use UTF-8 and fixed column order. Numeric timestamps stay in seconds.
Datetime timestamps use ISO 8601 in UTC with fractional seconds. Downloads exclude
gating candidates, synthetic truth, clutter labels and evaluation fields.

### Synthetic tracker evaluation

Evaluation runs after tracking. Each generated track's evaluation identity is fixed
to its birth observation's hidden target label. Births are not scored associations.
A later match is correct only if its non-clutter label agrees with that birth identity.
Clutter-born tracks have no target identity and cannot score correct matches.
Incorrect includes clutter assignments, which are also reported separately.
Identities never change to improve scores; no labels feed back into tracking.

Metrics report current active/Tentative/Confirmed/Coasting counts and current-scan
correct/incorrect/clutter assignments, plus cumulative created/deleted counts.
Confirmed-position RMSE (m) compares anchored Confirmed tracks with their birth
target's truth at the exact scan time, or N/A when none can be scored. Multiple tracks
may share an identity; clutter-born tracks are excluded from position error. This
simple evaluation does not penalize duplicate/missing tracks through global truth
matching. Runtime is the full tracker replay in ms, excluding evaluation.
ID-switch and fragmentation metrics are not implemented.

## Scope and limitations

- Multi-target input supports synthetic scans or anonymous measurement CSVs. CSV
  cannot represent zero-detection scans or provide truth evaluation. No geographic
  projection or live ingestion.
- The complete tracker uses Kalman CV, fixed-radius Euclidean gates (not
  covariance-aware/Mahalanobis gates), consecutive-hit confirmation and
  consecutive-miss deletion. No M-of-N confirmation, IMM, JPDA/MHT or EKF/UKF.
- No automatic tuning, uncertainty ellipses or forecast uncertainty bands. Fixed
  motion models can lag maneuvers; initialization and model mismatch affect errors.
- Figure-eight detection is a heuristic for one closed two-lobe cycle, not a general
  interval classifier. Shape score is descriptive, not a probability. Optional
  detection smoothing is explicitly plotted; heavy noise/partial cycles can mislead.
- Coverage assumes a point vehicle with boundary travel permitted, no turn radius
  or obstacle clearance. Survey swaths exclude transit; narrow regions may remain
  uncovered. More than 2,000 lanes is rejected.
- Imported data is never silently repaired. Algorithms are demonstrations, not a
  production tracking system.

## Project structure and architecture

```text
app.py                       Streamlit shell and workflow controls
pyproject.toml               Version, dependencies, packaging and quality configuration
.streamlit/config.toml       Theme and local UI configuration
core/                       Validation, results, statistics, playback clock and tracker scan views
data/                       Synthetic generators, CSV import/export and separate truth evaluation
algorithms/                 Independent numerical/geometric functions
  estimation.py, filtering.py, prediction.py, coasting.py, gating.py, association.py
  simplification.py, resampling.py, smoothing.py, outliers.py
  patterns.py, coverage.py, lifecycle.py, lifecycle_replay.py, tracking.py
visualization/              Equal-scale trajectory, gating and complete-tracker plots
ui/                         Playback interaction, scan results and statistics display
tests/                      Deterministic algorithm, integration and Streamlit tests
AGENTS.md, DESIGN.md         Engineering rules and frozen UI design guidelines
```

Tracks are pandas DataFrames with `track_id,timestamp,x,y`; coordinates are finite
and timestamps strictly increasing per track. Optional state/truth fields serve
specific algorithms. Polygon areas use Shapely. `core/result.py::AlgorithmResult`
holds optional tracks/events, metrics, geometry and metadata. Algorithms import
neither Streamlit nor Plotly; UI and visualization render their outputs.

Keep local preview logs, PID files, screenshots and scratch CSVs in ignored
`artifacts/`. Environments, caches, build outputs and Streamlit secrets are ignored.
Read AGENTS.md and DESIGN.md before changes; preserve existing workflows and keep
new work within its explicitly requested scope.

## Quality checks

From the project root, after installing `.[dev]`:

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m pyright --pythonpath .\.venv\Scripts\python.exe app.py algorithms core data ui visualization tests
```

Pyright is separate from the `dev` extra; install it if needed with
`.\.venv\Scripts\python.exe -m pip install pyright`. Explicit source/test targets
exclude preview artifacts. No shared Pyright configuration is checked in. Some
earlier validation used Pylance's bundled third-party stubs; standalone Pyright can
report different library diagnostics without those stubs. Match the interpreter
and stub set when comparing results.

Tests cover deterministic algorithms, invalid/short inputs, CSV validation,
numeric/datetime playback and processing, analytical truth, identical-input
comparison, causal prediction/coasting, reacquisition, simulation/gating/association,
lifecycle, complete tracking, deterministic seeking, separate truth evaluation and
Streamlit integration.
Browser checks separately exercise plotting, playback and file uploads.
