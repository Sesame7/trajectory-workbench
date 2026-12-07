# Trajectory Workbench

Trajectory Workbench **0.4.0** is a local Streamlit app for exploring timestamped
2D trajectories. Load your own CSV or try a built-in scenario, then inspect the
results on an equal-scale XY plot with playback.

| Workflow | What you can do |
| --- | --- |
| Trajectory processing | Inspect sampling and speed, resample in time, smooth, detect threshold outliers, and simplify with sample-based or time-balanced LTTB. |
| State estimation | Compare Alpha-Beta, Kalman CV and Kalman CA. Forecast from the current estimate or explore coasting and reacquisition in the missed-detection demo. |
| Multi-target tracking | Inspect Euclidean gates and one-to-one associations, or run the complete Kalman CV tracker with greedy or Hungarian assignment. |
| Geometry | Detect a closed figure eight and plan lawn-mower coverage for polygons, including areas with holes. |

## Quick start

Use standard CPython **3.14.x**. Clone the release or download its source from
[GitHub Releases](https://github.com/Sesame7/trajectory-workbench/releases/tag/v0.4.0).

```sh
git clone --branch v0.4.0 https://github.com/Sesame7/trajectory-workbench.git
cd trajectory-workbench
```

On Windows PowerShell, run these commands from the project directory.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS or Linux, use `python3.14 -m venv .venv` and `.venv/bin/python` for
the remaining commands. Open the app at [localhost:8501](http://localhost:8501).

1. Choose a data source and dataset or upload a CSV.
2. Select a function and algorithm, adjust parameters, then press **Run**.
3. Use **Playback** to seek or step. Inspect **Metrics**, **Events**, **Data** and
   **Diagnostics** beneath the plot.

For a first run, choose **Figure eight → Simplification**. Try **Piecewise
maneuver → State estimation** to compare filters or **Three-target crossing →
Complete tracker — Hungarian** to inspect tracking through a crossing.

## CSV inputs

Use a UTF-8 CSV with a header and finite numeric `x` and `y` in metres. Use
numeric seconds or ISO 8601 datetimes consistently. Dates normalize to UTC,
and timestamps without an offset are interpreted as UTC.

**CSV** accepts `track_id,timestamp,x,y`. Timestamps must increase strictly
within each track in file order. Select a track in the sidebar. Try the
[single-track datetime example](examples/trajectory.csv) with resampling.

**Multi-target CSV** accepts observations with `timestamp,x,y` and an optional
`measurement_id`. Equal timestamps form one scan, and scan groups must be in
increasing order. Supplied observation IDs must be non-empty and unique in the
file. The app generates IDs such as `m000001` when the column is omitted. Extra
columns stay in source metadata. Try the [two-target example](examples/measurements.csv)
to see a track coast and reacquire.

## Tracking results

**Complete tracker — Greedy** and **Complete tracker — Hungarian** predict with
Kalman CV, gate by XY distance, and match observations one-to-one. Unmatched
observations start tentative tracks, which confirm after three consecutive
hits and are deleted on the first miss. Confirmed tracks coast through misses
and are deleted after five consecutive misses. Synthetic truth identities and
clutter labels are used only for evaluation.

Scan metrics and tables follow playback. **Diagnostics** summarizes the full
run, including scan intervals, association distances, lifecycle counts, and
per-track durations.

Open **Data → Export full-run results** after a complete tracker run.

| CSV | Contents |
| --- | --- |
| `track_states.csv` | Position, velocity and update status for each recorded track state, including deleted tracks. |
| `lifecycle_events.csv` | Creation, confirmation, coasting, reacquisition and deletion events. |
| `associations.csv` | Accepted observation assignments and distances in metres. |

Downloads cover the full run at every playback position. Files are UTF-8, with
numeric seconds or UTC ISO 8601 timestamps. Prediction-only rows have blank
measurement IDs.

## Limitations

- Coordinates use a local Cartesian frame. Convert geographic input to metres before import.
- Measurement CSVs represent observed scans. Timestamp gaps affect prediction
  time, while lifecycle misses count only on recorded scans. Truth scores are
  available for synthetic data.
- The complete tracker uses constant velocity and a fixed gate radius. Crossings,
  clutter and maneuvers can cause ambiguous or incorrect assignments.
- Resampling interpolates XY in time. Centered smoothing operates by sample
  index. Outlier cleanup removes flagged rows.
- Figure-eight detection is a single-cycle heuristic. Polygon coverage models
  a point vehicle and permits travel along boundaries.

## Development

`algorithms/` holds numerical methods, `core/` holds shared trajectory and replay
logic, and `data/` handles generation, CSVs and evaluation. The Streamlit entry
point is `app.py`, with rendering in `ui/` and `visualization/`. Tests live in
`tests/`.

Install `.[dev]` for pytest and Ruff, and install Pyright separately. Run these
commands from the project root using the environment's Python.

```text
python -m pip install -e ".[dev]"
python -m pip install pyright
python -m pytest
python -m ruff check .
python -m ruff format --check .
python -m pyright --pythonpath "$(python -c 'import sys; print(sys.executable)')" app.py algorithms core data ui visualization tests
```

## License

Trajectory Workbench is available under the [MIT License](LICENSE).
