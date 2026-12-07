# Trajectory Workbench engineering guide

Keep this local experimentation tool easy to run and understand. Prefer small
functions, deterministic examples, and focused changes.

- Keep algorithm and evaluation code independent of Streamlit and Plotly. The
  tracker accepts anonymous XY observations and a scan timeline. Synthetic truth
  and clutter labels belong in evaluation and reference plots.
- Use Cartesian metres, numeric seconds or pandas datetimes, and explicit
  validation at data boundaries. Preserve IDs, sample order and timestamp
  semantics. Keep algorithms deterministic and seeds explicit.
- Read [DESIGN.md](DESIGN.md) before changing the interface. Keep the existing
  workflow and put significant behavioral details alongside their controls.
- Test numerical and geometric behavior, lifecycle transitions, and data
  boundaries. Verification commands are in [README.md](README.md).
- Target CPython 3.14 and use the dependencies in `pyproject.toml`. Keep local
  artifacts in `artifacts/` and credentials outside version control.
