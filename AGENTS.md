# Trajectory Workbench Engineering Rules

## Current scope

README.md documents version 0.3.0, covering Phases 1–3: playback, CSV import,
preprocessing, state estimation/comparison, prediction, single-track coasting,
and complete multi-target Kalman CV tracking from anonymous measurements.
Preserve these capabilities and the original demonstrations. Synthetic truth
identity and clutter labels are evaluation-only, never tracker decision inputs.
Apply the engineering rules below to subsequent work. V0.1 scope and completion
criteria describe the original milestone, not current feature limits. Historical
future-work lists do not authorize additional features.

## 1. Primary objective

Keep the project simple.

Trajectory Workbench is an algorithm demonstration and experimentation workbench. It is not a production distributed system, commercial SaaS product, or large framework.

Prefer working software, clear demonstrations, deterministic tests, and understandable algorithm code over architectural sophistication.

## 2. Autonomy policy

Proceed autonomously whenever a reasonable engineering default exists.

Do not ask for confirmation for routine implementation choices. When uncertain about a minor implementation detail, choose the simplest reasonable option, implement it, test it, and continue.

Record small assumptions in code, tests, comments, or documentation when useful. Do not stop work merely to report them.

### Ask the user only when one of these conditions is met

- A proposed change would violate or materially alter the architecture frozen in this repository.
- A heavyweight dependency, external service, database, frontend framework, or major runtime component would be required.
- Two genuinely different product directions exist and the choice would have lasting consequences.
- A destructive operation would remove or rewrite substantial existing user work or data.
- The requirement is materially ambiguous and different interpretations would produce substantially different products.
- The current design cannot satisfy a defined acceptance criterion without changing project scope.

### Do not ask the user about routine choices such as

- function or variable names;
- exact internal file placement;
- whether to use a list or ndarray internally;
- how many test files to create;
- local refactoring of small helpers;
- minor Plotly configuration details;
- minor Streamlit widget placement;
- exception class naming;
- formatting and style details already governed by `DESIGN.md`.

## 3. Communication policy

Avoid implementation play-by-play.

Do not repeatedly summarize trivial completed steps or request permission to continue to the next routine task.

During implementation, report only:

- blockers;
- decisions that satisfy the escalation criteria above;
- failed acceptance criteria that cannot be resolved autonomously;
- the final phase result, including tests and validation performed.

## 4. Runtime and dependencies

Target runtime:

- CPython `>=3.14,<3.15`
- standard GIL build

Core dependencies:

- streamlit
- plotly
- numpy
- pandas
- scipy
- shapely

Development dependencies:

- pytest
- ruff

Use Pyright for type verification as documented in README.md; it is installed
separately from the `dev` extra.

Do not add dependencies without a concrete need. Prefer standard-library, NumPy, SciPy, pandas, Shapely, Plotly, and Streamlit capabilities before adding another package.

Do not make FilterPy a required dependency for V0.1. Implement the basic Kalman filter directly with NumPy/SciPy so the algorithm remains transparent and easy to explain.

## 5. Architecture

Maintain clear separation between:

- data generation/loading;
- algorithms;
- visualization helpers;
- Streamlit UI.

Algorithm modules must not import Streamlit.

Algorithm modules should not depend on Plotly. They return data or geometry that visualization code can render.

UI code may call algorithms and visualization helpers but should not contain substantive algorithm logic.

Avoid service layers, repositories, dependency injection frameworks, event buses, or other architecture patterns unless a real need appears later.

## 6. Data model

The common trajectory representation should contain at minimum:

- `track_id`
- `timestamp`
- `x`
- `y`

Optional fields may include:

- `vx`
- `vy`
- `speed`
- `heading`
- metadata

Use Cartesian XY coordinates internally for V0.1.

Multi-target tracker input uses `timestamp,measurement_id,x,y` and a shared scan
timeline, including empty scans. The tracker creates its own track IDs; observation
IDs do not carry target identity. Truth and clutter metadata stay in separate tables.

Use Shapely geometry for polygonal areas and geometric planning operations.

## 7. Algorithm API

Prefer small, explicit functions over class hierarchies.

Examples:

```python
result = simplify_lttb(track, target_points=500)
result = kalman_cv(track, params)
result = detect_figure_eight(track, params)
result = plan_lawn_mower_coverage(area, params)
```

Avoid unnecessary inheritance such as:

```text
AlgorithmBase
  -> TrajectoryAlgorithmBase
     -> FilteringAlgorithmBase
        -> KalmanAlgorithmBase
```

Use classes only where persistent state or a coherent domain object clearly justifies them.

## 8. Shared result model

A small `AlgorithmResult` dataclass is encouraged for consistent UI rendering.

It may contain:

- processed tracks;
- detected events;
- metrics;
- optional geometry;
- metadata.

Keep it minimal and practical. Do not build a generalized plugin protocol in V0.1.

## 9. Determinism and state

Algorithm functions should preferably be deterministic.

Do not use global mutable algorithm state.

Synthetic datasets and randomized tests must accept an explicit random seed.

Streamlit session state may be used for UI playback or interaction state, but it must not become the location of core algorithm logic.

## 10. Testing

Every V0.1 algorithm must have at least:

- one deterministic synthetic example;
- one basic correctness test;
- edge-case coverage where failure would be misleading in a demonstration.

Test numerical or geometric behavior, not screenshots.

For geometry algorithms, use tolerances appropriate to floating-point computation.

For Kalman filtering, verify that the implementation improves a suitable error metric on a deterministic noisy synthetic trajectory.

For LTTB, verify output size, endpoint preservation, and stable behavior on simple input.

For figure-eight detection, include positive and negative synthetic examples.

For lawn-mower coverage, verify generated path geometry remains consistent with the intended polygonal region and basic spacing behavior.

## 11. Performance

Optimize only after measurement.

Prefer:

1. straightforward correct Python;
2. NumPy/SciPy vectorized operations;
3. targeted optimization after profiling.

Do not introduce threads, multiprocessing, async frameworks, native extensions, GPU code, or caching layers for speculative performance gains.

## 12. UI and visualization

Before modifying UI or visualization behavior, read `DESIGN.md`.

The trajectory canvas is the primary visual focus.

The application shell should remain consistent across algorithms. Do not create a different page layout or visual language for each algorithm.

## 13. Historical scope restrictions for V0.1

Do not add unless explicitly required:

- database;
- authentication;
- REST API;
- React/Vue/Svelte or another frontend framework;
- message queue;
- microservices;
- GPU dependency;
- dynamic plugin framework;
- cloud deployment infrastructure;
- internationalization framework;
- ADS-B integration;
- GeoLife integration;
- live TCP/UDP/WebSocket ingestion;
- advanced tracking algorithms beyond the defined V0.1 demos.

Potential future algorithms such as Douglas-Peucker, Visvalingam, CA/IMM filters, DTW, geofencing, clustering, Hungarian association, JPDA, multi-agent coverage, and real-world data sources are intentionally out of scope for V0.1.

## 14. Historical definition of done for V0.1

V0.1 is complete when all of the following are true:

- the Streamlit application launches successfully;
- at least one deterministic synthetic dataset is available;
- the main trajectory plot uses equal X/Y scale for physical XY coordinates;
- the sidebar exposes a consistent Dataset / Function / Algorithm / Parameters / Run workflow;
- LTTB simplification is implemented and demonstrated;
- constant-velocity Kalman filtering is implemented and demonstrated;
- figure-eight detection is implemented and demonstrated;
- lawn-mower polygon coverage planning is implemented and demonstrated;
- relevant metrics/events/results are visible below the main plot;
- core algorithms have deterministic automated tests;
- `pytest` passes;
- `ruff check .` passes;
- the README setup and run instructions are accurate.

When these criteria pass, stop. Do not expand scope merely because additional ideas are listed elsewhere.
