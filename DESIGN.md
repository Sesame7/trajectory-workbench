# Trajectory Workbench Design Guidelines

## 1. Design intent

Trajectory Workbench is a scientific and engineering visualization tool.

The interface should feel:

- technical;
- precise;
- calm;
- compact;
- data-first.

It should not resemble:

- a marketing website;
- a consumer mobile app;
- a futuristic command center;
- a decorative AI dashboard.

The UI exists to expose algorithms and data clearly. The visualization is more important than decorative interface elements.

## 2. Visual direction

Use an Engineering Workbench / Scientific Visualization style.

Default theme: light.

Prefer:

- neutral backgrounds;
- restrained blue accent;
- subtle borders;
- small corner radius;
- minimal shadows;
- medium-to-high information density;
- precise labels and units.

Avoid:

- gradients;
- glassmorphism;
- neon colors;
- glow effects;
- large decorative illustrations;
- excessive cards;
- oversized hero sections;
- ornamental animation;
- visual effects that compete with the trajectory plot.

## 3. Application layout

Use one consistent application shell.

### Left sidebar

Use the sidebar for controls in this order where applicable:

1. Dataset
2. Function
3. Algorithm
4. Parameters
5. Run / Reset

### Main area

The main area is dominated by the primary 2D trajectory or geometry visualization.

### Bottom area

Use the area below the main visualization for:

- Metrics
- Events
- Data
- Diagnostics

Tabs may be used when they reduce clutter, but do not hide the most important result behind several levels of navigation.

The application should not create a completely different layout for each algorithm.

## 4. Typography

Use Streamlit/system sans-serif typography unless there is a strong reason not to.

Prefer:

- short labels;
- standard engineering terminology;
- compact headings;
- tabular numerical presentation.

Use monospace selectively for:

- IDs;
- coordinates;
- raw values;
- debug or diagnostic information.

UI and documentation should use English in V0.1.

## 5. Visualization principles

Trajectory plots must prioritize geometric accuracy and truthful representation.

### Coordinate scale

When plotting physical XY coordinates, X and Y must use equal scale by default.

A circle must appear as a circle, not an ellipse caused by display scaling.

### Units

Always display units when a metric or axis has a physical unit.

Good:

- `RMSE: 12.4 m`
- `Speed: 31.2 m/s`
- `Runtime: 8.3 ms`

Bad:

- `RMSE: 12.4`
- `Speed: 31.2`

### Data fidelity

Do not visually smooth trajectories unless smoothing is itself part of the algorithm being demonstrated.

Do not transform, interpolate, or simplify plotted data merely for appearance without making that transformation explicit.

## 6. Visual semantics

Use consistent visual meaning across the application.

Recommended semantics:

- raw measurements: small muted points;
- original trajectory: thin neutral line;
- processed or filtered trajectory: primary accent solid line;
- predicted trajectory: dashed line;
- ground truth: dark neutral line with distinct style;
- anomaly or warning: explicit marker plus warning color;
- selected target: emphasized marker or outline;
- detected event: distinct marker or annotation.

Do not communicate important state using color alone. Combine color with line style, marker shape, label, or annotation when appropriate.

## 7. Interaction

Standard interactions should be available where useful:

- zoom;
- pan;
- reset view;
- hover inspection;
- target selection;
- timeline playback for time-dependent demonstrations.

Hover information should use a consistent order where applicable:

- Track ID
- Timestamp
- X
- Y
- Speed
- Heading

Do not add animation merely for visual decoration.

## 8. Algorithm comparison

When comparing original and processed trajectories:

- keep both visible when possible;
- make their visual roles obvious;
- display point counts or reduction ratio for simplification algorithms;
- display relevant error metrics for filtering algorithms;
- display event confidence/features for pattern detection;
- display coverage/path metrics for planning algorithms.

The user should be able to understand what changed without reading source code.

## 9. Metrics and numeric presentation

Keep metric labels concise.

Use appropriate precision. Do not display meaningless decimal places.

Examples:

- coordinates: precision appropriate to dataset scale;
- percentages: usually one decimal place;
- runtime: milliseconds with practical precision;
- point counts: integers;
- confidence scores: two or three significant decimals when useful.

Prefer stable units within one view rather than switching units automatically in ways that make comparisons difficult.

## 10. Components and styling

Reuse native Streamlit components before creating custom HTML/CSS.

Prefer theme configuration in `.streamlit/config.toml` over custom CSS.

Use custom CSS only when Streamlit theming cannot express an important requirement.

Do not create bespoke card styles or decorative component variants for individual algorithms.

## 11. Plotly conventions

Use Plotly for the main visualization.

Default expectations:

- equal aspect ratio for physical XY plots;
- clear axis titles and units;
- restrained gridlines;
- readable hover labels;
- no unnecessary 3D effects;
- legends only when they improve interpretation;
- sensible margins so the plot remains the visual focus.

Do not rely on a single color difference to distinguish critical series.

## 12. Accessibility and clarity

Use clear labels rather than icon-only controls for important actions.

Avoid low-contrast text.

Avoid dense blocks of explanatory prose in the main workspace. Put concise help text near controls when needed and keep longer explanations in documentation.

## 13. Design priority

When design goals conflict, use this order:

1. Correct representation of data
2. Readability
3. Interaction
4. Consistency
5. Visual polish

Correctness always wins over decoration.
