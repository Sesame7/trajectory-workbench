# UI design

Use one compact scientific workbench. The sidebar contains Data, Analysis, then
Parameters and Run/Reset. The XY plot is primary. Use the area below it for
playback, Metrics, and the Events, Data and Diagnostics tabs.

- Keep physical X and Y at equal scale. Show units in axis titles, controls and
  results. Plot recorded values unless the view explicitly represents processing
  or prediction.
- Use muted measurements, a blue result line, dashed predictions, and dark
  reference truth. Combine color with shape, line style or a label for events and
  lifecycle states. Visually distinguish evaluation overlays from tracker output.
- Keep tables and metric labels compact. State whether values describe the
  selected scan, the history through that scan, or the full run.
- Use native Streamlit controls, Plotly interactions and the shared light theme.
  Keep labels visible and prefer one small shared style rule over per-view CSS.
