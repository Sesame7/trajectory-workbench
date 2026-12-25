# Interface conventions

Use a compact, data-first workbench for Cartesian XY in metres.

- Keep **Trajectory**, **Tracking** and **Coverage** visible together. Each
  workspace offers compatible examples and import formats. Keep Run and Reset
  near the top. Put simulation settings in a disclosure.
- Only ask for choices that affect the current analysis. Suggest a method when
  the source changes. Explain units and significant behavior next to the control.
- Label the input preview and completed results. Changing data, analysis or
  model parameters clears results, downloads and playback. Changing a display
  layer, checking a turn radius or adjusting a prediction horizon reuses the
  run. Switching between plans updates the map, metrics and route download
  together. Reset playback only when the underlying timeline changes.
- Keep the equal-scale XY plot primary. Use muted measurements, blue results,
  dashed predictions and dark reference truth. Pair color with symbols, line
  styles or labels for events and states. Keep truth separate from tracker output.
- Playback follows timestamps. Step to original samples and interpolate only
  explicitly modeled motion. Distinguish current-scan values from full-run
  metrics. Keep downloads independent of the cursor.
- Edit a copy of a coverage area. Keep pointer interactions local to the
  editor and validate on Apply. Use the same polygon and route formats for
  drawn and imported sites. Show cumulative work during plan playback and
  full-run footprints on recorded comparison maps.
- Use Metrics for key quantities, Events for relevant transitions or flags,
  Data for tables and downloads, and Diagnostics for deeper comparisons.
- Prefer native Streamlit controls and Plotly interactions. Keep shared layout
  adjustments in the app shell and colors in the light theme.
