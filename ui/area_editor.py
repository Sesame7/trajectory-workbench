"""Edit a copy of the current site. Only a validated Apply changes the workbench."""

from importlib.resources import files

import streamlit as st
from shapely.geometry import Polygon
from streamlit.components.v2 import component

from data.coverage import polygon_from_rings

_editor = component(
    "area_editor",
    html="""
    <section>
      <div class="tools">
        <button id="outline">New boundary</button>
        <button id="hole">+ Obstacle</button>
        <button id="finish" hidden>Finish</button>
        <button id="cancel" hidden>Cancel drawing</button>
        <button id="undo">Undo</button>
        <button id="out" aria-label="Zoom out" title="Zoom out">−</button>
        <button id="in" aria-label="Zoom in" title="Zoom in">+</button>
        <button id="fit">Fit</button>
        <label><input type="checkbox" id="snap" checked><span id="step"></span></label>
      </div>
      <p id="hint" aria-live="polite"></p>
      <svg role="img" aria-label="Edit the polygon and its obstacles in Cartesian metres"></svg>
      <div class="readout"><span id="info"></span><span id="xy"></span></div>
      <div class="tools">
        <button id="remove">Delete vertex</button>
        <button id="delete">Delete obstacle</button>
        <button id="apply">Apply area</button>
      </div>
    </section>
    """,
    css="""
    section {font:14px var(--st-font, sans-serif);color:#263746}
    .tools, .readout {display:flex;align-items:center;gap:6px;flex-wrap:wrap}
    label {display:flex;align-items:center;gap:4px;margin-left:auto;cursor:pointer}
    input {accent-color:#2f6b9a}
    button {font:inherit;color:inherit;background:white;border:1px solid #ccd6de;
            border-radius:7px;padding:7px 11px;cursor:pointer}
    button:hover:not(:disabled) {border-color:#2f6b9a;color:#245477;background:#eff6fc}
    button:disabled {opacity:0.55;cursor:default}
    #apply,#finish {background:#2f6b9a;color:white;border-color:#2f6b9a}
    #apply {margin-left:auto}
    #delete {color:#a63e1b}
    p,.readout,label {font-size:13px;color:#455868}
    p {margin:10px 0}
    svg {display:block;width:100%;height:clamp(260px,calc(100vh - 360px),560px);border-radius:7px;
         background:#f6f9fc;box-shadow:inset 0 0 0 1px #dce4ed;touch-action:none;
         user-select:none;cursor:crosshair;overflow:hidden}
    svg:not(.drawing) polygon[data-hole],svg:not(.drawing) circle {cursor:move}
    .readout {justify-content:space-between;margin:8px 0 14px;font-variant-numeric:tabular-nums}
    """,
    js=files("ui").joinpath("area_editor.js").read_text(encoding="utf-8"),
)


@st.dialog("Edit area", width="large")
def edit_area(area: Polygon) -> None:
    rings = [list(ring.coords)[:-1] for ring in (area.exterior, *area.interiors)]
    edit = _editor(key="site_editor", data=rings, on_apply_change=lambda: None)
    if edit.apply is not None:
        try:
            edited = polygon_from_rings(edit.apply)
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.session_state["edited_area"] = edited.wkt
            st.rerun()
    st.caption("Apply opens a custom Polygon (WKT). Close to discard the draft.")
