// Keep pointer edits local. Only Apply submits open rings to the Python validator.
export default function ({ parentElement, data, setTriggerValue }) {
  const host = parentElement.querySelector("section");
  const svg = host.querySelector("svg");
  const byId = id => host.querySelector("#" + id);
  const state = host.drawing ??= {
    rings: structuredClone(data), undo: [], draft: null, selected: null, view: null
  };
  let drag = null;
  const blue = "#2f6b9a", amber = "#b45309", green = "#087766";
  const screen = ([x, y]) => {
    const { cx, cy, scale } = state.view;
    return [svg.clientWidth / 2 + (x - cx) * scale, svg.clientHeight / 2 - (y - cy) * scale];
  };
  const position = event => {
    const rect = svg.getBoundingClientRect();
    const { cx, cy, scale, snap } = state.view;
    const point = [cx + (event.clientX - rect.left - rect.width / 2) / scale,
                   cy - (event.clientY - rect.top - rect.height / 2) / scale];
    const step = byId("snap").checked ? snap : snap / 100;
    return point.map(v => Number((Math.round(v / step) * step).toFixed(10)));
  };

  function setView(cx, cy, scale) {
    if (!(scale > 0 && Number.isFinite(scale))) return;
    const snap = 10 ** Math.floor(Math.log10(8 / scale));
    if (!(snap > 0 && Number.isFinite(snap))) return;
    state.view = { cx, cy, scale, snap };
    byId("step").textContent = "Snap " + snap + " m";
    render();
  }

  function fit() {
    let left = Infinity, right = -Infinity, bottom = Infinity, top = -Infinity;
    for (const ring of [...state.rings, state.draft?.points ?? []]) {
      for (const [x, y] of ring) {
        left = Math.min(left, x);
        right = Math.max(right, x);
        bottom = Math.min(bottom, y);
        top = Math.max(top, y);
      }
    }
    const scale = Math.min((svg.clientWidth - 100) / (right - left),
                           (svg.clientHeight - 64) / (top - bottom));
    setView((left + right) / 2, (bottom + top) / 2, scale);
  }

  function mark(tag, attributes, text) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attributes)) el.setAttribute(key, value);
    if (text != null) el.textContent = text;
    svg.append(el);
  }

  function grid() {
    const { cx, cy, scale, snap } = state.view;
    const gap = [10, 20, 50, 100].find(n => n * snap * scale >= 52) * snap;
    if (!Number.isFinite(gap) || gap <= 0) return;
    const w = svg.clientWidth, h = svg.clientHeight;
    for (const axis of [0, 1]) {
      const centre = axis ? cy : cx, span = (axis ? h : w) / scale;
      const start = Math.ceil((centre - span / 2) / gap);
      for (let i = 0; i <= Math.ceil(span / gap); i++) {
        const value = (start + i) * gap;
        const p = screen([value, value])[axis];
        if (p < 14 || p > (axis ? h - 25 : w - 18)) continue;
        mark("path", {d: axis ? "M0 " + p + " H" + w : "M" + p + " 0 V" + h, stroke: "#dae3ed"});
        mark("text", {x: axis ? 5 : p, y: axis ? p - 3 : h - 6, fill: "#5b6d7b",
          "font-size": 11, "text-anchor": axis ? "start" : "middle"}, Number(value.toFixed(9)));
      }
    }
  }

  function render() {
    const { rings, selected, draft, undo } = state;
    svg.replaceChildren();
    svg.classList.toggle("drawing", Boolean(draft));
    grid();
    const points = ring => ring.map(p => screen(p).join(",")).join(" ");
    rings.forEach((ring, i) => {
      const active = selected?.[0] === i;
      const color = i ? amber : blue;
      mark("polygon", {points: points(ring), fill: i ? "#ffe5c6" : "#2f6b9a1c",
        ...(i ? {"data-hole": i} : {}),
        stroke: color, "stroke-width": active ? 2.5 : 1.6});
      ring.forEach((point, j) => {
        const [cx, cy] = screen(point);
        mark("circle", {cx, cy, r: active && selected[1] === j ? 6 : 4,
          fill: active && selected[1] === j ? color : "white", stroke: color, "stroke-width": 2});
      });
    });
    if (draft) {
      mark("polyline", {points: points(draft.points), stroke: green, "stroke-width": 2, fill: "none"});
      draft.points.forEach((p, i) => {
        const [cx, cy] = screen(p);
        mark("circle", {cx, cy, r: i ? 4 : 6, stroke: green, "stroke-width": 2, fill: "white"});
      });
    }
    byId("hint").textContent = draft
      ? "Click corners, then the first point or Finish." + (draft.hole ? "" : " A new boundary replaces all rings.")
      : "Drag vertices or obstacles to move them. Click an edge to add a vertex. Drag the grid to pan.";
    byId("info").textContent = draft ? draft.points.length + " vertices"
      : "Boundary · " + (rings.length - 1) + (rings.length === 2 ? " obstacle" : " obstacles");
    for (const id of ["outline", "hole"]) byId(id).hidden = Boolean(draft);
    for (const id of ["finish", "cancel"]) byId(id).hidden = !draft;
    byId("finish").disabled = !draft || draft.points.length < 3;
    byId("remove").hidden = selected?.[1] == null || Boolean(draft);
    byId("remove").disabled = !selected || rings[selected[0]].length <= 3;
    byId("delete").hidden = !selected?.[0] || Boolean(draft);
    byId("undo").disabled = draft ? !draft.points.length : !undo.length;
    byId("apply").disabled = Boolean(draft);
  }

  function save() {
    state.undo.push(structuredClone(state.rings));
    if (state.undo.length > 30) state.undo.shift();
  }
  function finish() {
    const draft = state.draft;
    if (!draft || draft.points.length < 3) return;
    save();
    if (draft.hole) state.rings.push(draft.points);
    else state.rings = [draft.points];
    state.selected = [state.rings.length - 1, 0];
    state.draft = null;
    render();
  }
  for (const id of ["outline", "hole"]) byId(id).onclick = () => {
    state.draft = { hole: id === "hole", points: [] };
    state.selected = null;
    render();
  };
  byId("cancel").onclick = () => { state.draft = null; render(); };
  byId("finish").onclick = finish;
  byId("fit").onclick = fit;
  for (const [id, factor] of [["in", 2], ["out", 0.5]]) byId(id).onclick = () => {
    const { cx, cy, scale } = state.view;
    setView(cx, cy, scale * factor);
  };
  byId("undo").onclick = () => {
    if (state.draft) state.draft.points.pop();
    else state.rings = state.undo.pop();
    state.selected = null;
    render();
  };
  byId("remove").onclick = () => {
    save();
    state.rings[state.selected[0]].splice(state.selected[1], 1);
    state.selected = null;
    render();
  };
  byId("delete").onclick = () => {
    save();
    state.rings.splice(state.selected[0], 1);
    state.selected = null;
    render();
  };
  byId("apply").onclick = () => setTriggerValue("apply", state.rings);

  function hitTest([x, y], tolerance) {
    let edge = null;
    for (const [i, ring] of state.rings.entries()) {
      for (const [j, p] of ring.entries()) {
        const [a, b] = screen(p);
        if (Math.hypot(x - a, y - b) < tolerance) return { vertex: [i, j] };
        const [u, v] = screen(ring[(j + 1) % ring.length]);
        const dx = u - a, dy = v - b;
        const t = ((x - a) * dx + (y - b) * dy) / (dx * dx + dy * dy);
        if (t > 0 && t < 1 && Math.hypot(x - a - t * dx, y - b - t * dy) < 5) edge = [i, j + 1];
      }
    }
    return { edge };
  }

  svg.onpointerdown = e => {
    if (!e.isPrimary || e.button !== 0) return;
    const p = position(e), rect = svg.getBoundingClientRect();
    const x = e.clientX - rect.left, y = e.clientY - rect.top;
    const tolerance = e.pointerType === "touch" ? 14 : 9;
    if (state.draft) {
      const points = state.draft.points;
      if (points.length >= 3) {
        const [a, b] = screen(points[0]);
        if (Math.hypot(x - a, y - b) < tolerance) return finish();
      }
      if (!points.length || points.at(-1).some((v, i) => v !== p[i])) points.push(p);
    } else {
      const { vertex, edge } = hitTest([x,y], tolerance);
      const hole = Number(e.target.dataset.hole);
      state.selected = vertex ?? edge ?? (hole ? [hole, null] : null);
      if (edge) {
        save();
        state.rings[edge[0]].splice(edge[1], 0, p);
      }
      svg.setPointerCapture(e.pointerId);
      drag = { x:e.clientX, y:e.clientY, view:{...state.view}, saved:Boolean(edge),
               point:p, ring:state.rings[hole] };
    }
    render();
  };
  svg.onpointermove = e => {
    if (!e.isPrimary) return;
    const p = position(e);
    byId("xy").textContent = "X " + p[0] + " m   ·   Y " + p[1] + " m";
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (!drag.saved && Math.hypot(dx,dy) < 2) return;
    if (state.selected) {
      if (!drag.saved) save();
      drag.saved = true;
      const [i, j] = state.selected;
      if (j == null) {
        const tx = p[0] - drag.point[0], ty = p[1] - drag.point[1];
        state.rings[i] = drag.ring.map(([x, y]) => [x + tx, y + ty]);
      } else state.rings[i][j] = p;
    } else {
      state.view.cx = drag.view.cx - dx / drag.view.scale;
      state.view.cy = drag.view.cy + dy / drag.view.scale;
    }
    render();
  };
  svg.onlostpointercapture = () => { drag = null; };
  // A zoom can change the dialog's scrollbar and trigger another resize.
  // Only the initial layout and an explicit Fit should reset the viewport.
  const observer = new ResizeObserver(() => state.view ? render() : fit());
  observer.observe(svg);
  return () => observer.disconnect();
}
