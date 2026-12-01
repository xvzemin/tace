////////////////////////////////////////////////////////////////////////////////
// Authors: Zemin Xu
// License: MIT, see LICENSE.md
////////////////////////////////////////////////////////////////////////////////

// The bundled BaTiO3 example is loaded only when the reader opens the preview.
(() => {
  const root = document.getElementById("batio3-explorer");
  if (!root) return;
  const details = root.closest("details");
  const status = root.querySelector("[role=status]");
  const controls = root.querySelector(".explorer-controls");
  const slider = root.querySelector("input");
  const view = root.querySelector("select");
  const [chart, structure] = root.querySelectorAll("svg");
  const colors = {Ba: "#22876e", Ti: "#7664ae", O: "#db6541"};
  const forceScale = 0.35;

  function framesFromXYZ(text) {
    const lines = text.trim().split(/\r?\n/), frames = [];
    for (let i = 0; i < lines.length;) {
      const n = Number(lines[i++]), header = lines[i++];
      const fields = header.match(/\bProperties=(\S+)/)[1].split(":");
      const offsets = {};
      for (let j = 0, offset = 0; j < fields.length; j += 3) {
        offsets[fields[j]] = offset;
        offset += Number(fields[j + 2]);
      }
      const energy = Number(header.match(/\benergy=(\S+)/)[1]) / n;
      const atoms = Array.from({length: n}, () => {
        const row = lines[i++].trim().split(/\s+/);
        const xyz = key => row.slice(offsets[key], offsets[key] + 3).map(Number);
        return {symbol: row[offsets.species], pos: xyz("pos"), force: xyz("forces")};
      });
      frames.push({energy, atoms, max: Math.max(...atoms.map(a => Math.hypot(...a.force)))});
    }
    return frames;
  }

  function draw(parent, tag, attrs, value) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
    if (value !== undefined) el.textContent = value;
    parent.append(el);
    return el;
  }

  function label(parent, x, y, value, attrs = {}) {
    return draw(parent, "text", {x, y, fill: "currentColor", "font-size": 11,
      "text-anchor": "middle", ...attrs}, value);
  }

  function show(frames) {
    const lo = Math.min(...frames.map(f => f.energy)), hi = Math.max(...frames.map(f => f.energy));
    const top = Math.max(...frames.map(f => f.max));
    const x = e => 51 + 270 * (e - lo) / (hi - lo), y = f => 160 - 138 * f / top;
    draw(chart, "path", {d: "M47 16 V165 H325", stroke: "currentColor", fill: "none"});
    for (const t of [0, 0.5, 1]) {
      const e = lo + t * (hi - lo);
      label(chart, x(e), 179, e.toFixed(2));
      label(chart, 42, y(t * top) + 4, (t * top).toFixed(1), {"text-anchor": "end"});
    }
    label(chart, 185, 201, "Energy per atom (eV)");
    label(chart, 0, 0, "Max |F| (eV/Å)", {transform: "translate(14 92) rotate(-90)"});
    slider.max = frames.length - 1;
    const dots = frames.map((f, i) => {
      const dot = draw(chart, "circle", {cx: x(f.energy), cy: y(f.max), r: 4, fill: "#317ba8",
        opacity: 0.7, cursor: "pointer"});
      draw(dot, "title", {}, "Frame " + i);
      dot.onclick = () => { slider.value = i; select(); };
      return dot;
    });
    const project = ([x, y, z]) => {
      switch (view.value) {
        case "xy": return [x, y, z];
        case "xz": return [x, z, -y];
        case "yz": return [y, z, x];
        default: return [(x-y)/Math.SQRT2, (2*z-x-y)/Math.sqrt(6), (x+y+z)/Math.sqrt(3)];
      }
    };
    let prev = 0, cx, cy, scale;
    function fit() {
      const positions = frames.flatMap(f => f.atoms.flatMap(a => [
        project(a.pos), project(a.pos.map((v, k) => v + forceScale * a.force[k])),
      ]));
      const xs = positions.map(p => p[0]), ys = positions.map(p => p[1]);
      cx = (Math.min(...xs) + Math.max(...xs)) / 2;
      cy = (Math.min(...ys) + Math.max(...ys)) / 2;
      scale = Math.min(215 / (Math.max(...xs) - Math.min(...xs)), 155 / (Math.max(...ys) - Math.min(...ys)));
      select();
    }
    function select() {
      const i = Number(slider.value), f = frames[i];
      dots[prev].setAttribute("r", 4); dots[prev].setAttribute("fill", "#317ba8");
      dots[i].setAttribute("r", 6); dots[i].setAttribute("fill", "#d75327"); chart.append(dots[i]);
      prev = i;
      status.textContent = "Frame " + i + " · " + f.atoms.length +
        " atoms · " + f.energy.toFixed(4) + " eV/atom · max |F| " + f.max.toFixed(3) + " eV/Å";
      structure.replaceChildren();
      const sorted = f.atoms.map(a => ({...a, p: project(a.pos), v: project(a.force)}))
        .sort((a, b) => a.p[2] - b.p[2]);
      for (const {symbol, p, v, force} of sorted) {
        const px = 130 + (p[0] - cx) * scale, py = 90 - (p[1] - cy) * scale;
        const atom = draw(structure, "circle", {cx: px, cy: py, r: symbol === "O" ? 2.6 : 3.6, fill: colors[symbol]});
        draw(atom, "title", {}, symbol + " · " + Math.hypot(...force).toFixed(3) + " eV/Å");
        const dx = forceScale * scale * v[0], dy = -forceScale * scale * v[1], len = Math.hypot(dx, dy);
        if (len === 0) continue;
        const h = Math.min(3, 0.4 * len) / len, ex = px + dx, ey = py + dy;
        const line = `M${px} ${py} L${ex} ${ey}`;
        const tip = `M${ex-h*dx+h*dy/2} ${ey-h*dy-h*dx/2} L${ex} ${ey} l${-h*dx-h*dy/2} ${-h*dy+h*dx/2}`;
        draw(structure, "path", {d: line + " " + tip, stroke: "currentColor",
          fill: "none", "stroke-width": 1, "pointer-events": "none"});
      }
      Object.keys(colors).forEach((s, j) => {
        draw(structure, "circle", {cx: 66 + 59*j, cy: 194, r: 4, fill: colors[s]});
        label(structure, 74 + 59*j, 198, s, {"text-anchor": "start"});
      });
    }
    slider.oninput = select;
    view.onchange = fit;
    controls.hidden = false;
    fit();
  }

  let loading = false;
  async function open() {
    if (!details.open || loading) return;
    loading = true;
    status.textContent = "Loading the structures…";
    try {
      const response = await fetch(details.querySelector("a.download").href);
      if (!response.ok) throw Error();
      show(framesFromXYZ(await response.text()));
      details.removeEventListener("toggle", open);
    } catch {
      status.textContent = "Preview unavailable. Use the XYZ download above.";
      loading = false;
    }
  }
  details.addEventListener("toggle", open);
  open();
})();
