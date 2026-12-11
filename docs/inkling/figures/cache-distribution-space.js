/* Full-vector agreement measurements, grouped by visit. No projection of cache vectors. */
(() => {
  'use strict';
  const data = window.CACHE_SPACE;
  const root = document.getElementById('cache-space');
  if (!data || !root) return;
  const css = document.createElement('style');
  css.textContent = `
    #cache-space{margin:28px 0;color:#292b27}
    #cache-space .space-top{display:flex;align-items:center;justify-content:space-between;gap:14px;flex-wrap:wrap}
    #cache-space h3{font-size:23px;letter-spacing:-.025em;margin:0}
    #cache-space .space-buttons{display:flex;gap:5px}
    #cache-space button{font:inherit;font-size:14px;padding:6px 15px;border:1px solid #c5c3bb;border-radius:3px;color:inherit;background:transparent;cursor:pointer}
    #cache-space button[aria-pressed=true]{background:#e9eee6;border-color:#6e826d;color:#2f563c}
    #cache-space button:focus-visible,#cache-space canvas:focus-visible{outline:2px solid #50785a;outline-offset:3px}
    #cache-space .space-lead,#cache-space .space-help,#cache-space .space-note{font-size:14px;color:#68685f;line-height:1.6;margin:8px 0}
    #cache-space canvas{display:block;width:100%;height:620px;touch-action:none;cursor:grab}
    #cache-space canvas:active{cursor:grabbing}
    #cache-space .space-detail{font-size:15px;min-height:64px;padding:12px 0;border-top:1px solid #d8d6ce;line-height:1.65;font-variant-numeric:tabular-nums}
    #cache-space .space-detail strong{font-weight:600}
    #cache-space .space-legend{display:flex;gap:22px;flex-wrap:wrap;font-size:13px;color:#62645d;align-items:center}
    #cache-space .space-dot{display:inline-block;border-radius:50%;width:9px;height:9px;background:#9b675b;margin-right:6px}
    #cache-space .space-native{display:inline-block;transform:rotate(45deg);width:7px;height:7px;background:#427553;margin-right:8px}
    @media(max-width:540px){#cache-space canvas{height:560px}#cache-space h3{font-size:21px}#cache-space .space-help{font-size:12px}}
  `;
  document.head.append(css);
  const el = (tag, className, text) => {
    const node = document.createElement(tag);
    node.className = className || '';
    if (text) node.textContent = text;
    return node;
  };
  const top = el('div', 'space-top');
  top.append(el('h3', '', 'Where the mapped cache lands'));
  const buttons = el('div', 'space-buttons');
  const choices = {};
  for (const [key, label] of [['values', 'Values'], ['keys', 'Keys']]) {
    const button = el('button', '', label);
    button.type = 'button';
    button.onclick = () => choose(key);
    choices[key] = button;
    buttons.append(button);
  }
  top.append(buttons);
  const canvas = el('canvas');
  canvas.tabIndex = 0;
  canvas.setAttribute('role', 'img');
  canvas.setAttribute('aria-label', 'Rotatable cache agreement distribution. Arrow keys rotate. Bracket keys inspect previous or next occupied bin.');
  const context = canvas.getContext('2d');
  const detail = el('div', 'space-detail');
  detail.setAttribute('aria-live', 'polite');
  const legend = el('div', 'space-legend');
  const populationLabel = el('span');
  populationLabel.append(el('i', 'space-dot'), document.createTextNode('Mapped tokens · larger dots contain more tokens'));
  const nativeLabel = el('span');
  nativeLabel.append(el('i', 'space-native'), document.createTextNode('Exact native match'));
  legend.append(populationLabel, nativeLabel);
  root.append(top, el('p', 'space-lead', 'Each horizontal slice is one global visit. The green diamond marks perfect agreement with the native cache. Drag to rotate and click a dot to inspect its population.'), canvas, legend, detail,
    el('p', 'space-help', 'Arrow keys rotate · [ and ] step through occupied bins · double-click resets the view'),
    el('p', 'space-note', 'Horizontal axes use all 1,024 coordinates. Forward agreement is r × cos(angle); sideways error is r × sin(angle), where r is mapped length ÷ native length. Nearby dots have similar mapping errors; they can represent very different cache vectors.'));

  let state = 'values';
  let yaw = 0.55;
  let pitch = 0.5;
  let points = [];
  let selected = 0;
  let totals = [];
  let drawn = [];
  let drag = null;
  let frame = null;
  const allBins = [...data.values.flat(), ...data.keys.flat()];
  const xmin = Math.min(-0.2, ...allBins.map(bin => bin[0] * data.step));
  const xmax = Math.max(1.05, ...allBins.map(bin => (bin[0] + 1) * data.step));
  const ymax = Math.max(1.15, ...allBins.map(bin => (bin[1] + 1) * data.step));

  function choose(key) {
    state = key;
    for (const [name, button] of Object.entries(choices)) button.setAttribute('aria-pressed', String(name === key));
    totals = data[key].map(bins => bins.reduce((sum, bin) => sum + bin[2], 0));
    points = data[key].flatMap((bins, visitIndex) => bins.map(([ix, iy, count]) => ({ix, iy, count, visitIndex,
      x: (ix + 0.5) * data.step, y: (iy + 0.5) * data.step})));
    const defaultVisit = Math.max(0, data.visits.indexOf(30));
    selected = points.reduce((best, point, index) => point.visitIndex === defaultVisit &&
      (points[best].visitIndex !== defaultVisit || point.count > points[best].count) ? index : best, 0);
    updateDetail();
    schedule();
  }

  function updateDetail() {
    const point = points[selected];
    if (!point) return;
    const range = index => (index * data.step).toFixed(3) + ' to <' + ((index + 1) * data.step).toFixed(3);
    detail.replaceChildren(el('strong', '', 'Visit ' + data.visits[point.visitIndex] + ' · ' + point.count.toLocaleString() + ' tokens · ' +
      (100 * point.count / totals[point.visitIndex]).toFixed(2) + '% of this visit'), el('br'),
      document.createTextNode('Forward agreement ' + range(point.ix) + ' · sideways error ' + range(point.iy)));
  }

  function schedule() {
    if (frame !== null) return;
    frame = requestAnimationFrame(() => { frame = null; draw(); });
  }

  function draw() {
    const box = canvas.getBoundingClientRect();
    const width = box.width;
    const height = box.height;
    if (!width) return;
    const density = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(width * density);
    canvas.height = Math.round(height * density);
    context.setTransform(density, 0, 0, density, 0, 0);
    context.clearRect(0, 0, width, height);
    const scale = Math.min((width - 100) / 2.3, (height - 130) / 2.9);
    const project = (x, y, visitIndex) => {
      const a = (x - (xmin + xmax) / 2) / (xmax - xmin) * 1.5;
      const b = (y - ymax / 2) / ymax * 1.5;
      const z = (visitIndex / Math.max(1, data.visits.length - 1) - 0.5) * 1.9;
      const across = a * Math.cos(yaw) - b * Math.sin(yaw);
      const depth = a * Math.sin(yaw) + b * Math.cos(yaw);
      return {x: width / 2 + across * scale, y: height / 2 - (z * Math.cos(pitch) - depth * Math.sin(pitch)) * scale,
        depth: depth * Math.cos(pitch) + z * Math.sin(pitch)};
    };
    const line = (a, b, color, lineWidth = 1) => {
      context.strokeStyle = color;
      context.lineWidth = lineWidth;
      context.beginPath(); context.moveTo(a.x, a.y); context.lineTo(b.x, b.y); context.stroke();
    };
    const label = (p, text, dx = 0, dy = 0, align = 'center', color = '#65675e') => {
      context.fillStyle = color; context.textAlign = align;
      context.fillText(text, p.x + dx, p.y + dy);
    };
    context.font = '12px Livvic, system-ui, sans-serif';
    // Label the exposed edges of the stack as the camera rotates.
    const corners = [[xmin, 0], [xmax, 0], [xmax, ymax], [xmin, ymax]];
    const left = corners.reduce((best, xy) =>
      project(...xy, 0).x < project(...best, 0).x ? xy : best);
    const frontY = Math.cos(yaw) > 0 ? ymax : 0;
    const frontX = Math.sin(yaw) > 0 ? xmax : xmin;
    for (let i = 0; i < data.visits.length; i++) {
      const outline = corners.map(([x, y]) => project(x, y, i));
      for (let j = 0; j < 4; j++) line(outline[j], outline[(j + 1) % 4], '#e5e3dc');
      label(project(...left, i), String(data.visits[i]), -8, 4, 'right');
    }
    label(project(...left, data.visits.length - 1), 'Visit', -5, -16, 'right');
    line(project(...left, 0), project(...left, data.visits.length - 1), '#b1b5a9');
    line(project(xmin, frontY, 0), project(xmax, frontY, 0), '#8d9386');
    line(project(frontX, 0, 0), project(frontX, ymax, 0), '#8d9386');
    function axisLabels(low, high, text, ticks, at) {
      const center = project((xmin + xmax) / 2, ymax / 2, 0);
      const middle = at((low + high) / 2);
      const right = middle.x >= center.x;
      const sign = right ? 1 : -1;
      for (const tick of ticks) label(at(tick), tick.toFixed(1), sign * 14, 10, right ? 'left' : 'right');
      label(middle, text, sign * 10, 37);
    }
    axisLabels(xmin, xmax, 'Forward agreement', [0, 0.5, 1], t => project(t, frontY, 0));
    axisLabels(0, ymax, 'Sideways error', [0, 0.5, 1], t => project(frontX, t, 0));
    drawn = points.map((point, index) => ({...project(point.x, point.y, point.visitIndex), index,
      radius: 1.3 + Math.sqrt(point.count) * 0.32, alpha: Math.min(0.85, 0.20 + Math.log1p(point.count) * 0.1)}));
    for (const point of [...drawn].sort((a, b) => a.depth - b.depth)) {
      context.fillStyle = state === 'values' ? 'rgba(153,91,72,' + point.alpha + ')' : 'rgba(40,115,109,' + point.alpha + ')';
      context.beginPath(); context.arc(point.x, point.y, point.radius, 0, 2 * Math.PI); context.fill();
    }
    // Keep the native reference visible through the population cloud.
    context.setLineDash([2, 5]);
    line(project(1, 0, 0), project(1, 0, data.visits.length - 1), '#7a9a78');
    context.setLineDash([]);
    for (let i = 0; i < data.visits.length; i++) {
      const ideal = project(1, 0, i);
      context.fillStyle = '#427553';
      context.beginPath(); context.moveTo(ideal.x, ideal.y - 4); context.lineTo(ideal.x + 4, ideal.y);
      context.lineTo(ideal.x, ideal.y + 4); context.lineTo(ideal.x - 4, ideal.y); context.closePath(); context.fill();
    }
    const highlight = drawn[selected];
    if (highlight) {
      context.strokeStyle = '#242c23'; context.lineWidth = 1.7;
      context.beginPath(); context.arc(highlight.x, highlight.y, highlight.radius + 3, 0, 2 * Math.PI); context.stroke();
      context.strokeStyle = '#fff'; context.lineWidth = 1;
      context.beginPath(); context.arc(highlight.x, highlight.y, highlight.radius + 1.5, 0, 2 * Math.PI); context.stroke();
    }
    root.querySelector('.space-dot').style.background = state === 'values' ? '#995b48' : '#28736d';
  }

  canvas.onpointerdown = event => {
    canvas.setPointerCapture(event.pointerId);
    drag = {x: event.clientX, y: event.clientY, travel: 0};
  };
  canvas.onpointermove = event => {
    if (!drag) return;
    const dx = event.clientX - drag.x;
    const dy = event.clientY - drag.y;
    drag.travel += Math.hypot(dx, dy);
    yaw += dx * 0.008;
    pitch = Math.max(-1.25, Math.min(1.25, pitch + dy * 0.006));
    drag.x = event.clientX; drag.y = event.clientY;
    schedule();
  };
  canvas.onpointerup = event => {
    if (drag && drag.travel < 5) {
      const bounds = canvas.getBoundingClientRect();
      let best = Infinity;
      for (const point of drawn) {
        const distance = Math.hypot(point.x - (event.clientX - bounds.left), point.y - (event.clientY - bounds.top));
        if (distance < Math.max(10, point.radius + 4) && distance < best) { selected = point.index; best = distance; }
      }
      updateDetail(); schedule();
    }
    drag = null;
  };
  canvas.onpointercancel = () => { drag = null; };
  canvas.ondblclick = () => { yaw = 0.55; pitch = 0.5; schedule(); };
  canvas.onkeydown = event => {
    if (event.key === '[' || event.key === ']') {
      event.preventDefault();
      selected = (selected + (event.key === ']' ? 1 : -1) + points.length) % points.length;
      updateDetail(); schedule(); return;
    }
    if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(event.key)) return;
    event.preventDefault();
    if (event.key === 'ArrowLeft') yaw -= 0.1;
    if (event.key === 'ArrowRight') yaw += 0.1;
    if (event.key === 'ArrowUp') pitch = Math.max(-1.25, pitch - 0.1);
    if (event.key === 'ArrowDown') pitch = Math.min(1.25, pitch + 0.1);
    schedule();
  };
  new ResizeObserver(schedule).observe(canvas);
  choose('values');
})();
