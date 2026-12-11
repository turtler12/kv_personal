/* Inspect native and mapped coordinates in the Small model's cache basis. */
(() => {
  const HEADS = 8;
  const WIDTH = 128;
  const SIZE = HEADS * WIDTH;
  const colors = {negative: [83, 113, 165], zero: [247, 245, 239], positive: [181, 84, 69]};
  let state = 'cached_v';

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function hasCoordinates(data) {
    return data && Array.isArray(data.small) && Array.isArray(data.mapped)
      && data.small.length === SIZE && data.mapped.length === SIZE
      && data.small.every(Number.isFinite) && data.mapped.every(Number.isFinite);
  }

  function number(value) {
    return Math.abs(value) >= 1000 || (value !== 0 && Math.abs(value) < 0.001)
      ? value.toExponential(3) : value.toFixed(4);
  }

  function color(value, limit) {
    const amount = Math.min(1, Math.abs(value) / limit);
    const end = value < 0 ? colors.negative : colors.positive;
    return 'rgb(' + end.map((value, index) => Math.round(colors.zero[index] + (value - colors.zero[index]) * amount)).join(',') + ')';
  }

  function profile(container, result) {
    if (!Array.isArray(result.profile) || !result.profile.length) return;
    const rows = result.profile.filter(row => [row.visit, row.key_angle, row.value_angle].every(Number.isFinite));
    if (!rows.length) return;
    const figure = element('figure', 'dimension-profile');
    figure.append(element('h3', '', 'Direction through the model'));
    const max = Math.max(10, Math.ceil(Math.max(...rows.flatMap(row => [row.key_angle, row.value_angle])) / 10) * 10);
    const start = rows[0].visit;
    const span = rows[rows.length - 1].visit - start || 1;
    const x = visit => 44 + (visit - start) / span * 650;
    const y = angle => 130 - angle / max * 100;
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('viewBox', '0 0 720 160');
    svg.setAttribute('role', 'img');
    svg.setAttribute('aria-label', rows.map(row => 'Visit ' + row.visit + ', values ' + row.value_angle.toFixed(1) + ' degrees, keys ' + row.key_angle.toFixed(1) + ' degrees').join('. '));
    let markup = '';
    for (const angle of [0, max / 2, max]) {
      markup += '<path d="M44 ' + y(angle) + 'H694" stroke="#dfddd5"/><text x="34" y="' + (y(angle) + 4) + '" text-anchor="end">' + angle + '°</text>';
    }
    for (const [field, stroke, dash] of [['value_angle', '#92504d', ''], ['key_angle', '#52765e', '5 4']]) {
      markup += '<polyline points="' + rows.map(row => x(row.visit) + ',' + y(row[field])).join(' ') + '" fill="none" stroke="' + stroke + '" stroke-width="2" stroke-dasharray="' + dash + '"/>';
      for (const row of rows) markup += '<circle cx="' + x(row.visit) + '" cy="' + y(row[field]) + '" r="' + (row.visit === result.visit ? 4.5 : 2.5) + '" fill="' + stroke + '"><title>Visit ' + row.visit + ' · ' + (field === 'value_angle' ? 'values' : 'keys') + ' ' + row[field].toFixed(1) + '°</title></circle>';
    }
    for (const row of rows) markup += '<text x="' + x(row.visit) + '" y="151" text-anchor="middle">' + row.visit + '</text>';
    svg.innerHTML = markup;
    figure.append(svg, element('figcaption', '', 'Solid rose = values · dashed green = keys. Angle to native Small across all 1,024 coordinates. Horizontal axis shows Small visit.'));
    container.append(figure);
  }

  window.showDimensions = result => {
    const container = document.getElementById('dimensions');
    if (window.dimensionResize) window.dimensionResize.disconnect();
    container.replaceChildren();
    const heading = element('div', 'dimension-heading');
    heading.append(element('h2', '', 'Inside the vector'));
    const choices = element('div', 'dimension-choices');
    choices.setAttribute('aria-label', 'Cache state');
    for (const [key, name] of [['cached_v', 'Values'], ['cached_k', 'Keys']]) {
      const button = element('button', '', name);
      button.type = 'button';
      button.setAttribute('aria-pressed', String(state === key));
      button.onclick = () => { state = key; window.showDimensions(result); };
      choices.append(button);
    }
    heading.append(choices);
    container.append(heading);
    const data = result.states[state];
    if (!hasCoordinates(data)) {
      container.append(element('p', 'dimension-unavailable', 'Individual ' + (state === 'cached_v' ? 'value' : 'key') + ' coordinates are unavailable for this occurrence. Choose a context marked “1,024D” to inspect saved coordinates, or run your own sentence.'));
      profile(container, result);
      return;
    }

    const native = data.small;
    const mapped = data.mapped;
    const error = mapped.map((value, index) => value - native[index]);
    const energy = Array.from({length: HEADS}, (_, head) => error.slice(head * WIDTH, (head + 1) * WIDTH).reduce((sum, value) => sum + value * value, 0));
    const total = energy.reduce((sum, value) => sum + value, 0);
    const biggestHead = energy.indexOf(Math.max(...energy));
    let selected = error.reduce((best, value, index) => Math.abs(value) > Math.abs(error[best]) ? index : best, 0);
    const mini = Array.isArray(data.mini) && data.mini.length === SIZE && data.mini.every(Number.isFinite) ? data.mini : [];
    const magnitudes = [...mini, ...native, ...mapped, ...error].map(Math.abs).sort((a, b) => a - b);
    const limit = magnitudes[Math.floor((magnitudes.length - 1) * 0.99)] || magnitudes[magnitudes.length - 1] || 1;
    const clipped = magnitudes.filter(value => value > limit).length;
    container.append(element('p', 'dimension-intro', 'All 1,024 coordinates · 8 attention heads × 128 dimensions. Matching cells refer to the same coordinate in Small.'));
    const takeaway = total > 0
      ? 'Head ' + (biggestHead + 1) + ' contributes ' + (100 * energy[biggestHead] / total).toFixed(1) + '% of the squared mapping error.'
      : 'The mapped and native coordinates match exactly.';
    container.append(element('p', 'dimension-takeaway', takeaway));
    if (mini.length) container.append(element('p', 'dimension-caption', 'Mini’s input uses its own learned basis. The native Small, mapped Small, and difference panels share Small’s coordinate basis.'));
    const plots = [];
    const readout = element('div', 'dimension-readout');
    readout.setAttribute('aria-live', 'polite');
    readout.setAttribute('aria-atomic', 'true');

    function draw() {
      for (const plot of plots) {
        const canvas = plot.canvas;
        const bounds = canvas.getBoundingClientRect();
        const width = Math.max(250, bounds.width);
        const height = 160;
        const ratio = window.devicePixelRatio || 1;
        canvas.width = Math.round(width * ratio);
        canvas.height = height * ratio;
        const context = canvas.getContext('2d');
        context.scale(ratio, ratio);
        context.font = '11px system-ui';
        context.fillStyle = '#65635f';
        context.textAlign = 'right';
        const left = 26;
        const plotWidth = width - left - 2;
        const cellWidth = plotWidth / WIDTH;
        for (let head = 0; head < HEADS; head++) {
          context.fillStyle = '#65635f';
          context.fillText(String(head + 1), 18, head * 17 + 12);
          for (let dimension = 0; dimension < WIDTH; dimension++) {
            context.fillStyle = color(plot.values[head * WIDTH + dimension], limit);
            context.fillRect(left + dimension * cellWidth, head * 17, cellWidth + 0.2, 15);
          }
        }
        for (const dimension of [1, 32, 64, 96, 128]) {
          context.fillStyle = '#65635f';
          context.textAlign = dimension === 1 ? 'left' : dimension === 128 ? 'right' : 'center';
          context.fillText(String(dimension), left + (dimension - 1) * cellWidth, 152);
        }
        const head = Math.floor(selected / WIDTH);
        const dimension = selected % WIDTH;
        context.strokeStyle = '#242724';
        context.lineWidth = 1.5;
        context.strokeRect(left + dimension * cellWidth - 1, head * 17 - 1, cellWidth + 2, 17);
        canvas.setAttribute('aria-label', plot.label + '. Head ' + (head + 1) + ', dimension ' + (dimension + 1) + ', ' + number(plot.values[selected]) + '. Use arrow keys to inspect coordinates.');
      }
      const head = Math.floor(selected / WIDTH);
      readout.replaceChildren(element('strong', '', 'Head ' + (head + 1) + ' · dimension ' + (selected % WIDTH + 1)), element('span', '', (mini.length ? 'Mini ' + number(mini[selected]) + '   ·   ' : '') + 'Native ' + number(native[selected]) + '   ·   Mapped ' + number(mapped[selected]) + '   ·   Difference ' + (error[selected] > 0 ? '+' : '') + number(error[selected])));
    }

    const panels = [['Native Small', native], ['Mapped Small', mapped], ['Difference · mapped − native', error]];
    if (mini.length) panels.unshift(['Native Mini · input basis', mini]);
    for (const [label, values] of panels) {
      const figure = element('figure', 'dimension-matrix');
      figure.append(element('figcaption', '', label));
      const canvas = element('canvas');
      canvas.tabIndex = 0;
      canvas.setAttribute('role', 'img');
      const point = event => {
        const bounds = canvas.getBoundingClientRect();
        const column = Math.max(0, Math.min(WIDTH - 1, Math.floor((event.clientX - bounds.left - 26) / (bounds.width - 28) * WIDTH)));
        const head = Math.max(0, Math.min(HEADS - 1, Math.floor((event.clientY - bounds.top) / 17)));
        selected = head * WIDTH + column;
        draw();
      };
      canvas.onpointermove = point;
      canvas.onpointerdown = point;
      canvas.onkeydown = event => {
        const steps = {ArrowLeft: -1, ArrowRight: 1, ArrowUp: -WIDTH, ArrowDown: WIDTH};
        if (!(event.key in steps)) return;
        event.preventDefault();
        selected = Math.max(0, Math.min(SIZE - 1, selected + steps[event.key]));
        draw();
      };
      figure.append(canvas);
      plots.push({canvas, values, label});
      container.append(figure);
    }
    const legend = element('div', 'dimension-legend');
    legend.append(element('span', '', '−' + number(limit)), element('span', 'dimension-gradient'), element('span', '', '+' + number(limit)));
    container.append(legend, element('p', 'dimension-caption', 'Blue is negative · cream is zero · red is positive. One shared scale across all panels. ' + (clipped ? 'Colors saturate at the 99th percentile. ' : '') + 'Hover, tap, or use arrow keys for exact values.'), readout);
    const metrics = element('p', 'dimension-metrics');
    metrics.textContent = data.angle_degrees.toFixed(1) + '° apart · cosine ' + data.cosine.toFixed(3) + ' · mapped length ' + (data.rms_ratio ?? data.norm_ratio).toFixed(2) + '× native';
    container.append(metrics);
    if (state === 'cached_v' && result.token?.doc && result.token.has_3d_sample) {
      const link = element('a', 'dimension-link', 'Rotate these three vectors in 3D');
      link.href = '/value-vectors-3d?' + new URLSearchParams({doc: result.token.doc, pos: result.token.position, visit: result.visit});
      container.append(link);
    }
    requestAnimationFrame(draw);
    window.dimensionResize = new ResizeObserver(draw);
    window.dimensionResize.observe(container);
  };
})();
