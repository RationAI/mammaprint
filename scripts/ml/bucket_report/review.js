// Offline regrouping and scatter plot geometry over immutable saved cases.
const BucketReview = (() => {
  'use strict';

  const svgNamespace = 'http://www.w3.org/2000/svg';
  const widthOptions = [0.1, 0.2, 0.3, 0.4, 0.5];
  const format = value => String(Number(value.toPrecision(12)));

  function intervalLabel(low, high, probability) {
    if (low === -Infinity) return probability ? `[0, ${format(high)})` : `< ${format(high)}`;
    if (high === Infinity) return probability ? `[${format(low)}, 1]` : `≥ ${format(low)}`;
    return `[${format(low)}, ${format(high)})`;
  }

  function cutPoints(data, kind, width) {
    const probability = data.config.task === 'classification';
    const error = kind === 'error';
    const anchor = error ? 0 : data.config.class_threshold;
    let low = 0;
    let high = probability ? 1 : 0;
    if (!probability) {
      low = anchor;
      high = anchor;
      for (const item of data.cases) {
        if (error) high = Math.max(high, item.absolute_error);
        else {
          low = Math.min(low, item.recorded, item.predicted);
          high = Math.max(high, item.recorded, item.predicted);
        }
      }
    }
    // Open-ended edge buckets include the extremes. Index bins meet exactly at the cutoff.
    const first = error ? 0 : Math.min(0, Math.floor((low - anchor) / width) + 1);
    const extent = (high - anchor) / width;
    const last = Math.max(0, probability ? Math.ceil(extent) - 1 : Math.floor(extent));
    if (!Number.isFinite(last - first) || last - first + 2 > (error ? 50 : 30)) return null;
    const points = Array.from({length: last - first + 1}, (_, i) => {
      const offset = first + i;
      return offset === 0 ? anchor : Number(format(anchor + offset * width));
    });
    if (points.some((point, i) => i > 0 && point <= points[i - 1])) return null;
    return error ? [...points, Infinity] : [-Infinity, ...points, Infinity];
  }

  function bin(edges, value) {
    return edges.findIndex(edge => edge > value) - 1;
  }

  function regroup(data, kind, width) {
    const base = data.groups[kind];
    if (width === 'default') return base;
    const edges = cutPoints(data, kind, Number(width));
    if (!edges) return base;
    const probability = data.config.task === 'classification';
    const error = kind === 'error';
    const labels = edges.slice(1).map((high, i) => intervalLabel(edges[i], high, probability));
    const x = error ? base.x : labels;
    const y = error || !probability ? labels : base.y;
    const cells = y.flatMap((yLabel, row) => x.map((xLabel, column) => ({
      id: `${kind}-${row}-${column}`, x: column, y: row, x_label: xLabel, y_label: yLabel,
      title: `${base.y_label}: ${yLabel} · ${base.x_label}: ${xLabel}`, cases: [],
    })));
    for (const [index, item] of data.cases.entries()) {
      const row = error ? bin(edges, item.absolute_error) : probability ? Number(item.recorded_positive) : bin(edges, item.recorded);
      const column = error ? Number(!item.same_class) : bin(edges, item.predicted);
      cells[row * x.length + column].cases.push(index);
    }
    for (const cell of cells) {
      cell.count = cell.cases.length;
      cell.mae = cell.count ? cell.cases.reduce((mean, index, i) => {
        return mean + (data.cases[index].absolute_error - mean) / (i + 1);
      }, 0) : null;
    }
    return {...base, x, y, cells};
  }

  function linearTicks(min, max, approximateCount) {
    const raw = (max - min) / approximateCount;
    const power = 10 ** Math.floor(Math.log10(raw));
    const step = ([1, 2, 2.5, 5, 10].find(factor => factor >= raw / power) ?? 10) * power;
    const ticks = [];
    // The count guard also handles ranges beyond typical index values.
    for (let i = Math.ceil(min / step); i <= Math.floor(max / step) && ticks.length < 12; i++) {
      ticks.push(Number(format(i * step)));
    }
    return ticks;
  }

  function geometry(data, kind, availableWidth) {
    const error = kind === 'error';
    const probability = data.config.task === 'classification';
    const continuous = !error && !probability;
    const width = Math.max(200, Math.min(availableWidth, continuous ? 590 : 790));
    const height = Math.min(450, Math.max(310, width));
    const leftMargin = width < 400 ? 58 : 77;
    const rightMargin = 21;
    const top = 22;
    const maxBottom = height - 63;
    const side = Math.min(width - leftMargin - rightMargin, maxBottom - top);
    const left = continuous ? leftMargin + (width - leftMargin - rightMargin - side) / 2 : leftMargin;
    const right = continuous ? left + side : width - rightMargin;
    const bottom = continuous ? top + side : maxBottom;
    let low = data.config.class_threshold;
    let high = low;
    let maxError = 0;
    for (const item of data.cases) {
      low = Math.min(low, item.predicted, item.recorded);
      high = Math.max(high, item.predicted, item.recorded);
      maxError = Math.max(maxError, item.absolute_error);
    }
    // Scaled arithmetic retains finite positions for very large finite scores.
    const scale = Math.max(1, Math.abs(low), Math.abs(high));
    const padding = (high / scale - low / scale || 1) * 0.045;
    const lower = low / scale - padding;
    const upper = high / scale + padding;
    const x = value => left + (right - left) * (continuous ? (value / scale - lower) / (upper - lower) : value);
    const errorMax = probability ? 1 : maxError || 0.1;
    const y = value => bottom - (bottom - top) * (continuous ? (value / scale - lower) / (upper - lower) : error ? value / errorMax * 0.94 : value);
    const indexTicks = continuous ? linearTicks(lower, upper, width < 400 ? 4 : 6).map(tick => tick * scale).filter(Number.isFinite) : [];
    const xTicks = continuous ? indexTicks : error ? [0.25, 0.75] : [0, 0.25, 0.5, 0.75, 1];
    const yTicks = continuous ? indexTicks : error ? [0, ...linearTicks(0, errorMax, 5).filter(tick => tick > 0)] : [0.25, 0.75];
    const lanePositions = [0.25, 0.75];
    const laneCounts = [0, 0];
    const points = data.cases.map((item, index) => {
      const lane = Number(error ? !item.same_class : item.recorded_positive);
      // Horizontal spacing within error lanes is visual only.
      const laneX = lanePositions[lane] + ((laneCounts[lane]++ * 13 % 31) - 15) / 100;
      return {index, x: x(error ? laneX : item.predicted),
        y: y(error ? item.absolute_error : probability ? lanePositions[lane] : item.recorded)};
    });
    return {width, height, left, right, top, bottom, x, y, xTicks, yTicks, points, continuous};
  }

  function axes(data, kind, plot) {
    const svg = document.createElementNS(svgNamespace, 'svg');
    svg.setAttribute('width', plot.width);
    svg.setAttribute('height', plot.height);
    svg.setAttribute('aria-hidden', 'true');
    function draw(tag, attributes, text) {
      const node = document.createElementNS(svgNamespace, tag);
      for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
      if (text !== undefined) node.textContent = text;
      svg.append(node);
    }
    function line(x1, y1, x2, y2, style = 'gridline') {
      draw('line', {x1, y1, x2, y2, class: style});
    }
    function label(tx, ty, text, anchor = 'middle', extra = {}) {
      draw('text', {x: tx, y: ty, 'text-anchor': anchor, ...extra}, text);
    }
    const {x, y, left, right, top, bottom, xTicks, yTicks, continuous} = plot;
    const error = kind === 'error';
    const cutoff = data.config.class_threshold;
    const tick = value => Math.abs(value) >= 1e5 || (value && Math.abs(value) < 0.001) ? value.toExponential(1) : format(value);
    for (const [i, value] of xTicks.entries()) {
      if (!error) line(x(value), top, x(value), bottom);
      label(x(value), bottom + 21, error ? ['Same class', 'Different class'][i] : tick(value));
    }
    for (const [i, value] of yTicks.entries()) {
      line(left, y(value), right, y(value));
      const categorical = !error && !continuous;
      const name = categorical ? [data.config.negative_class, data.config.positive_class][i] : tick(value);
      if (categorical) label(left + 3, y(value) - 10, name, 'start');
      else label(left - 7, y(value) + 4, name, 'end');
    }
    if (error) line(x(0.5), top, x(0.5), bottom, 'cutoff');
    else {
      line(x(cutoff), top, x(cutoff), bottom, 'cutoff');
      if (continuous) {
        line(left, y(cutoff), right, y(cutoff), 'cutoff');
        line(left, bottom, right, top, 'identity');
      }
    }
    label((left + right) / 2, bottom + 46, error ? 'Class agreement' : `Predicted ${data.config.value_label}`);
    const midpoint = (top + bottom) / 2;
    label(14, midpoint, error ? 'Absolute error' : continuous ? `Recorded ${data.config.value_label}` : 'Recorded class',
      'middle', {transform: `rotate(-90 14 ${midpoint})`});
    return svg;
  }

  function overlapping(points, point) {
    return points.filter(other => Math.hypot(other.x - point.x, other.y - point.y) <= 8)
      .sort((a, b) => a.index === point.index ? -1 : b.index === point.index ? 1 : a.index - b.index)
      .map(other => other.index);
  }

  return {widthOptions, cutPoints, regroup, geometry, axes, overlapping};
})();
