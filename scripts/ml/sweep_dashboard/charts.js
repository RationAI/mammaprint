(function (root, factory) {
  'use strict';
  const charts = factory();
  if (typeof module === 'object' && module.exports) module.exports = charts;
  root.SweepCharts = charts;
})(typeof globalThis === 'object' ? globalThis : this, function () {
  'use strict';

  const fields = ['level', 'head', 'aggregation', 'mask', 'objective'];
  const titles = {level: 'Level', head: 'Head', aggregation: 'Aggregation', mask: 'Mask', objective: 'Objective'};
  const labels = {
    tissue: 'Tissue only', cm5: 'Cancer > 0.5', cm9: 'Cancer > 0.9', e025: 'Epithelium > 0.25',
    eor5: 'Epithelium > 0.25 OR cancer > 0.5', ean5: 'Epithelium > 0.25 AND cancer > 0.5',
    mlp: 'MLP', linear: 'Linear', mean: 'Mean', max: 'Max', attention: 'Attention', transformer: 'Transformer',
    bce: 'BCE', regression: 'Regression', joint: 'Joint', f1: 'Test F1', validation_f1: 'Validation F1', precision: 'Test precision',
    recall: 'Test recall', specificity: 'Test specificity', accuracy: 'Test accuracy', auroc: 'Test AUROC',
    mse: 'Test MSE', mae: 'Test MAE'
  };
  const colors = ['#176954', '#b76631', '#4b6caa', '#8164a1', '#ad5260', '#748132'];
  const style = {
    ink: '#172d2b', muted: '#61706d', line: '#dce4df', paper: '#f6f8f5', green: '#176954', pointOpacity: .22,
    fontFamily: 'Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif'
  };
  const escape = value => String(value).replace(/[&<>"']/g, c => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[c]));
  const higher = metric => !['mse', 'mae'].includes(metric);
  const letter = index => String.fromCharCode(65 + index);
  const valueLabel = (field, value) => field === 'level' ? `Level ${value}` : labels[value] || String(value);
  const number = value => Math.round(value * 1000) / 1000;

  function mean(values) {
    if (!values.length || !values.every(Number.isFinite)) return null;
    return values.reduce((sum, value) => sum + value, 0) / values.length;
  }

  function median(values) {
    if (!Array.isArray(values) || !values.length || !values.every(Number.isFinite)) return null;
    const sorted = [...values].sort((a, b) => a - b);
    const middle = Math.floor(sorted.length / 2);
    return sorted.length % 2 ? sorted[middle] : sorted[middle - 1] / 2 + sorted[middle] / 2;
  }

  function sd(values) {
    if (values.length < 2 || !values.every(Number.isFinite)) return null;
    const average = mean(values);
    return Math.sqrt(values.reduce((sum, value) => sum + (value - average) ** 2, 0) / (values.length - 1));
  }

  function display(value, metric, digits = 2) {
    if (!Number.isFinite(value)) return '—';
    return higher(metric) ? `${(100 * value).toFixed(digits)}%` : value.toFixed(4);
  }

  // Keep this calculation shared by the interactive dashboard and report exports.
  function compare({rows, dimensions, groups, metric = 'f1', seeds = [0, 1, 2], basis = 'matched'}) {
    const configMap = new Map();
    rows.forEach(row => {
      const key = fields.map(field => row[field]).join('|');
      if (!configMap.has(key)) {
        configMap.set(key, {key, ...Object.fromEntries(fields.map(field => [field, row[field]])), runs: []});
      }
      configMap.get(key).runs.push(row);
    });
    const configs = [...configMap.values()].map(config => {
      const runs = seeds.map(seed => config.runs.find(run => run.seed === seed));
      const values = runs.map(run => run?.[metric]);
      const complete = seeds.length > 0 && values.every(Number.isFinite);
      return {...config, selectedRuns: runs.filter(Boolean), complete,
        value: complete ? mean(values) : null, seedSD: complete ? sd(values) : null};
    });
    const selections = groups.map(group => ({...group, selections: Object.fromEntries(fields.map(field => [
      field, group.selections[field] || [...dimensions[field]]
    ]))}));
    const contextFields = selections.length ? fields.filter(field => selections.every(group =>
      JSON.stringify([...group.selections[field]].sort()) === JSON.stringify([...selections[0].selections[field]].sort())
    )) : [];
    const context = config => contextFields.map(field => config[field]).join('|') || 'all';
    const results = selections.map((group, index) => {
      const eligible = configs.filter(config => fields.every(field => group.selections[field].includes(config[field])));
      const complete = eligible.filter(config => config.complete);
      return {...group, index, eligible, complete, configs: complete, blocks: new Map()};
    });
    let shared = new Set(results.length ? results[0].complete.map(context) : []);
    results.slice(1).forEach(group => {
      const keys = new Set(group.complete.map(context));
      shared = new Set([...shared].filter(key => keys.has(key)));
    });
    results.forEach(group => {
      if (basis === 'matched') group.configs = group.complete.filter(config => shared.has(context(config)));
      group.configs.forEach(config => {
        const key = context(config);
        if (!group.blocks.has(key)) group.blocks.set(key, []);
        group.blocks.get(key).push(config);
      });
      const blockValues = [...group.blocks.values()].map(block => mean(block.map(config => config.value)));
      group.value = basis === 'matched' ? mean(blockValues) : mean(group.configs.map(config => config.value));
      const configValues = group.configs.map(config => config.value);
      group.median = median(configValues);
      group.max = configValues.length ? Math.max(...configValues) : null;
      group.configSD = sd(configValues);
      const seedVariances = group.configs.filter(config => config.seedSD !== null).map(config => config.seedSD ** 2);
      group.seedSD = seedVariances.length ? Math.sqrt(mean(seedVariances)) : null;
      group.excludedMetric = group.eligible.length - group.complete.length;
      group.excludedMatch = group.complete.length - group.configs.length;
    });
    const pairs = [];
    for (let i = 0; i < results.length; i++) {
      for (let j = i + 1; j < results.length; j++) {
        const a = results[i], b = results[j];
        const keys = [...a.blocks.keys()].filter(key => b.blocks.has(key));
        const deltas = keys.map(key => mean(b.blocks.get(key).map(config => config.value)) -
          mean(a.blocks.get(key).map(config => config.value)));
        const wins = deltas.filter(delta => (higher(metric) ? delta : -delta) > 1e-9).length;
        const ties = deltas.filter(delta => Math.abs(delta) <= 1e-9).length;
        pairs.push({a, b, delta: basis === 'matched' ? mean(deltas) :
          a.value !== null && b.value !== null ? b.value - a.value : null,
        keys, wins, ties, losses: deltas.length - wins - ties});
      }
    }
    return {groups: results, shared, pairs, contextFields};
  }

  function svgStart(width, height, title, id) {
    const titleId = `${String(id || 'sweep-chart').replace(/[^a-zA-Z0-9_-]/g, '-')}-title`;
    return `<svg xmlns="http://www.w3.org/2000/svg" width="${number(width)}" height="${number(height)}" viewBox="0 0 ${number(width)} ${number(height)}" role="img" aria-labelledby="${titleId}">` +
      `<title id="${titleId}">${escape(title)}</title>` +
      `<style>text{font-family:${style.fontFamily};fill:${style.ink}}</style>`;
  }

  function wrap(text, maxCharacters) {
    const lines = [];
    String(text).split(/\s+/).forEach(word => {
      const last = lines.length - 1;
      if (last < 0 || lines[last].length + word.length + 1 > maxCharacters) lines.push(word);
      else lines[last] += ` ${word}`;
    });
    return lines.length ? lines : [''];
  }

  function textLines(lines, x, y, attributes = '', lineHeight = 16) {
    return `<text x="${number(x)}" y="${number(y)}" ${attributes}>` + lines.map((line, index) =>
      `<tspan x="${number(x)}" dy="${index ? lineHeight : 0}">${escape(line)}</tspan>`
    ).join('') + '</text>';
  }

  function distribution({groups, metric = 'f1', width = 1000, namedGroups = false,
    pointMode = 'configurations', domain, id, summary = 'mean', ticks, cropPoints = false}) {
    width = Number.isFinite(width) ? Math.max(280, width) : 1000;
    const compact = width < 600;
    const seedPoints = pointMode === 'seeds';
    const showSummaries = summary === 'mean-median-max';
    const explicitDomain = Array.isArray(domain) && domain.length === 2 && domain.every(Number.isFinite) && domain[1] > domain[0];
    const cropActive = cropPoints && explicitDomain;
    const points = groups.map(group => (group.configs || []).flatMap(config => seedPoints ?
      (config.selectedRuns || []).filter(run => Number.isFinite(run[metric])).map(run => ({value: run[metric], config, run})) :
      Number.isFinite(config.value) ? [{value: config.value, config}] : []));
    const pointValues = points.flat().map(point => point.value);
    const extents = cropActive ? [] : [...pointValues];
    groups.forEach(group => {
      if (!Number.isFinite(group.value)) return;
      extents.push(group.value);
      const spread = seedPoints ? group.seedSD : group.configSD;
      if (Number.isFinite(spread)) extents.push(group.value - spread, group.value + spread);
      if (showSummaries) extents.push(...[group.median, group.max].filter(Number.isFinite));
    });
    if (!extents.length && !pointValues.length) return '<div class="empty-chart">No results for the current selections.</div>';
    if (cropActive) extents.push(...domain);

    const longestName = Math.max(0, ...groups.map(group => String(group.name).length));
    const left = namedGroups ? Math.max(120, Math.min(width * .43, longestName * 7.2 + 26)) : compact ? 40 : 66;
    const right = compact ? 54 : 84;
    const names = groups.map(group => wrap(group.name, Math.max(12, Math.floor((left - 26) / 7.2))));
    const rowHeight = Math.max(showSummaries ? 68 : 56,
      namedGroups ? Math.max(...names.map(lines => lines.length)) * 16 + 20 : 56);
    const top = 32, height = top + groups.length * rowHeight + 42;
    let low = Math.min(...extents), high = Math.max(...extents);
    if (explicitDomain) {
      low = Math.min(low, domain[0]);
      high = Math.max(high, domain[1]);
    } else {
      const margin = Math.max((high - low) * .08, .01);
      low -= margin;
      high += margin;
      // Keep the original dashboard's natural zero floor when every SD fits above it.
      if (Math.min(...extents) >= 0) low = Math.max(0, low);
      if (higher(metric) && Math.max(...extents) <= 1) high = Math.min(1, high);
    }
    if (high <= low) high = low + .01;
    const x = value => left + (value - low) / (high - low) * (width - left - right);
    const tickCount = compact ? 4 : 6;
    const explicitTicks = Array.isArray(ticks) && ticks.length > 0 && ticks.every(Number.isFinite);
    const tickValues = explicitTicks ? [...new Set(ticks)].filter(tick => tick >= low && tick <= high).sort((a, b) => a - b) :
      Array.from({length: tickCount}, (_, index) => low + index * (high - low) / (tickCount - 1));
    const spreadLabel = seedPoints ? 'seed standard deviations' : 'configuration standard deviations';
    const pointLabel = seedPoints ? 'individual seed scores' : 'configuration seed means';
    let svg = svgStart(width, height,
      `${labels[metric] || metric} across configurations. Dots show ${pointLabel}; diamonds show group means; lines show ${spreadLabel}.` +
      (showSummaries ? ' Hollow squares show median configuration-mean scores; hollow triangles show maximum configuration-mean scores.' : '') +
      (cropActive ? ' Off-scale dots are omitted; boundary arrows count the scores below or above the plotted range. All summary statistics remain visible.' : ''), id)
      .replace('role="img"', `role="img" data-chart="distribution" data-point-mode="${seedPoints ? 'seeds' : 'configurations'}"`);
    if (cropActive) svg = svg.replace('role="img"', `role="img" data-domain-min="${low}" data-domain-max="${high}"`);
    for (const tick of tickValues) {
      svg += `<line x1="${number(x(tick))}" x2="${number(x(tick))}" y1="15" y2="${height - 32}" stroke="${style.line}"/>` +
        `<text x="${number(x(tick))}" y="${height - 11}" text-anchor="middle" style="fill:${style.muted}" font-size="10">${higher(metric) ? `${(tick * 100).toFixed(0)}%` : tick.toFixed(3)}</text>`;
    }
    groups.forEach((group, index) => {
      const y = top + index * rowHeight + 10, color = colors[index % colors.length];
      if (namedGroups) {
        svg += textLines(names[index], left - 17, y + 4 - (names[index].length - 1) * 8,
          `text-anchor="end" style="fill:${color}" font-size="12" font-weight="600"`);
      } else {
        svg += `<text x="${left - 17}" y="${y + 4}" text-anchor="end" style="fill:${color}" font-size="12" font-weight="600">${letter(index)}</text>`;
      }
      points[index].forEach((point, pointIndex) => {
        if (cropActive && (point.value < low || point.value > high)) return;
        const offset = ((pointIndex * 7) % 17 - 8) * 1.1;
        const config = point.config;
        const title = `${group.name} · L${config.level} · ${labels[config.head] || config.head} · ${labels[config.aggregation] || config.aggregation} · ${labels[config.mask] || config.mask} · ${labels[config.objective] || config.objective}` +
          `${seedPoints ? ` · seed ${point.run.seed}` : ''}: ${display(point.value, metric)}`;
        svg += `<circle data-role="point" data-value="${point.value}" cx="${number(x(point.value))}" cy="${number(y + offset)}" r="${compact ? 2.3 : 3}" fill="${color}" opacity="${style.pointOpacity}"><title>${escape(title)}</title></circle>`;
      });
      if (cropActive) {
        for (const direction of ['low', 'high']) {
          const offscale = points[index].filter(point => direction === 'low' ? point.value < low : point.value > high);
          if (!offscale.length) continue;
          const below = direction === 'low';
          const boundary = below ? low : high;
          const markerX = x(boundary) + (below ? 3 : -3), markerY = y + 27;
          const range = offscale.map(point => point.value);
          const tooltip = `${group.name}: ${offscale.length} ${seedPoints ? 'seed scores' : 'configuration-mean scores'} ` +
            `${below ? 'below' : 'above'} ${display(boundary, metric)}; range ${display(Math.min(...range), metric)} to ${display(Math.max(...range), metric)}.`;
          const triangle = below ? `M${number(markerX - 3)},${markerY}l6,-3.5v7Z` : `M${number(markerX + 3)},${markerY}l-6,-3.5v7Z`;
          svg += `<g data-role="offscale-${direction}" data-count="${offscale.length}"><title>${escape(tooltip)}</title>` +
            `<path d="${triangle}" fill="${color}"/>` +
            `<text x="${number(markerX + (below ? 8 : -8))}" y="${markerY + 3}" text-anchor="${below ? 'start' : 'end'}" font-size="9" style="fill:${color}">${offscale.length} ${below ? 'below' : 'above'}</text></g>`;
        }
      }
      if (!Number.isFinite(group.value)) return;
      const spread = seedPoints ? group.seedSD : group.configSD;
      if (Number.isFinite(spread)) {
        const a = x(group.value - spread), b = x(group.value + spread);
        svg += `<line data-role="sd" data-sd="${spread}" x1="${number(a)}" x2="${number(b)}" y1="${y}" y2="${y}" stroke="${color}" stroke-width="2"/>` +
          `<path d="M${number(a)},${y - 5}v10 M${number(b)},${y - 5}v10" stroke="${color}"/>`;
      }
      const position = x(group.value);
      svg += `<path data-role="mean" data-value="${group.value}" d="M${number(position)},${y - 7}l7,7 -7,7 -7,-7Z" fill="${color}" stroke="white" stroke-width="1.5"><title>${escape(group.name)} mean ${display(group.value, metric)}</title></path>` +
        `<text x="${width - right + 12}" y="${y + 4}" font-size="${compact ? 10 : 11}" style="fill:${color}" font-weight="600">${display(group.value, metric, 1)}</text>`;
      if (showSummaries && Number.isFinite(group.median)) {
        const medianX = x(group.median), medianY = y + 12;
        svg += `<rect data-role="median" data-value="${group.median}" x="${number(medianX - 5)}" y="${medianY - 5}" width="10" height="10" fill="${style.paper}" stroke="${color}" stroke-width="2"><title>${escape(group.name)} median configuration-mean score ${display(group.median, metric)}</title></rect>`;
      }
      if (showSummaries && Number.isFinite(group.max)) {
        const maxX = x(group.max), maxY = y - 12;
        svg += `<path data-role="max" data-value="${group.max}" d="M${number(maxX)},${maxY - 6}l6,11 -12,0Z" fill="${style.paper}" stroke="${color}" stroke-width="2"><title>${escape(group.name)} maximum configuration-mean score ${display(group.max, metric)}</title></path>`;
      }
    });
    return svg + '</svg>';
  }

  function heatmapData({rows, dimensions, metric = 'f1', seeds = [0, 1, 2], basis = 'matched',
    rowField, columnField, selections = {}, statistic = 'mean'}) {
    if (!fields.includes(rowField) || !fields.includes(columnField) || rowField === columnField) {
      throw new Error('Choose two different sweep dimensions for the heatmap.');
    }
    if (!['mean', 'median', 'max'].includes(statistic)) {
      throw new Error('Choose mean, median or max as the heatmap statistic.');
    }
    const selected = Object.fromEntries(fields.map(field => [field, selections[field] || [...dimensions[field]]]));
    const rowValues = dimensions[rowField].filter(value => selected[rowField].includes(value));
    const columnValues = dimensions[columnField].filter(value => selected[columnField].includes(value));
    const cells = rowValues.flatMap(rowValue => columnValues.map(columnValue => ({
      name: `${valueLabel(rowField, rowValue)} · ${valueLabel(columnField, columnValue)}`,
      rowValue, columnValue,
      selections: {...selected, [rowField]: [rowValue], [columnField]: [columnValue]}
    })));
    // Unsupported cells must remain blank without removing every valid cell's shared contexts.
    const available = compare({rows, dimensions, groups: cells, metric, seeds, basis: 'available'});
    const supported = available.groups.filter(group => group.complete.length > 0);
    const result = compare({rows, dimensions, groups: supported, metric, seeds, basis});
    const cellValues = new Map(result.groups.map(group => [JSON.stringify([group.rowValue, group.columnValue]),
      statistic === 'mean' ? group.value : group[statistic]]));
    const values = rowValues.map(rowValue => columnValues.map(columnValue =>
      cellValues.get(JSON.stringify([rowValue, columnValue])) ?? null
    ));
    return {rowField, columnField, rowValues, columnValues, values, sharedCount: result.shared.size,
      groups: result.groups, metric, statistic};
  }

  function heatmap({data, width = 1000, domain = [.5, .8], id}) {
    width = Number.isFinite(width) ? Math.max(280, width) : 1000;
    const {rowField, columnField, rowValues, columnValues, values} = data;
    const metric = data.metric || 'f1';
    const metricLabel = labels[metric] || metric;
    const summaryLabel = data.statistic === 'median' ? `Median ${metricLabel.replace(/^Test /, 'test ')}` :
      data.statistic === 'max' ? `Max configuration-mean ${metricLabel.replace(/^Test /, '')}` : metricLabel;
    if (!rowValues.length || !columnValues.length) return '<div class="empty-chart">No results for the current selections.</div>';
    const validDomain = Array.isArray(domain) && domain.length === 2 && domain.every(Number.isFinite) && domain[1] > domain[0];
    const finiteValues = values.flat().filter(Number.isFinite);
    let low = validDomain ? domain[0] : finiteValues.length ? Math.min(...finiteValues) : .5;
    let high = validDomain ? domain[1] : finiteValues.length ? Math.max(...finiteValues) : .8;
    if (high <= low) {
      const padding = Math.max(Math.abs(low) * .05, .01);
      low = Math.max(0, low - padding);
      high += padding;
    }
    const rowLabels = rowValues.map(value => valueLabel(rowField, value));
    const longestName = Math.max(...rowLabels.map(label => label.length));
    const left = Math.max(112, Math.min(width * .34, longestName * 7.2 + 38));
    const right = 28, cellWidth = (width - left - right) / columnValues.length;
    const columns = columnValues.map(value => wrap(valueLabel(columnField, value), Math.max(8, Math.floor((cellWidth - 12) / 7))));
    const top = 58 + Math.max(...columns.map(lines => lines.length)) * 16;
    const rows = rowLabels.map(label => wrap(label, Math.max(10, Math.floor((left - 38) / 7.2))));
    const cellHeight = Math.max(54, Math.max(...rows.map(lines => lines.length)) * 16 + 20);
    const gridBottom = top + rowValues.length * cellHeight;
    const height = gridBottom + 88;
    const mix = value => {
      const position = Math.max(0, Math.min(1, (value - low) / (high - low)));
      const fraction = higher(metric) ? position : 1 - position;
      const rgb = color => color.slice(1).match(/../g).map(channel => parseInt(channel, 16));
      const start = rgb(style.paper), end = rgb(style.green);
      return {fraction, color: `#${start.map((channel, index) => Math.round(channel + (end[index] - channel) * fraction).toString(16).padStart(2, '0')).join('')}`};
    };
    const numeric = value => value.toFixed(higher(metric) ? 3 : 4);
    const gradientId = `${String(id || 'sweep-heatmap').replace(/[^a-zA-Z0-9_-]/g, '-')}-gradient`;
    let svg = svgStart(width, height, `${summaryLabel} by ${titles[rowField]} and ${titles[columnField]}. Blank cells have no comparable result.`, id)
      .replace('role="img"', 'role="img" data-chart="heatmap"');
    svg += `<text x="${number(left + (width - left - right) / 2)}" y="20" text-anchor="middle" font-size="12" font-weight="600">${escape(titles[columnField])}</text>`;
    columns.forEach((lines, index) => {
      svg += textLines(lines, left + (index + .5) * cellWidth, top - 18 - (lines.length - 1) * 16,
        'text-anchor="middle" font-size="12" font-weight="600"');
    });
    svg += `<text x="18" y="${number(top + rowValues.length * cellHeight / 2)}" transform="rotate(-90 18 ${number(top + rowValues.length * cellHeight / 2)})" text-anchor="middle" font-size="12" font-weight="600">${escape(titles[rowField])}</text>`;
    rows.forEach((lines, rowIndex) => {
      const y = top + rowIndex * cellHeight;
      svg += textLines(lines, left - 14, y + cellHeight / 2 + 4 - (lines.length - 1) * 8,
        'text-anchor="end" font-size="12" font-weight="600"');
      columnValues.forEach((columnValue, columnIndex) => {
        const x = left + columnIndex * cellWidth;
        const value = values[rowIndex]?.[columnIndex];
        const valid = Number.isFinite(value);
        const fill = valid ? mix(value) : {fraction: 0, color: style.paper};
        const tooltip = `${rowLabels[rowIndex]} · ${valueLabel(columnField, columnValue)}: ` +
          (data.statistic && data.statistic !== 'mean' ? `${summaryLabel} ` : '') +
          `${valid ? numeric(value) : 'No comparable result'}`;
        svg += `<rect data-role="cell" data-value="${valid ? value : ''}" x="${number(x)}" y="${number(y)}" width="${number(cellWidth)}" height="${number(cellHeight)}" fill="${fill.color}" stroke="${style.line}"><title>${escape(tooltip)}</title></rect>`;
        if (valid) svg += `<text x="${number(x + cellWidth / 2)}" y="${number(y + cellHeight / 2 + 5)}" text-anchor="middle" font-size="15" font-weight="600" style="fill:${fill.fraction > .65 ? '#ffffff' : style.ink}">${numeric(value)}</text>`;
      });
    });
    const legendWidth = Math.min(240, width - left - right), legendX = left;
    const legendY = gridBottom + 40;
    svg += `<defs><linearGradient id="${gradientId}"><stop offset="0%" stop-color="${higher(metric) ? style.paper : style.green}"/><stop offset="100%" stop-color="${higher(metric) ? style.green : style.paper}"/></linearGradient></defs>` +
      `<text x="${number(legendX)}" y="${legendY - 12}" font-size="11" style="fill:${style.muted}">${escape(summaryLabel)}</text>` +
      `<rect x="${number(legendX)}" y="${legendY}" width="${number(legendWidth)}" height="10" rx="2" fill="url(#${gradientId})" stroke="${style.line}"/>` +
      `<text x="${number(legendX)}" y="${legendY + 26}" font-size="10" style="fill:${style.muted}">${numeric(low)}</text>` +
      `<text x="${number(legendX + legendWidth)}" y="${legendY + 26}" text-anchor="end" font-size="10" style="fill:${style.muted}">${numeric(high)}</text>`;
    return svg + '</svg>';
  }

  return {colors, style, fields, titles, labels, mean, median, sd, compare, distribution, heatmapData, heatmap};
});
