/* No network requests, chart libraries, framework or Codex runtime required. */
(() => {
  'use strict';
  const data = JSON.parse(document.getElementById('bucket-data').textContent);
  const config = data.config;
  const classification = config.task === 'classification';
  const byId = id => document.getElementById(id);
  const grouping = byId('grouping');
  const measure = byId('measure');
  const widthInput = byId('bucket-width');
  const subset = byId('subset');
  const conf = config.confidence;
  const pct = value => value === null || value === undefined ? '—' : (100 * value).toFixed(1) + '%';
  const tierBadge = item => {
    const node = element('span', item.confidence_tier, 'tier ' + (item.confident ? 'confident' : 'unconfident'));
    return node;
  };
  const inSubset = item => !conf || subset.value === 'all' || item.confident === (subset.value === 'confident');
  const visibleCount = () => data.cases.filter(inSubset).length;
  function filterSpec(spec) {
    if (!conf || subset.value === 'all') return spec;
    const cells = spec.cells.map(cell => {
      const cases = cell.cases.filter(index => inSubset(data.cases[index]));
      const mae = cases.length ? cases.reduce((mean, index, i) => mean + (data.cases[index].absolute_error - mean) / (i + 1), 0) : null;
      return {...cell, cases, count: cases.length, mae};
    });
    return {...spec, cells};
  }
  const chart = byId('chart');
  const list = byId('bucket-list');
  const tooltip = byId('tooltip');
  const four = value => value === null ? '—' : value.toFixed(4);
  const recordedValue = item => classification ? (item.recorded_positive ? config.positive_class : config.negative_class) : four(item.recorded);
  let highlightTimer;
  let highlight;
  let focusRequest = 0;
  let currentSpec;
  let selectedCase;
  let plotWidth;
  const widths = {index: 'default', error: 'default'};
  const isPlot = () => grouping.value.endsWith('-dots');

  function element(tag, text, className) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (className) node.className = className;
    return node;
  }

  function link(item, label = item.slide_id) {
    if (!item.viewer_url) return element('span', label + ' (heatmap unavailable)');
    const node = element('a', label);
    node.href = item.viewer_url;
    node.target = '_blank';
    node.rel = 'noopener noreferrer';
    node.setAttribute('aria-label', 'Open heatmaps for ' + item.slide_id);
    return node;
  }

  function clearHighlight() {
    clearTimeout(highlightTimer);
    if (highlight) highlight.classList.remove('bucket-highlight');
    highlight = null;
    focusRequest++;
  }

  function focusDetails(detail) {
    clearHighlight();
    tooltip.hidden = true;
    detail.hidden = false;
    detail.open = true;
    highlight = detail.querySelector('summary');
    highlight.classList.add('bucket-highlight');
    highlight.focus({preventScroll: true});
    const request = focusRequest;
    requestAnimationFrame(() => {
      if (request !== focusRequest) return;
      detail.scrollIntoView({behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'start'});
    });
    highlightTimer = setTimeout(() => {
      if (highlight) highlight.classList.remove('bucket-highlight');
      highlight = null;
    }, 3000);
  }

  function focusBucket(cell) {
    byId('case-panel').hidden = true;
    for (const button of chart.querySelectorAll('button')) {
      button.setAttribute('aria-pressed', String(button.dataset.bucketId === cell.id));
    }
    focusDetails(byId('bucket-' + cell.id));
  }

  function showCase(index, overlapping = []) {
    selectedCase = index;
    const item = data.cases[index];
    const agreement = item.same_class ? 'Same class' : 'Different class';
    byId('case-title').textContent = `${item.slide_id} · ${agreement}`;
    const content = byId('case-content');
    const values = element('dl', undefined, 'case-values');
    const predictedClass = item.predicted_positive ? config.positive_class : config.negative_class;
    for (const [label, value] of [
      ['Recorded', recordedValue(item)], [config.value_label + ' prediction', four(item.predicted)],
      ['Predicted class', predictedClass], ['Absolute error', `${four(item.absolute_error)} ${config.units}`],
      ...(conf ? [['Confidence', `${item.confidence_tier} (|prediction − ${config.class_threshold}| = ${four(Math.abs(item.predicted - config.class_threshold))})`]] : []),
    ]) {
      const entry = element('div');
      entry.append(element('dt', label), element('dd', value));
      values.append(entry);
    }
    content.replaceChildren(values, link(item, 'Open heatmaps'));
    if (overlapping.length > 1) {
      const label = element('label', `${overlapping.length} slides at or near this point`);
      label.className = 'overlap-picker';
      const select = element('select');
      for (const candidate of overlapping) {
        const option = element('option', data.cases[candidate].slide_id);
        option.value = candidate;
        select.append(option);
      }
      select.value = index;
      select.addEventListener('change', () => showCase(Number(select.value), overlapping));
      label.append(select);
      content.append(label);
    }
    for (const point of chart.querySelectorAll('.plot-point')) {
      point.setAttribute('aria-pressed', String(Number(point.dataset.caseIndex) === index));
    }
    focusDetails(byId('case-panel'));
  }

  function tooltipContent(cell, anchor) {
    tooltip.replaceChildren();
    const spec = currentSpec;
    tooltip.append(element('p', spec.x_label + ': ' + cell.x_label));
    tooltip.append(element('p', spec.y_label + ': ' + cell.y_label));
    const total = visibleCount();
    tooltip.append(element('p', 'Slides: ' + cell.count + ' / ' + total + ' (' + (total ? (100 * cell.count / total).toFixed(1) : '0.0') + '%)'));
    tooltip.append(element('p', 'MAE: ' + four(cell.mae) + ' ' + config.units));
    positionTooltip(anchor);
  }

  function positionTooltip(anchor) {
    tooltip.hidden = false;
    const box = anchor.getBoundingClientRect();
    const bounds = tooltip.getBoundingClientRect();
    tooltip.style.left = Math.max(8, Math.min(box.left, innerWidth - bounds.width - 8)) + 'px';
    tooltip.style.top = Math.max(8, box.top - bounds.height - 8 >= 8 ? box.top - bounds.height - 8 : Math.min(box.bottom + 8, innerHeight - bounds.height - 8)) + 'px';
  }

  function renderHeatmap() {
    tooltip.hidden = true;
    const spec = currentSpec;
    byId('chart-title').textContent = spec.title;
    byId('axis-description').textContent = 'X: ' + spec.x_label + ' · Y: ' + spec.y_label;
    const table = element('table', undefined, 'matrix');
    table.style.minWidth = Math.max(315, 109 + spec.x.length * 66) + 'px';
    const caption = element('caption', spec.title + '. ' + byId('axis-description').textContent + '. ' + measure.selectedOptions[0].textContent, 'sr-only');
    const head = element('thead');
    const row = element('tr');
    row.append(element('th', ''));
    for (const label of spec.x) {
      const th = element('th', label);
      th.scope = 'col';
      row.append(th);
    }
    head.append(row);
    const body = element('tbody');
    const max = Math.max(...spec.cells.map(cell => cell[measure.value] ?? 0));
    // Highest recorded values/errors appear at the top, as on a Cartesian Y axis.
    for (let y = spec.y.length - 1; y >= 0; y--) {
      const tr = element('tr');
      const label = element('th', spec.y[y]);
      label.scope = 'row';
      tr.append(label);
      for (let x = 0; x < spec.x.length; x++) {
        const cell = spec.cells[y * spec.x.length + x];
        const value = cell[measure.value];
        const button = element('button', measure.value === 'count' ? String(value) : four(value), 'heat-cell' + (cell.count ? '' : ' empty'));
        button.type = 'button';
        button.dataset.bucketId = cell.id;
        button.setAttribute('aria-pressed', 'false');
        button.setAttribute('aria-controls', 'bucket-' + cell.id);
        button.setAttribute('aria-label', cell.title + ' · ' + cell.count + ' slides · MAE ' + four(cell.mae));
        const ratio = max && value !== null ? value / max : 0;
        button.style.setProperty('--cell-color', 'color-mix(in srgb, var(--heat-high) ' + (ratio * 100).toFixed(2) + '%, var(--heat-low))');
        button.addEventListener('click', () => focusBucket(cell));
        button.addEventListener('pointerenter', () => tooltipContent(cell, button));
        button.addEventListener('focus', () => tooltipContent(cell, button));
        button.addEventListener('pointerleave', () => { tooltip.hidden = true; });
        button.addEventListener('blur', () => { tooltip.hidden = true; });
        const td = element('td');
        td.append(button);
        tr.append(td);
      }
      body.append(tr);
    }
    table.append(caption, head, body);
    chart.replaceChildren(table);
    byId('scale-label').textContent = 'Colour scale for this view: 0–' + (measure.value === 'count' ? max : four(max)) + (measure.value === 'mae' ? ' ' + config.units : ' slides') + '. Darker = higher value.';
  }

  function renderPlot() {
    tooltip.hidden = true;
    const kind = grouping.value.startsWith('error') ? 'error' : 'index';
    const geometry = BucketReview.geometry(data, kind, chart.clientWidth - 8);
    const plot = element('div', undefined, 'scatter');
    plot.style.width = geometry.width + 'px';
    plot.style.height = geometry.height + 'px';
    plot.setAttribute('aria-label', 'Slide points. Use arrow keys to move between slides and Enter to open a case.');
    plot.setAttribute('role', 'group');
    plot.append(BucketReview.axes(data, kind, geometry));
    const active = chart.contains(document.activeElement) ? Number(document.activeElement.dataset.caseIndex) : selectedCase;
    const start = Number.isInteger(active) ? active : 0;
    const marks = geometry.points.map(point => {
      const item = data.cases[point.index];
      const button = element('button', undefined, 'plot-point' + (item.same_class ? '' : ' mismatch') + (conf && !item.confident ? ' unconfident' : ''));
      button.hidden = !inSubset(item);
      button.type = 'button';
      button.dataset.caseIndex = point.index;
      button.dataset.slideId = item.slide_id;
      button.tabIndex = point.index === start ? 0 : -1;
      button.style.left = point.x + 'px';
      button.style.top = point.y + 'px';
      button.setAttribute('aria-controls', 'case-panel');
      button.setAttribute('aria-pressed', String(selectedCase === point.index));
      const description = [item.slide_id, `Recorded ${recordedValue(item)}`, `Predicted ${four(item.predicted)}`,
        `Absolute error ${four(item.absolute_error)}`, item.same_class ? 'Same class' : 'Different class',
        ...(conf ? [item.confidence_tier] : [])];
      button.setAttribute('aria-label', description.join(' · '));
      function explainPoint() {
        tooltip.replaceChildren(...description.map(text => element('p', text)));
        positionTooltip(button);
      }
      button.addEventListener('pointerenter', explainPoint);
      button.addEventListener('focus', explainPoint);
      button.addEventListener('pointerleave', () => { tooltip.hidden = true; });
      button.addEventListener('blur', () => { tooltip.hidden = true; });
      button.addEventListener('click', () => showCase(point.index, BucketReview.overlapping(geometry.points, point)));
      return button;
    });
    plot.addEventListener('keydown', event => {
      const mark = event.target.closest('.plot-point');
      if (!mark) return;
      const current = Number(mark.dataset.caseIndex);
      const step = {ArrowLeft: -1, ArrowUp: -1, ArrowRight: 1, ArrowDown: 1}[event.key];
      let next;
      if (step) next = (current + step + marks.length) % marks.length;
      else if (event.key === 'Home') next = 0;
      else if (event.key === 'End') next = marks.length - 1;
      else return;
      event.preventDefault();
      mark.tabIndex = -1;
      marks[next].tabIndex = 0;
      marks[next].focus();
    });
    plot.append(...marks);
    const restoreFocus = chart.contains(document.activeElement);
    chart.replaceChildren(plot);
    if (restoreFocus) marks[start].focus({preventScroll: true});
  }

  function renderGroups() {
    clearHighlight();
    list.replaceChildren();
    const cells = currentSpec.cells;
    byId('group-count').textContent = cells.filter(cell => cell.count).length + ' nonempty / ' + cells.length + ' buckets · ' + visibleCount() + ' slides' + (conf && subset.value !== 'all' ? ' (' + subset.selectedOptions[0].textContent.toLowerCase() + ')' : '') + ' · sorted by absolute error within each bucket';
    for (const cell of cells) {
      const detail = element('details');
      detail.id = 'bucket-' + cell.id;
      detail.dataset.bucketId = cell.id;
      detail.append(element('summary', cell.title + ' · ' + cell.count + ' slides · MAE ' + four(cell.mae)));
      if (!cell.count) {
        detail.append(element('p', 'No slides in this bucket.', 'muted'));
      } else {
        const wrapper = element('div', undefined, 'table-scroll');
        const table = element('table', undefined, 'slide-table');
        const head = element('thead');
        const tr = element('tr');
        const columns = classification
          ? ['Slide', 'Recorded class', config.value_label, 'Probability error', 'Class agreement', 'Explanation']
          : ['Slide', 'Recorded', 'Predicted', 'Absolute error', 'Class agreement', ...(conf ? ['Confidence'] : []), 'Explanation'];
        for (const label of columns) {
          const th = element('th', label);
          th.scope = 'col';
          tr.append(th);
        }
        head.append(tr);
        const body = element('tbody');
        for (const index of cell.cases) {
          const item = data.cases[index];
          const row = element('tr');
          row.dataset.slideId = item.slide_id;
          const name = element('td');
          name.append(link(item));
          row.append(name);
          row.append(element('td', recordedValue(item), classification ? undefined : 'numeric'));
          for (const value of [item.predicted, item.absolute_error]) row.append(element('td', four(value), 'numeric'));
          row.append(element('td', item.same_class ? 'Same' : 'Different'));
          if (conf) {
            if (!item.confident) row.classList.add('unconfident');
            const tierCell = element('td');
            tierCell.append(tierBadge(item));
            row.append(tierCell);
          }
          const target = element('td');
          const details = element('button', 'Case details', 'case-button');
          details.type = 'button';
          details.setAttribute('aria-label', 'Case details for ' + item.slide_id);
          details.addEventListener('click', () => showCase(index));
          target.append(item.viewer_url ? link(item, 'Open heatmaps') : element('span', item.link_issues.join(', '), 'muted'), details);
          row.append(target);
          body.append(row);
        }
        table.append(head, body);
        wrapper.append(table);
        detail.append(wrapper);
      }
      list.append(detail);
    }
  }

  function renderConfidence() {
    const summary = data.summary.confidence;
    byId('confidence-section').hidden = false;
    byId('confidence-basis').textContent = summary.basis + ' Confident = |predicted index − ' + config.class_threshold + '| ≥ ' + summary.primary_threshold + '.';
    const pos = config.positive_class;
    const neg = config.negative_class;
    const head = ['Slides', 'n (share)', 'Agreement [95% CI]', 'Balanced acc.', `Precision ${pos} / ${neg}`, `Recall ${pos} / ${neg}`, `F1 ${pos} / ${neg}`, 'AUROC', 'Spearman', 'MAE', 'Strong errors'];
    const rows = [
      ['All slides', summary.all, false],
      [`Confident (|pred| ≥ ${summary.primary_threshold})`, summary.confident, true],
      ['Unconfident (sent to assay)', summary.unconfident, false],
      ...summary.tiers.map(tier => [`Answered if |pred| ≥ ${tier.threshold} · ${tier.label}`, tier, false]),
    ];
    const table = byId('confidence-table');
    const thead = element('thead');
    const tr = element('tr');
    for (const label of head) { const th = element('th', label); th.scope = 'col'; tr.append(th); }
    thead.append(tr);
    const tbody = element('tbody');
    const pair = (m, key) => (m[pos] ? pct(m[pos][key]) : '—') + ' / ' + (m[neg] ? pct(m[neg][key]) : '—');
    for (const [label, m, primary] of rows) {
      const row = element('tr');
      if (primary) row.className = 'primary';
      const th = element('th', label); th.scope = 'row'; row.append(th);
      const cells = m.n ? [
        `${m.n} (${pct(m.coverage)})`, `${pct(m.accuracy)} [${pct(m.accuracy_ci95[0])}, ${pct(m.accuracy_ci95[1])}]`,
        pct(m.balanced_accuracy), pair(m, 'precision'), pair(m, 'recall'), pair(m, 'f1'),
        m.auroc === null ? '—' : m.auroc.toFixed(3), m.spearman === null ? '—' : m.spearman.toFixed(3),
        four(m.mae), `${m.strong_wrong} / ${m.strong_recorded}`,
      ] : ['0', '—', '—', '—', '—', '—', '—', '—', '—', '—'];
      for (const value of cells) row.append(element('td', value, 'numeric'));
      tbody.append(row);
    }
    table.replaceChildren(thead, tbody);
  }

  function renderView() {
    const plotted = isPlot();
    const kind = grouping.value.startsWith('error') ? 'error' : 'index';
    byId('width-control').hidden = plotted;
    byId('measure-control').hidden = plotted;
    byId('bucket-section').hidden = plotted;
    byId('scale-label').hidden = plotted;
    const key = byId('index-key');
    if (plotted) {
      list.replaceChildren();
      const error = kind === 'error';
      const name = error ? 'Absolute error by class agreement' : classification ? 'Recorded class by predicted probability' : 'Recorded vs. predicted index';
      byId('chart-title').textContent = name + ' · dots';
      byId('axis-description').replaceChildren(
        element('span', '● Same class', 'agree-symbol'), ' ' ,
        element('span', '◆ Different class', 'mismatch-symbol'),
        ...(conf ? [' ', element('span', '○ Hollow: unconfident (|pred| < ' + data.summary.confidence.primary_threshold + ')')] : []),
      );
      key.hidden = false;
      key.textContent = error ? 'Horizontal spacing within each lane is for readability.'
        : classification ? `Dashed: class cutoff at ${config.class_threshold}.`
        : `Solid: perfect prediction. Dashed: class cutoff at ${config.class_threshold}.`;
      byId('chart-help').textContent = 'Select a dot to open its slide details. Use arrow keys to move between dots and Enter to open a case.';
      renderPlot();
      return;
    }
    const defaultLabel = kind === 'index' ? 'Report default · configured bins' : 'Report default · configured error bins';
    const defaultOption = element('option', defaultLabel);
    defaultOption.value = 'default';
    widthInput.replaceChildren(defaultOption);
    for (const width of BucketReview.widthOptions) {
      const option = element('option', `${width.toFixed(2)} ${config.units}`);
      option.value = width;
      option.disabled = !BucketReview.cutPoints(data, kind, width);
      if (option.disabled) option.textContent += ' (too many buckets)';
      widthInput.append(option);
    }
    widthInput.value = widths[kind];
    currentSpec = filterSpec(BucketReview.regroup(data, kind, widths[kind]));
    key.hidden = kind !== 'index';
    key.textContent = widths[kind] !== 'default' ? 'Bucket boundaries are anchored at the class cutoff.'
      : classification ? 'Predicted probability runs from 0 to 1. The last bucket includes 1.'
      : config.index_labels.map((label, i) => label + ': ' + data.index_intervals[i]).join(' · ');
    byId('chart-help').textContent = 'Select a cell to open its slide list. Empty cells have no MAE. Brackets include the endpoint and parentheses exclude it.';
    renderGroups();
    renderHeatmap();
  }

  document.title = config.title;
  byId('report-title').textContent = config.title;
  byId('subtitle').textContent = classification
    ? config.positive_class + ' if predicted probability ≥ ' + config.class_threshold + '. Probability error is |p − label|, where ' + config.positive_class + ' = 1 and ' + config.negative_class + ' = 0.'
    : config.value_label + ' · Class boundary: ' + config.class_threshold + ' (' + config.positive_class + ' ≥ boundary; ' + config.negative_class + ' < boundary) · MAE in ' + config.units;
  grouping.options[0].textContent = data.groups.index.title + ' · buckets';
  if (classification) grouping.options[2].textContent = 'Recorded class by predicted probability · dots';
  const summary = data.summary;
  byId('cohort-summary').textContent = summary.included_slides + ' slides · MAE ' + four(summary.overall_mae) + ' · Same class: ' + summary.same_class + ' / ' + summary.included_slides + ' · Different class: ' + (summary.included_slides - summary.same_class) + ' / ' + summary.included_slides;
  byId('quality-summary').textContent = summary.excluded_slides + ' excluded slides · ' + summary.slides_without_heatmap_link + ' included slides without heatmap links · Manifest MAE check: ' + summary.manifest_mae_check;
  if (data.selected_cases.length) {
    byId('selected-section').hidden = false;
    const lookup = new Map(data.cases.map(item => [item.slide_id, item]));
    for (const pick of data.selected_cases) {
      const item = lookup.get(pick.slide_id);
      const li = element('li');
      li.append(link(item));
      li.append(element('span', ' · ' + recordedValue(item) + ' → ' + four(item.predicted) + ' · error ' + four(item.absolute_error), 'pick-values'));
      li.append(element('p', pick.note));
      byId('selected-list').append(li);
    }
  }
  if (data.excluded.length) {
    byId('exclusions-section').hidden = false;
    for (const item of data.excluded) byId('exclusions-list').append(element('li', item.slide_id + ': ' + item.reasons.join(', ')));
  }
  byId('source').textContent = 'Source explanation run: ' + (data.provenance.explanation_run_id || 'not supplied') + (data.provenance.split ? ' · Split: ' + data.provenance.split : '');
  if (data.provenance.source_run_url) {
    const source = element('a', 'Open source MLflow run');
    source.href = data.provenance.source_run_url;
    source.target = '_blank';
    source.rel = 'noopener noreferrer';
    byId('source').append(' · ', source);
  }
  if (conf) {
    byId('subset-control').hidden = false;
    subset.addEventListener('change', renderView);
    renderConfidence();
  }
  grouping.addEventListener('change', renderView);
  widthInput.addEventListener('change', () => {
    widths[grouping.value] = widthInput.value;
    renderView();
    widthInput.focus({preventScroll: true});
  });
  measure.addEventListener('change', renderHeatmap);
  addEventListener('scroll', () => { tooltip.hidden = true; }, true);
  addEventListener('resize', () => { tooltip.hidden = true; });
  addEventListener('keydown', event => { if (event.key === 'Escape') tooltip.hidden = true; });
  new ResizeObserver(entries => {
    const width = entries[0].contentRect.width;
    if (width === plotWidth) return;
    plotWidth = width;
    if (isPlot()) renderPlot();
  }).observe(chart);
  renderView();
})();
