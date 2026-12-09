(() => {
  'use strict';
  const {meta, validation} = JSON.parse(document.getElementById('sweep-data').textContent);
  const {fields, titles, labels} = globalThis.SweepCharts;
  const $ = id => document.getElementById(id);
  const ranking = validation.ranking;
  const configs = new Map(ranking.map(row => [row.configuration, row]));
  const baseline = $('validation-baseline');
  const factor = $('validation-factor');
  const formatScore = value => `${(value * 100).toFixed(2)}%`;
  const formatDelta = value => value === null ? '—' : `${value >= 0 ? '+' : '−'}${(Math.abs(value) * 100).toFixed(2)} pp`;
  const valueLabel = (field, value) => field === 'level' ? `L${value}` : labels[value] || value;
  const configLabel = row => fields.map(field => valueLabel(field, row[field])).join(' / ');
  const filters = {};
  let shownRanking = ranking;
  let shownNeighbors = [];

  for (const field of fields) {
    const label = document.createElement('label');
    const select = document.createElement('select');
    label.textContent = titles[field];
    select.add(new Option('All', ''));
    meta.dimensions[field].forEach(value => select.add(new Option(valueLabel(field, value), value)));
    select.addEventListener('change', renderRanking);
    label.append(select);
    $('ranking-filters').append(label);
    filters[field] = select;
    factor.add(new Option(titles[field], field));
  }

  for (const row of ranking) {
    baseline.add(new Option(`#${row.rank} · ${configLabel(row)}`, row.configuration));
  }

  function addCells(row, values) {
    values.forEach(value => { row.insertCell().textContent = value; });
  }

  function renderRanking() {
    shownRanking = ranking.filter(config => fields.every(field => !filters[field].value || filters[field].value === String(config[field])));
    const table = $('validation-ranking');
    table.replaceChildren();
    if (!shownRanking.length) {
      const cell = table.insertRow().insertCell();
      cell.colSpan = 9;
      cell.textContent = 'No configurations match these filters.';
    }
    for (const config of shownRanking) {
      const row = table.insertRow();
      addCells(row, [config.rank, ...fields.map(field => valueLabel(field, config[field])), formatScore(config.validation_f1_mean)]);
      const seeds = row.insertCell();
      [0, 1, 2].forEach(seed => {
        const runId = config[`seed_${seed}_run_id`];
        if (!/^[\da-f]{32}$/.test(runId)) return;
        const link = document.createElement('a');
        link.href = `https://mlflow-s3.rationai.cloud.trusted.e-infra.cz/#/experiments/3/runs/${runId}`;
        link.textContent = `s${seed} ${formatScore(config[`seed_${seed}_validation_f1`])}`;
        link.target = '_blank';
        link.rel = 'noopener noreferrer';
        seeds.append(link, ' ');
      });
      const button = document.createElement('button');
      button.textContent = 'Set baseline';
      button.setAttribute('aria-label', `Set baseline: ${configLabel(config)}`);
      button.addEventListener('click', () => {
        baseline.value = config.configuration;
        renderNeighbors();
        $('one-factor').scrollIntoView();
        baseline.focus({preventScroll:true});
      });
      row.insertCell().append(button);
    }
    $('ranking-count').textContent = `${shownRanking.length} of ${ranking.length} configurations · Rank reflects the full sweep`;
  }

  function renderNeighbors() {
    shownNeighbors = validation.neighbors.filter(pair => (pair.baseline === baseline.value || pair.candidate === baseline.value) &&
      (!factor.value || pair.changed_factor === factor.value)).map(pair => {
      if (pair.baseline === baseline.value) return pair;
      return {
        ...pair, baseline: pair.candidate, candidate: pair.baseline, logged_delta_f1: -pair.logged_delta_f1,
        paired_delta_f1: pair.paired_delta_f1 === null ? null : -pair.paired_delta_f1,
        ci_low: pair.ci_high === null ? null : -pair.ci_high, ci_high: pair.ci_low === null ? null : -pair.ci_low,
      };
    }).sort((a, b) => b.logged_delta_f1 - a.logged_delta_f1);
    const table = $('validation-neighbors');
    table.replaceChildren();
    if (!shownNeighbors.length) {
      const cell = table.insertRow().insertCell();
      cell.colSpan = 7;
      cell.textContent = 'No one-factor neighbors match this setting.';
    }
    for (const pair of shownNeighbors) {
      const candidate = configs.get(pair.candidate);
      const interval = pair.ci_low === null ? '—' : `${formatDelta(pair.ci_low)} to ${formatDelta(pair.ci_high)}`;
      const coverage = pair.ci_low === null ? pair.paired_status : `${pair.shared_patients} patients · ${pair.shared_slides} slides`;
      addCells(table.insertRow(), [titles[pair.changed_factor], configLabel(candidate), formatScore(candidate.validation_f1_mean),
        formatDelta(pair.logged_delta_f1), formatDelta(pair.paired_delta_f1), interval, coverage]);
    }
    $('paired-coverage').textContent = `Baseline F1 ${formatScore(configs.get(baseline.value).validation_f1_mean)} · ` +
      `${shownNeighbors.length} neighbors · ${shownNeighbors.filter(pair => pair.ci_low !== null).length} with a paired interval`;
  }

  function saveCsv(rows, name) {
    if (!rows.length) return;
    const columns = Object.keys(rows[0]);
    const cell = value => `"${String(value ?? '').replaceAll('"', '""')}"`;
    const lines = [columns.map(cell).join(','), ...rows.map(row => columns.map(key => cell(row[key])).join(','))];
    const url = URL.createObjectURL(new Blob([lines.join('\r\n')], {type:'text/csv;charset=utf-8'}));
    const download = document.createElement('a');
    download.href = url;
    download.download = name;
    download.click();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
  }

  baseline.addEventListener('change', renderNeighbors);
  factor.addEventListener('change', renderNeighbors);
  $('download-ranking').addEventListener('click', () => saveCsv(shownRanking, 'validation-ranking.csv'));
  $('download-neighbors').addEventListener('click', () => saveCsv(shownNeighbors, 'one-factor-comparisons.csv'));
  renderRanking();
  renderNeighbors();
})();
