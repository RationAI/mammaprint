'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const charts = require('../../scripts/ml/sweep_dashboard/charts.js');

const dimensions = {
  level: [2, 3],
  head: ['linear', 'mlp'],
  aggregation: ['mean', 'max', 'attention'],
  mask: ['tissue'],
  objective: ['bce'],
};

function group(name, overrides = {}, available = dimensions) {
  return {
    name,
    selections: Object.fromEntries(Object.entries(available).map(([field, values]) => [
      field, [...(overrides[field] ?? values)],
    ])),
  };
}

function runs(settings, values, metric = 'f1') {
  return values.map((value, seed) => ({
    level: 2,
    head: 'linear',
    aggregation: 'mean',
    mask: 'tissue',
    objective: 'bce',
    ...settings,
    seed,
    [metric]: value,
  }));
}

function close(actual, expected, message) {
  assert.equal(typeof actual, 'number', message);
  assert.ok(Math.abs(actual - expected) < 1e-12,
    `${message ?? 'value'}: expected ${expected}, received ${actual}`);
}

function unequalContrastFixture() {
  // A has two configurations at L2 and one at L3; B has one at each level.
  // The L2 A means are .2 and .4, so the context means are A=(.3,.8), B=(.5,.9).
  return {
    dimensions,
    seeds: [0, 1],
    rows: [
      ...runs({level: 2, aggregation: 'mean'}, [.1, .3]),
      ...runs({level: 2, aggregation: 'max'}, [.2, .6]),
      ...runs({level: 3, aggregation: 'mean'}, [.6, 1]),
      ...runs({level: 2, head: 'mlp', aggregation: 'attention'}, [.4, .6]),
      ...runs({level: 3, head: 'mlp', aggregation: 'attention'}, [.8, 1]),
    ],
    groups: [
      group('A', {head: ['linear'], aggregation: ['mean', 'max']}),
      // Selection order must not turn level into another contrast dimension.
      group('B', {level: [3, 2], head: ['mlp'], aggregation: ['attention']}),
    ],
  };
}

test('matched comparisons weight shared contexts equally after averaging seeds and contrasts', () => {
  const fixture = unequalContrastFixture();
  const before = JSON.stringify(fixture);
  const result = charts.compare(fixture);
  const [a, b] = result.groups;

  assert.equal(result.shared.size, 2);
  assert.deepEqual(new Set(result.contextFields), new Set(['level', 'mask', 'objective']));
  assert.equal(a.configs.length, 3);
  assert.equal(b.configs.length, 2);
  close(a.value, .55);
  close(b.value, .7);
  close(result.pairs[0].delta, .15);
  assert.equal(result.pairs[0].keys.length, 2);
  assert.deepEqual([result.pairs[0].wins, result.pairs[0].ties, result.pairs[0].losses], [2, 0, 0]);

  // Sample SD of configuration means [.2,.4,.8], not SD of context means [.3,.8].
  close(a.configSD, Math.sqrt(7 / 75));
  // The three sample seed variances are .02, .08, .08.
  close(a.seedSD, Math.sqrt(.06));
  close(b.configSD, Math.sqrt(.08));
  close(b.seedSD, Math.sqrt(.02));
  assert.equal(JSON.stringify(fixture), before, 'comparison must not mutate source rows or selections');
});

test('available comparisons weight configurations rather than shared contexts', () => {
  const result = charts.compare({...unequalContrastFixture(), basis: 'available'});
  const [a, b] = result.groups;
  close(a.value, 7 / 15);
  close(b.value, .7);
  close(result.pairs[0].delta, 7 / 30);
  assert.equal(a.configs.length, 3);
  assert.equal(b.configs.length, 2);
});

test('missing metric or seed excludes the whole configuration while a real zero is retained', () => {
  const available = {...dimensions, level: [2, 3, 4, 5], head: ['linear'], aggregation: ['mean', 'max']};
  const result = charts.compare({
    dimensions: available,
    seeds: [0, 1],
    rows: [
      ...runs({level: 2}, [0, 0]),
      ...runs({level: 2, aggregation: 'max'}, [.2, .4]),
      ...runs({level: 3}, [.5, null]),
      ...runs({level: 3, aggregation: 'max'}, [.6, .8]),
      ...runs({level: 4}, [.5]),
      ...runs({level: 4, aggregation: 'max'}, [.5, Infinity]),
      ...runs({level: 5}, [.2, .4]),
    ],
    groups: [group('Mean', {aggregation: ['mean']}, available), group('Max', {aggregation: ['max']}, available)],
  });
  const [a, b] = result.groups;
  assert.equal(result.shared.size, 1);
  assert.deepEqual([a.eligible.length, a.complete.length, a.configs.length, a.excludedMetric, a.excludedMatch], [4, 2, 1, 2, 1]);
  assert.deepEqual([b.eligible.length, b.complete.length, b.configs.length, b.excludedMetric, b.excludedMatch], [3, 2, 1, 1, 1]);
  close(a.value, 0);
  close(a.seedSD, 0);
  assert.equal(a.configSD, null, 'a single configuration has no sample SD');
  close(b.value, .3);
  close(b.seedSD, Math.sqrt(.02));
});

test('nonfinite, absent, null and numeric-string metrics are not silently converted to zero', () => {
  for (const invalid of [undefined, null, NaN, Infinity, -Infinity, '0.8']) {
    const result = charts.compare({
      dimensions,
      seeds: [0, 1],
      rows: [...runs({}, [.2, invalid])],
      groups: [group('A', {aggregation: ['mean']})],
    });
    assert.equal(result.groups[0].configs.length, 0, `invalid metric ${String(invalid)}`);
    assert.equal(result.groups[0].value, null);
    assert.equal(result.groups[0].excludedMetric, 1);
  }
});

test('selecting one seed recomputes means and leaves seed SD unavailable', () => {
  const result = charts.compare({...unequalContrastFixture(), seeds: [1]});
  const [a, b] = result.groups;
  close(a.value, .725); // Equal average of L2=(.3+.6)/2 and L3=1.
  close(b.value, .8);
  assert.equal(a.seedSD, null);
  assert.equal(b.seedSD, null);
  assert.ok(a.configs.every(c => c.seedSD === null && c.selectedRuns.length === 1));
});

test('no selected seeds produces no complete configurations and no misleading zero score', () => {
  const result = charts.compare({...unequalContrastFixture(), seeds: []});
  assert.equal(result.shared.size, 0);
  for (const g of result.groups) {
    assert.equal(g.configs.length, 0);
    assert.equal(g.value, null);
    assert.equal(g.configSD, null);
    assert.equal(g.seedSD, null);
  }
  assert.equal(result.pairs[0].delta, null);
});

test('disjoint contexts are excluded in matched mode but retain available-mode group means', () => {
  const fixture = {
    dimensions,
    seeds: [0, 1],
    rows: [...runs({level: 2}, [.1, .3]), ...runs({level: 3, aggregation: 'max'}, [.7, .9])],
    groups: [group('A', {head: ['linear'], aggregation: ['mean']}), group('B', {head: ['linear'], aggregation: ['max']})],
  };
  const matched = charts.compare(fixture);
  assert.equal(matched.shared.size, 0);
  assert.ok(matched.groups.every(g => g.value === null && g.excludedMatch === 1));
  assert.equal(matched.pairs[0].delta, null);
  assert.deepEqual([matched.pairs[0].wins, matched.pairs[0].ties, matched.pairs[0].losses], [0, 0, 0]);
  const available = charts.compare({...fixture, basis: 'available'});
  close(available.groups[0].value, .2);
  close(available.groups[1].value, .8);
  close(available.pairs[0].delta, .6);
  assert.equal(available.pairs[0].keys.length, 0);
});

test('MSE pair differences keep the B−A sign while wins favor smaller errors', () => {
  const available = {...dimensions, level: [2, 3, 4], head: ['linear'], aggregation: ['mean', 'max']};
  const result = charts.compare({
    dimensions: available,
    metric: 'mse',
    seeds: [0, 1],
    rows: [
      ...runs({level: 2}, [.4, .6], 'mse'),
      ...runs({level: 2, aggregation: 'max'}, [.2, .4], 'mse'),
      ...runs({level: 3}, [.3, .5], 'mse'),
      ...runs({level: 3, aggregation: 'max'}, [.6, .8], 'mse'),
      ...runs({level: 4}, [.2, .4], 'mse'),
      ...runs({level: 4, aggregation: 'max'}, [.2, .4], 'mse'),
    ],
    groups: [group('A', {aggregation: ['mean']}, available), group('B', {aggregation: ['max']}, available)],
  });
  close(result.groups[0].value, .4);
  close(result.groups[1].value, 13 / 30);
  close(result.pairs[0].delta, 1 / 30);
  assert.deepEqual([result.pairs[0].wins, result.pairs[0].ties, result.pairs[0].losses], [1, 1, 1]);
});

function svgElements(svg, tag) {
  return [...svg.matchAll(new RegExp(`<${tag}\\b([^>]*)>`, 'g'))].map(match =>
    Object.fromEntries([...match[1].matchAll(/([\w:-]+)="([^"]*)"/g)].map(attribute => [attribute[1], attribute[2]]))
  );
}

test('distribution keeps the shared palette, faint configuration means, diamonds and sample configuration SD bars', () => {
  const fixture = unequalContrastFixture();
  fixture.groups[0].name = '<A & comparison>';
  const {groups} = charts.compare(fixture);
  const svg = charts.distribution({groups, width: 1000, domain: [0, 1], namedGroups: true});
  assert.match(svg, /^<svg\b/);
  assert.match(svg, /xmlns="http:\/\/www\.w3\.org\/2000\/svg"/);
  assert.deepEqual(charts.colors, ['#176954', '#b76631', '#4b6caa', '#8164a1', '#ad5260', '#748132']);
  assert.equal(charts.style.pointOpacity, .22);
  const points = svgElements(svg, 'circle');
  assert.equal(points.length, 5, 'one point per configuration seed mean');
  assert.ok(points.every(point => Number(point.opacity) === .22));
  assert.deepEqual(points.map(point => point.fill), ['#176954', '#176954', '#176954', '#b76631', '#b76631']);
  assert.match(svg, /&lt;A &amp; comparison&gt;/);
  assert.doesNotMatch(svg, /<A & comparison>/);
  assert.match(svg, /lines show configuration standard deviations/);
  const meanDiamonds = svgElements(svg, 'path').filter(path => path['data-role'] === 'mean');
  assert.equal(meanDiamonds.length, 2);

  const lines = svgElements(svg, 'line');
  const grid = lines.filter(line => line.stroke === charts.style.line);
  const scaleWidth = Number(grid.at(-1).x1) - Number(grid[0].x1);
  const bars = lines.filter(line => line['data-role'] === 'sd');
  assert.equal(bars.length, 2);
  assert.ok(Math.abs((Number(bars[0].x2) - Number(bars[0].x1)) / scaleWidth - 2 * Math.sqrt(7 / 75)) < 1e-5);
  assert.ok(Math.abs((Number(bars[1].x2) - Number(bars[1].x1)) / scaleWidth - 2 * Math.sqrt(.08)) < 1e-5);
});

test('seed point mode displays individual selected scores and sample seed SD rather than configuration SD', () => {
  const {groups} = charts.compare(unequalContrastFixture());
  const svg = charts.distribution({groups, width: 1000, domain: [0, 1], pointMode: 'seeds'});
  const points = svgElements(svg, 'circle');
  assert.equal(points.length, 10);
  assert.ok(points.every(point => Number(point.opacity) === .22));
  assert.match(svg, /individual seed scores/);
  assert.match(svg, /lines show seed standard deviations/);
  assert.match(svg, /seed 0/);
  assert.match(svg, /seed 1/);
  const lines = svgElements(svg, 'line');
  const grid = lines.filter(line => line.stroke === charts.style.line);
  const scaleWidth = Number(grid.at(-1).x1) - Number(grid[0].x1);
  const bars = lines.filter(line => line['data-role'] === 'sd');
  assert.equal(bars.length, 2);
  assert.ok(Math.abs((Number(bars[0].x2) - Number(bars[0].x1)) / scaleWidth - 2 * Math.sqrt(.06)) < 1e-5);
  assert.ok(Math.abs((Number(bars[1].x2) - Number(bars[1].x1)) / scaleWidth - 2 * Math.sqrt(.02)) < 1e-5);
});

function heatmapFixture() {
  return {
    dimensions,
    seeds: [0, 1],
    rowField: 'level',
    columnField: 'aggregation',
    rows: [
      ...runs({level: 2}, [0, 0]),
      ...runs({level: 2, head: 'mlp'}, [.7, .9]),
      ...runs({level: 2, aggregation: 'attention'}, [.3, .5]),
      ...runs({level: 3}, [.5, .7]),
      ...runs({level: 3, head: 'mlp'}, [.8, 1]),
      ...runs({level: 3, aggregation: 'attention'}, [.7, .9]),
      ...runs({level: 3, head: 'mlp', aggregation: 'attention'}, [.6, .8]),
      ...runs({level: 3, aggregation: 'max'}, [.2, .4]),
    ],
  };
}

test('heatmaps match supported cells on common contexts without letting unsupported cells empty the matrix', () => {
  const data = charts.heatmapData(heatmapFixture());
  assert.deepEqual(data.rowValues, [2, 3]);
  assert.deepEqual(data.columnValues, ['mean', 'max', 'attention']);
  assert.equal(data.sharedCount, 1, 'only the linear head is available in every supported cell');
  assert.equal(data.values[0][0], 0, 'a genuine zero must not become an unsupported cell');
  assert.equal(data.values[0][1], null);
  close(data.values[0][2], .4);
  close(data.values[1][0], .6);
  close(data.values[1][1], .3);
  close(data.values[1][2], .8);
  assert.equal(data.groups.length, 5);

  const available = charts.heatmapData({...heatmapFixture(), basis: 'available'});
  close(available.values[0][0], .4);
  close(available.values[1][0], .75);
  close(available.values[1][2], .75);
  assert.equal(available.values[0][1], null);
});

test('heatmap selections constrain axes and preserve matching among the remaining cells', () => {
  const data = charts.heatmapData({...heatmapFixture(), selections: {level: [3], aggregation: ['mean', 'attention']}});
  assert.deepEqual(data.rowValues, [3]);
  assert.deepEqual(data.columnValues, ['mean', 'attention']);
  assert.equal(data.sharedCount, 2);
  close(data.values[0][0], .75);
  close(data.values[0][1], .75);
  assert.throws(() => charts.heatmapData({...heatmapFixture(), columnField: 'level'}), /different/);
});

test('heatmap uses the shared green scale, displays zero, and leaves unsupported cells blank without n counts', () => {
  const data = charts.heatmapData(heatmapFixture());
  const svg = charts.heatmap({data, width: 1000, domain: [.5, .8]});
  assert.match(svg, /^<svg\b/);
  assert.match(svg, /stop-color="#176954"/);
  assert.match(svg, /stop-color="#f6f8f5"/);
  assert.match(svg, />0\.000<\/text>/, 'zero remains an explicit score');
  assert.match(svg, />0\.800<\/text>/);
  assert.match(svg, /No comparable result/);
  assert.doesNotMatch(svg, /\bn\s*=\s*\d|\b\d+\s+(?:configurations|runs|settings)\b/i);
  assert.doesNotMatch(svg, /—/, 'unsupported cells stay blank');
  const cells = svgElements(svg, 'rect').filter(rect => !rect.fill.startsWith('url('));
  assert.equal(cells.length, 6);
  assert.equal(cells[1].fill, charts.style.paper, 'unsupported cell has an empty background');
  assert.equal(cells[5].fill, charts.style.green, 'upper-bound score uses the shared green');
  const numericText = [...svg.matchAll(/<text\b[^>]*>([\d.]+)<\/text>/g)].map(match => match[1]);
  assert.equal(numericText.length, 7, 'five supported cell scores and two legend endpoints, without counts');
});

test('error heatmaps assign the strongest green to the lowest error and reverse the legend consistently', () => {
  const svg = charts.heatmap({
    data: {
      rowField: 'level', columnField: 'aggregation', rowValues: [2], columnValues: ['mean', 'max'],
      values: [[.1, .3]], metric: 'mse',
    },
    width: 700,
    domain: [.1, .3],
  });
  const cells = svgElements(svg, 'rect').filter(rect => rect['data-role'] === 'cell');
  assert.equal(cells.length, 2);
  assert.equal(cells[0].fill, charts.style.green);
  assert.equal(cells[1].fill, charts.style.paper);
  assert.match(svg, /<stop offset="0%" stop-color="#176954"/);
  assert.match(svg, /<stop offset="100%" stop-color="#f6f8f5"/);
  assert.match(svg, />0\.1000<\/text>/);
  assert.match(svg, />0\.3000<\/text>/);
  assert.doesNotMatch(svg, /\bn\s*=\s*\d/);
});

test('median handles odd and even finite samples numerically without sorting the caller array', () => {
  const values = [10, 0, 4, 2];
  close(charts.median(values), 3);
  assert.deepEqual(values, [10, 0, 4, 2]);
  close(charts.median([10, 2, 0]), 2);
  close(charts.median([-2, -8, 0]), -2);
  close(charts.median([0]), 0);
  for (const invalid of [[], [1, undefined], [1, null], [1, NaN], [1, Infinity], [1, '2']]) {
    assert.equal(charts.median(invalid), null);
  }
});

test('group median and maximum summarize configuration seed means rather than contexts or best seeds', () => {
  const result = charts.compare(unequalContrastFixture());
  const [a, b] = result.groups;
  // A configuration means are [.2,.4,.8], while its matched-context means are [.3,.8].
  // The raw best seed is 1 in both groups and must not become either maximum.
  close(a.value, .55);
  close(a.median, .4);
  close(a.max, .8);
  close(b.value, .7);
  close(b.median, .7);
  close(b.max, .9);
  close(a.configSD, Math.sqrt(7 / 75));
  close(a.seedSD, Math.sqrt(.06));
});

test('group summary statistics retain zero, exclude incomplete or unmatched configurations, and keep empty results null', () => {
  const fixture = {
    dimensions,
    seeds: [0, 1],
    rows: [
      ...runs({level: 2}, [0, 0]),
      ...runs({level: 3}, [.8, 1]),
      ...runs({level: 2, aggregation: 'max'}, [.3, .5]),
      ...runs({level: 3, aggregation: 'max'}, [.8, null]),
    ],
    groups: [group('A', {head: ['linear'], aggregation: ['mean']}), group('B', {head: ['linear'], aggregation: ['max']})],
  };
  const [a, b] = charts.compare(fixture).groups;
  assert.equal(a.configs.length, 1);
  close(a.median, 0);
  close(a.max, 0);
  close(b.median, .4);
  close(b.max, .4);
  for (const g of charts.compare({...fixture, seeds: []}).groups) {
    assert.equal(g.median, null);
    assert.equal(g.max, null);
  }
});

test('summary markers are opt-in and preserve configuration dots, opacity, means and SD bars', () => {
  const {groups} = charts.compare(unequalContrastFixture());
  const options = {groups, width: 1000, domain: [0, 1]};
  const original = charts.distribution(options);
  assert.equal(original, charts.distribution({...options, summary: 'mean'}));
  assert.doesNotMatch(original, /data-role="(?:median|max)"/);
  const alternate = charts.distribution({...options, summary: 'mean-median-max'});
  const medians = svgElements(alternate, 'rect').filter(marker => marker['data-role'] === 'median');
  const maxima = svgElements(alternate, 'path').filter(marker => marker['data-role'] === 'max');
  assert.equal(medians.length, 2);
  assert.equal(maxima.length, 2);
  close(Number(medians[0]['data-value']), .4);
  close(Number(medians[1]['data-value']), .7);
  close(Number(maxima[0]['data-value']), .8);
  close(Number(maxima[1]['data-value']), .9);
  assert.ok([...medians, ...maxima].every(marker => marker.fill === charts.style.paper));
  const pointSummary = svg => svgElements(svg, 'circle').map(point => [point['data-value'], point.fill, point.opacity]);
  assert.deepEqual(pointSummary(alternate), pointSummary(original));
  assert.equal(pointSummary(alternate).length, 5);
  assert.ok(pointSummary(alternate).every(point => Number(point[2]) === .22));
  const meanValues = svg => svgElements(svg, 'path').filter(marker => marker['data-role'] === 'mean').map(marker => marker['data-value']);
  const spreads = svg => svgElements(svg, 'line').filter(line => line['data-role'] === 'sd').map(line => line['data-sd']);
  assert.deepEqual(meanValues(alternate), meanValues(original));
  assert.deepEqual(spreads(alternate), spreads(original));
  assert.match(alternate, /median configuration-mean scores/);
  assert.match(alternate, /maximum configuration-mean scores/);
});

test('summary rendering omits nonfinite median and maximum markers without corrupting the SVG', () => {
  const {groups} = charts.compare(unequalContrastFixture());
  const invalidSummaries = groups.map((g, index) => ({
    ...g, median: index ? undefined : Infinity, max: index ? null : NaN,
  }));
  const svg = charts.distribution({groups: invalidSummaries, summary: 'mean-median-max'});
  assert.doesNotMatch(svg, /data-role="(?:median|max)"/);
  assert.doesNotMatch(svg, /NaN|Infinity|undefined/);
  assert.equal(svgElements(svg, 'circle').length, 5);
  assert.equal(svgElements(svg, 'path').filter(marker => marker['data-role'] === 'mean').length, 2);
});

function summaryHeatmapFixture() {
  const available = {...dimensions, head: ['linear', 'mlp', 'wide'], aggregation: ['mean', 'attention']};
  return {
    dimensions: available,
    seeds: [0, 1],
    rowField: 'level',
    columnField: 'aggregation',
    rows: [
      ...runs({level: 2}, [.1, .3]),
      ...runs({level: 2, head: 'mlp'}, [.2, .6]),
      ...runs({level: 2, head: 'wide'}, [.6, 1]),
      ...runs({level: 2, aggregation: 'attention'}, [.4, .6]),
      ...runs({level: 2, head: 'mlp', aggregation: 'attention'}, [.5, .7]),
      ...runs({level: 2, head: 'wide', aggregation: 'attention'}, [.7, .9]),
      ...runs({level: 3}, [0, 0]),
      ...runs({level: 3, head: 'mlp'}, [0, 0]),
      ...runs({level: 3, head: 'wide'}, [.2, .4]),
    ],
  };
}

test('heatmap median and maximum use matched configuration seed means and preserve unsupported cells', () => {
  const fixture = summaryHeatmapFixture();
  const mean = charts.heatmapData(fixture);
  assert.deepEqual(mean.values, charts.heatmapData({...fixture, statistic: 'mean'}).values);
  assert.equal(mean.sharedCount, 3);
  close(mean.values[0][0], 7 / 15);
  close(mean.values[0][1], 19 / 30);
  close(mean.values[1][0], .1);
  assert.equal(mean.values[1][1], null);

  const median = charts.heatmapData({...fixture, statistic: 'median'});
  assert.equal(median.statistic, 'median');
  assert.equal(median.sharedCount, 3);
  close(median.values[0][0], .4);
  close(median.values[0][1], .6);
  close(median.values[1][0], 0);
  assert.equal(median.values[1][1], null);
  const maximum = charts.heatmapData({...fixture, statistic: 'max'});
  assert.equal(maximum.statistic, 'max');
  close(maximum.values[0][0], .8); // Not the best raw seed score of 1.
  close(maximum.values[0][1], .8);
  close(maximum.values[1][0], .3);
  assert.equal(maximum.values[1][1], null);
});

test('empty heatmap summaries stay null and invalid summary statistics are rejected', () => {
  const fixture = summaryHeatmapFixture();
  for (const statistic of ['median', 'max']) {
    const data = charts.heatmapData({...fixture, seeds: [], statistic});
    assert.equal(data.sharedCount, 0);
    assert.deepEqual(data.values, [[null, null], [null, null]]);
  }
  assert.throws(() => charts.heatmapData({...fixture, statistic: 'best-seed'}), /mean, median or max/);
});

test('nonmean heatmaps identify their statistic without adding counts or changing the green scale', () => {
  for (const statistic of ['median', 'max']) {
    const data = charts.heatmapData({...summaryHeatmapFixture(), statistic});
    const svg = charts.heatmap({data, domain: [.5, .8]});
    assert.match(svg, statistic === 'median' ? /Median test F1/ : /Max configuration-mean F1/);
    assert.match(svg, /stop-color="#176954"/);
    assert.doesNotMatch(svg, /\bn\s*=\s*\d|\b\d+\s+(?:configurations|runs|settings)\b/i);
    const cells = svgElements(svg, 'rect').filter(rect => rect['data-role'] === 'cell');
    assert.equal(cells.length, 4);
    assert.equal(cells[3]['data-value'], '');
  }
});
