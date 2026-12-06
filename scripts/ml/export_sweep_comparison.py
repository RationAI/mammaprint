"""Export report figures using the sweep dashboard's shared statistics and SVGs.

Usage:
    uv run python scripts/ml/export_sweep_comparison.py --input outputs/sweep-dashboard/snapshot.json
    uv run python scripts/ml/export_sweep_comparison.py --input /path/to/index.html --svg-only

Node is required. PNG export additionally requires local Chrome or Chromium;
--svg-only writes portable SVGs, an HTML gallery and the numerical manifest.
--summary mean-median-max adds summary tables and heatmaps; point plots retain
mean diamonds, SD bars and faint points. Alternate output uses a separate directory.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import shutil
import subprocess
import tempfile
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path


CHARTS = Path(__file__).with_name("sweep_dashboard") / "charts.js"

# This driver declares report views and lays out the shared renderer's SVGs.
# All averaging, matching, uncertainty and marks remain in charts.js.
NODE_DRIVER = r"""
const fs = require('node:fs');
const C = require(process.argv[1]);
const {rows, meta, summary='mean'} = JSON.parse(fs.readFileSync(0, 'utf8'));
const alternate = summary === 'mean-median-max';
const dimensions = meta.dimensions, seeds = meta.seeds;
const metric = 'f1', width = 1600, margin = 42, gap = 26;
const panelWidth = (width - 2 * margin - gap) / 2;
const configurationDomain = alternate ? [.5,.85] : [0,1];
const configurationTicks = [.5,.6,.7,.8];
const objectiveTicks = [...configurationTicks,.85];
const esc = value => String(value).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const text = (x,y,value,size=22,bold=false) => `<text x="${x}" y="${y}" font-size="${size}"${bold?' font-weight="600"':''}>${esc(value)}</text>`;
const group = (name, selected={}) => ({name, selections:Object.fromEntries(C.fields.map(f => [f, selected[f] || dimensions[f]]))});
const compare = (groups, basis='matched') => C.compare({rows,dimensions,groups,metric,seeds,basis});
function stats(result, summaries=alternate, visibleDomain) {
  return {
    contextFields:result.contextFields, sharedContexts:[...result.shared],
    groups:result.groups.map(g => ({name:g.name,selections:g.selections,value:g.value,
      ...(summaries ? {median:g.median,max:g.max} : {}),
      ...(visibleDomain ? {
        offscaleBelow:g.configs.filter(c => c.value<visibleDomain[0]).length,
        offscaleAbove:g.configs.filter(c => c.value>visibleDomain[1]).length
      } : {}),
      configSD:g.configSD,seedSD:g.seedSD,eligibleCount:g.eligible.length,
      completeCount:g.complete.length,configurationCount:g.configs.length,
      excludedMetric:g.excludedMetric,excludedMatch:g.excludedMatch,
      configurations:g.configs.map(c => ({key:c.key,value:c.value,seedSD:c.seedSD,
        selectedRuns:c.selectedRuns.map(r => ({seed:r.seed,value:r[metric],run_id:r.run_id}))}))})),
    pairs:result.pairs.map(p => ({a:p.a.name,b:p.b.name,delta:p.delta,
      sharedContexts:p.keys,wins:p.wins,ties:p.ties,losses:p.losses}))
  };
}
function svgSize(svg) {
  const root = svg.match(/^<svg\b[^>]*>/)?.[0];
  if (!root) throw new Error('Shared chart did not return SVG');
  return {width:Number(root.match(/\bwidth="([^"]+)"/)[1]),
    height:Number(root.match(/\bheight="([^"]+)"/)[1])};
}
function enlarge(svg) {
  // Report-only geometric zoom: preserve every shared mark and the viewBox.
  return svg.replace(/\bwidth="([\d.]+)"/, (_,v) => `width="${2*Number(v)}"`)
    .replace(/\bheight="([\d.]+)"/, (_,v) => `height="${2*Number(v)}"`);
}
function chartDomain(svg, fallback) {
  const low = svg.match(/\bdata-domain-min="([^"]+)"/);
  const high = svg.match(/\bdata-domain-max="([^"]+)"/);
  return low && high ? [Number(low[1]),Number(high[1])] : fallback;
}
function wrap(value, maximum=55) {
  const lines = [];
  String(value).split(/\s+/).forEach(word => {
    if (!lines.length || lines.at(-1).length+word.length+1 > maximum) lines.push(word);
    else lines[lines.length-1] += ' '+word;
  });
  return lines;
}
function nested(svg,x,y) {
  return svg.replace('<svg ', `<svg x="${x}" y="${y}" `);
}
function canvas(height, body, canvasWidth=width) {
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${canvasWidth}" height="${height}" viewBox="0 0 ${canvasWidth} ${height}">`+
    `<style>text{font-family:Inter,-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;fill:${C.style.ink}}</style>`+
    `<rect width="100%" height="100%" fill="${C.style.paper}"/>${body}</svg>`;
}
const singleSpecs = [
  ['level','Resolution level','Shared non-transformer settings; transformers at L2/L3 are excluded.'],
  ['aggregation','Aggregation','Shared L4/L5 settings, available for every aggregator.'],
  ['head','Prediction head','All remaining settings matched.'],
  ['objective','Training objective','All remaining settings matched.'],
  ['mask','Tile selection','All remaining settings matched; cm9 slide coverage differs.']
];
let body = text(margin,58,'One hyperparameter at a time',40,true)+
  text(margin,101,'Test F1 for luminal A · configuration means across selected seeds',24);
const singleStats = [];
let top = 150, rowHeight = 0;
singleSpecs.forEach(([field,title,caption],i) => {
  const result = compare(dimensions[field].map(v => group(C.labels[v] || `Level ${v}`,{[field]:[v]})));
  const chart = enlarge(C.distribution({groups:result.groups,metric,width:panelWidth/2,namedGroups:true,
    pointMode:'configurations',domain:configurationDomain,
    ...(alternate ? {ticks:configurationTicks,cropPoints:true} : {}),id:`single-${field}`}));
  const visibleDomain = alternate ? chartDomain(chart,configurationDomain) : undefined;
  const h = svgSize(chart).height, x = margin + (i%2)*(panelWidth+gap);
  if (i%2===0 && i) {top += rowHeight + gap; rowHeight = 0;}
  const lines = wrap(caption,54), chartTop = top+95+lines.length*29;
  body += text(x,top+30,title,30,true);
  lines.forEach((line,j) => {body += text(x,top+65+j*29,line,24);});
  body += text(x,chartTop-20,`${result.shared.size} shared settings per value`,22)+nested(chart,x,chartTop);
  rowHeight = Math.max(rowHeight,h+chartTop-top);
  singleStats.push({field,title,caption,metric,seeds,basis:'matched',
    ...(alternate ? {axisDomain:visibleDomain,axisTicks:configurationTicks,cropPoints:true} : {}),
    ...stats(result,alternate,visibleDomain)});
});
const noteX = margin+panelWidth+gap;
body += text(noteX,top+38,'Reading the distributions',30,true);
let noteY = top+86;
[
  'Faint points: individual configuration seed means (opacity 0.22).',
  'Diamonds: group means. Whiskers: SD across configuration means.',
  'These describe variation across settings, not confidence intervals.',
  'Each panel uses its own common settings; compare within a panel.',
  alternate ? 'The shared 50-85% F1 scale crops sparse left tails.' :
    'The identical 0-1 F1 axis retains collapsed configurations.',
  ...(alternate ? ['Left-edge triangles and counts mark off-axis points.',
    'All points remain in mean, SD, median and maximum calculations.',
    'The candidate seed graph keeps its automatic zoom.'] : [])
].forEach(line => {
  wrap(line,57).forEach(part => {body += text(noteX,noteY,part,22); noteY += 31;});
  noteY += 17;
});
const singleHeight = Math.ceil(top+rowHeight+116);
body += text(margin,singleHeight-62,'Evaluation unit: slide/file. Matching configurations does not verify identical slide sets or patient disjointness.',22)+
  text(margin,singleHeight-27,`Snapshot: ${meta.generated_at || 'unspecified'} · seeds ${seeds.join(', ')}`,22);
const figures = [{name:'single-hyperparameter',title:'One hyperparameter at a time',
  caption:alternate ? 'Dots are configuration seed means. Diamonds and whiskers show group means and configuration SD. Panels share a cropped 50-85% F1 scale; left-edge triangles and counts represent points below the axis. Every configuration still contributes to mean, SD, median and maximum. The table provides summaries across configuration seed means, not individual seeds.' :
    'Configuration dots, mean diamonds and SD across configuration seed means. SD describes variation across matched settings, not seed variability or a confidence interval.',
  svg:canvas(singleHeight,body),statistics:singleStats}];

const interactionSpecs = [
  ['aggregation','objective',{level:[2,3],aggregation:['mean','max','attention']},'Objective \u00d7 aggregation at L2/L3'],
  ['aggregation','head',{level:[2,3],aggregation:['mean','max','attention']},'Head \u00d7 aggregation at L2/L3'],
  ['level','objective',{aggregation:['mean','attention']},'Level \u00d7 objective within mean/attention']
];
body = text(margin,58,'Interactions between hyperparameters',40,true)+
  text(margin,101,'Mean test F1 for luminal A · remaining settings matched across cells',24);
const interactionStats = [];
top = 150;
let firstRowHeight = 0;
if (!alternate) {
interactionSpecs.forEach(([rowField,columnField,selected,title],i) => {
  const selections = group('',selected).selections;
  const data = C.heatmapData({rows,dimensions,metric,seeds,basis:'matched',rowField,columnField,selections});
  const chartWidth = i<2 ? panelWidth : width-2*margin;
  const chart = enlarge(C.heatmap({data,width:chartWidth/2,domain:[.5,.8],id:`interaction-${i}`}));
  if (i===2) top += firstRowHeight+gap;
  const x = i===1 ? margin+panelWidth+gap : margin;
  body += text(x,top+30,title,28,true)+nested(chart,x,top+50);
  const panelHeight = 50+svgSize(chart).height;
  if (i<2) firstRowHeight = Math.max(firstRowHeight,panelHeight);
  else top += panelHeight+44;
  interactionStats.push({title,rowField,columnField,selections,metric,seeds,basis:'matched',
    rowValues:data.rowValues,columnValues:data.columnValues,values:data.values,sharedCount:data.sharedCount});
});
body += text(margin,top+4,'Evaluation unit: slide/file. cm9 at L3-L5 has different slide coverage; patient disjointness is unverified.',22);
figures.push({name:'interactions',title:'Interactions between hyperparameters',
  caption:'Cells show matched group mean F1 using the dashboard heatmap renderer. Empty or unsupported cells remain blank. Comparisons are descriptive and do not establish patient-level replication.',
  svg:canvas(Math.ceil(top+40),body),statistics:interactionStats});
} else {
  const heatWidth = 1900, cellPanelWidth = (heatWidth-2*margin-2*gap)/3;
  body = text(margin,58,'Interactions: mean, median and maximum F1',40,true)+
    text(margin,101,'Summaries across matched configuration seed means; maximum is not the best individual seed',24);
  interactionSpecs.forEach(([rowField,columnField,selected,title],i) => {
    const selections = group('',selected).selections, matrices = {};
    let firstData, height = 0;
    body += text(margin,top+30,title,30,true);
    ['mean','median','max'].forEach((statistic,j) => {
      const data = C.heatmapData({rows,dimensions,metric,seeds,basis:'matched',
        rowField,columnField,selections,statistic});
      firstData ||= data;
      matrices[statistic] = data.values;
      const chart = enlarge(C.heatmap({data,width:cellPanelWidth/2,domain:[.5,.8],
        id:`interaction-${i}-${statistic}`}));
      const x = margin+j*(cellPanelWidth+gap);
      body += text(x,top+76,{mean:'Mean',median:'Median',max:'Maximum'}[statistic],28,true)+nested(chart,x,top+96);
      height = Math.max(height,svgSize(chart).height);
    });
    interactionStats.push({title,rowField,columnField,selections,metric,seeds,basis:'matched',
      rowTitle:C.titles[rowField],columnTitle:C.titles[columnField],
      rowValues:firstData.rowValues,columnValues:firstData.columnValues,values:firstData.values,
      sharedCount:firstData.sharedCount,summaryMatrices:matrices,
      cellSummaries:firstData.groups.map(g => ({rowValue:g.rowValue,columnValue:g.columnValue,
        rowLabel:C.labels[g.rowValue] || `Level ${g.rowValue}`,
        columnLabel:C.labels[g.columnValue] || `Level ${g.columnValue}`,
        mean:g.value,median:g.median,max:g.max,configurationCount:g.configs.length}))});
    top += 96+height+42;
  });
  body += text(margin,top+4,'Evaluation unit: slide/file. cm9 at L3-L5 has different slide coverage; patient disjointness is unverified.',24);
  figures.push({name:'interactions',title:'Interactions: mean, median and maximum F1',
    caption:'Each row shows the same matched family using mean, median and maximum across retained configuration seed means. All heatmaps use the same green 0.5-0.8 scale; values beyond that range saturate in color but retain their exact printed values.',
    svg:canvas(Math.ceil(top+44),body,heatWidth),statistics:interactionStats});
}

const candidates = [
  ['ean5',2,'linear','attention'],['cm5',2,'linear','attention'],
  ['tissue',2,'mlp','attention'],['e025',3,'linear','attention'],['cm5',3,'linear','mean']
].map(([mask,level,head,aggregation]) => group(
  `${mask} · L${level} · ${C.labels[head]} · ${C.labels[aggregation]} · Regression`,
  {mask:[mask],level:[level],head:[head],aggregation:[aggregation],objective:['regression']}));
const result = compare(candidates,'available');
const chart = enlarge(C.distribution({groups:result.groups,metric,width:(width-2*margin)/2,namedGroups:true,
  pointMode:'seeds',id:'candidate-seeds'}));
const candidateHeight = Math.ceil(150+svgSize(chart).height+135);
body = text(margin,58,'Candidate configurations: seed variability',40,true)+
  text(margin,101,'Regression objective · selected candidates, not a statistically established ranking',24)+
  nested(chart,margin,145)+
  text(margin,candidateHeight-76,'Faint points: individual seeds. Diamonds: means. Whiskers: sample SD across selected seeds.',24)+
  text(margin,candidateHeight-36,'Seed variability is measured on the same slide split; it is not a confidence interval for independent cohorts.',22);
const candidateStatistics = {metric,seeds,basis:'available',...stats(result,false)};
if (alternate) candidateStatistics.groups.forEach((g,i) => {
  const values = result.groups[i].configs.flatMap(c => c.selectedRuns.map(r => r[metric])).filter(Number.isFinite);
  g.seedMedian = C.median(values);
  g.seedMax = values.length ? Math.max(...values) : null;
  g.seedCount = values.length;
});
if (alternate) candidateStatistics.axisDomain = 'auto';
figures.push({name:'candidate-seeds',title:'Candidate configurations: seed variability',
  caption:'Individual seed F1 scores with means and sample SD. Candidates are fixed to the five configurations discussed in the comparison document; test-based selection remains exploratory.',
  svg:canvas(candidateHeight,body),statistics:candidateStatistics});
if (alternate) {
  const result = compare(dimensions.objective.map(v => group(C.labels[v],{objective:[v]})));
  const chart = enlarge(C.distribution({groups:result.groups,metric,width:(width-2*margin)/2,
    namedGroups:true,pointMode:'configurations',domain:[.5,.85],ticks:objectiveTicks,
    cropPoints:true,id:'objective-summary'}));
  const visibleDomain = chartDomain(chart,[.5,.85]);
  const height = Math.ceil(145+svgSize(chart).height+110);
  body = text(margin,58,'Training objective: configuration mean F1',40,true)+
    text(margin,101,`${result.shared.size} shared settings per objective · three seeds averaged within each configuration`,24)+
    nested(chart,margin,145)+
    text(margin,height-66,'Faint points: configuration seed means. Diamonds: group means. Whiskers: configuration SD.',24)+
    text(margin,height-26,'Left-edge triangles/counts represent cropped points; all configurations still contribute to every statistic.',22);
  figures.push({name:'objective-summary',title:'Training objective: configuration mean F1',
    caption:'Broad objective comparison across all shared remaining settings on the same cropped 50-85% F1 scale. Left-edge triangles/counts represent points below the axis. Every configuration remains in the mean, SD, median and maximum. Only the mean is marked; the table provides all three summaries of configuration seed means.',
    svg:canvas(height,body),statistics:{metric,seeds,basis:'matched',axisDomain:visibleDomain,
      axisTicks:objectiveTicks,cropPoints:true,...stats(result,true,visibleDomain)}});
}
process.stdout.write(JSON.stringify({figures,style:C.style}));
"""


class _SweepData(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.active = False
        self.chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "script" and dict(attrs).get("id") == "sweep-data":
            self.active = True

    def handle_data(self, data: str) -> None:
        if self.active:
            self.chunks.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self.active = False


def read_snapshot(input_path: Path) -> dict:
    """Read either the portable HTML or either supported JSON payload shape."""
    source = input_path.read_text()
    if source.lstrip().startswith("<"):
        parser = _SweepData()
        parser.feed(source)
        if not parser.chunks:
            raise ValueError("Input HTML has no script with id='sweep-data'")
        source = "".join(parser.chunks)
    data = json.loads(source)
    if "rows" not in data and "columns" in data and "values" in data:
        columns = data["columns"]
        data["rows"] = [dict(zip(columns, row, strict=True)) for row in data["values"]]
    if not data.get("rows") or not data.get("meta", {}).get("dimensions"):
        raise ValueError("Snapshot must contain nonempty rows and meta.dimensions")
    if not data["meta"].get("seeds"):
        raise ValueError("Snapshot must declare selected seeds in meta.seeds")
    return {"meta": data["meta"], "rows": data["rows"]}


def _browser_path(browser: str | None) -> str:
    candidates = [browser] if browser else [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "google-chrome", "google-chrome-stable", "chromium", "chromium-browser",
    ]
    for candidate in candidates:
        found = shutil.which(candidate) if candidate else None
        if found:
            return found
    raise FileNotFoundError("Chrome/Chromium is unavailable; use --browser PATH or --svg-only")


def _svg_size(svg: str) -> tuple[int, int]:
    root = re.match(r"<svg\b[^>]*>", svg)
    if not root:
        raise ValueError("Generated chart is not SVG")
    width = re.search(r'\bwidth="([^"]+)"', root.group())
    height = re.search(r'\bheight="([^"]+)"', root.group())
    if not width or not height:
        raise ValueError("Generated SVG has no width/height")
    return round(float(width[1])), round(float(height[1]))


def _summary_tables(figure: dict) -> str:
    """Format shared-engine summaries, keeping configuration and seed units explicit."""
    def number(value: float | None) -> str:
        return "—" if value is None else f"{value:.4f}"

    def table(headers: list[str], rows: list[list[str]], caption: str) -> str:
        heading = "".join(f"<th scope='col'>{html.escape(cell)}</th>" for cell in headers)
        body = "".join(
            "<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in row) + "</tr>"
            for row in rows
        )
        return (
            f"<table><caption>{html.escape(caption)}</caption>"
            f"<thead><tr>{heading}</tr></thead><tbody>{body}</tbody></table>"
        )

    statistics = figure["statistics"]
    configuration_caption = "Mean, median and maximum across retained configuration seed means."
    if figure["name"] == "single-hyperparameter":
        rows = [
            [panel["title"], group["name"], number(group["value"]),
             number(group["median"]), number(group["max"])]
            for panel in statistics for group in panel["groups"]
        ]
        return table(["Hyperparameter", "Value", "Mean F1", "Median F1", "Max F1"],
                     rows, configuration_caption)
    if figure["name"] == "interactions":
        sections = []
        for comparison in statistics:
            rows = [
                [cell["rowLabel"], cell["columnLabel"], number(cell["mean"]),
                 number(cell["median"]), number(cell["max"])]
                for cell in comparison["cellSummaries"]
            ]
            sections.append(
                f"<h3>{html.escape(comparison['title'])}</h3>" + table(
                    [comparison["rowTitle"], comparison["columnTitle"],
                     "Mean F1", "Median F1", "Max F1"], rows, configuration_caption)
            )
        return "".join(sections)
    if figure["name"] == "candidate-seeds":
        rows = [
            [group["name"], f"{number(group['value'])} ± {number(group['seedSD'])}",
             number(group["seedMedian"]), number(group["seedMax"])]
            for group in statistics["groups"]
        ]
        return table(["Configuration", "Mean F1 ± seed SD", "Median seed F1", "Max seed F1"],
                     rows, "Each row summarizes selected individual seeds within one configuration.")
    rows = [
        [group["name"], number(group["value"]), number(group["median"]), number(group["max"])]
        for group in statistics["groups"]
    ]
    return table(["Objective", "Mean F1", "Median F1", "Max F1"], rows, configuration_caption)


def build_figures(
    input_path: Path,
    output_dir: Path,
    browser: str | None = None,
    svg_only: bool = False,
    summary: str = "mean",
) -> dict:
    """Write SVG/PNG figures, a portable gallery and reproduction details."""
    if summary not in {"mean", "mean-median-max"}:
        raise ValueError("summary must be 'mean' or 'mean-median-max'")
    input_path, output_dir = Path(input_path).resolve(), Path(output_dir).resolve()
    payload = read_snapshot(input_path)
    node = shutil.which("node")
    if not node:
        raise FileNotFoundError("Node is required to use the shared dashboard renderer")
    browser_path = None if svg_only else _browser_path(browser)
    rendered = subprocess.run(
        [node, "-e", NODE_DRIVER, str(CHARTS)],
        input=json.dumps({**payload, "summary": summary}, allow_nan=False), text=True,
        capture_output=True, check=True, timeout=60,
    )
    result = json.loads(rendered.stdout)
    figures, chart_style = result["figures"], result["style"]
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source": str(input_path),
        "source_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "source_generated_at": payload["meta"].get("generated_at"),
        "rendered_at": datetime.now(UTC).isoformat(),
        "renderer": str(CHARTS),
        "renderer_sha256": hashlib.sha256(CHARTS.read_bytes()).hexdigest(),
        "exporter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "node_version": subprocess.check_output([node, "--version"], text=True).strip(),
        "png_scale_factor": None if svg_only else 2,
        "summary": summary,
        "report_chart_zoom": 2,
        "chart_style": chart_style,
        "figures": [],
    }
    gallery = []
    with tempfile.TemporaryDirectory(prefix="mammaprint-comparison-") as temporary:
        temporary_path = Path(temporary)
        for figure in figures:
            svg = figure.pop("svg")
            width, height = _svg_size(svg)
            svg_path = output_dir / f"{figure['name']}.svg"
            svg_path.write_text(svg + "\n")
            files = {"svg": svg_path.name}
            if browser_path:
                page = temporary_path / f"{figure['name']}.html"
                page.write_text(
                    '<!doctype html><meta charset="utf-8"><style>'
                    f"html,body{{margin:0;width:{width}px;height:{height}px;overflow:hidden}}"
                    f"svg{{display:block}}</style>{svg}"
                )
                png_path = output_dir / f"{figure['name']}.png"
                subprocess.run(
                    [browser_path, "--headless=new", "--no-first-run",
                     "--no-default-browser-check", "--disable-background-networking",
                     "--disable-extensions", "--disable-component-update", "--hide-scrollbars",
                     "--run-all-compositor-stages-before-draw", "--force-device-scale-factor=2",
                     f"--user-data-dir={temporary_path / 'browser-profile'}",
                     f"--window-size={width},{height}", f"--screenshot={png_path}", page.as_uri()],
                    capture_output=True, text=True, check=True, timeout=60,
                )
                if not png_path.is_file():
                    raise RuntimeError(f"Browser did not create {png_path}")
                files["png"] = png_path.name
            figure.update(width=width, height=height, files=files)
            manifest["figures"].append(figure)
            gallery.append(
                f"<section><h2>{html.escape(figure['title'])}</h2>{svg}"
                f"<p>{html.escape(figure['caption'])}</p>"
                + (_summary_tables(figure) if summary == "mean-median-max" else "")
                + "</section>"
            )
    (output_dir / "comparison-figures.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<title>MammaPrint sweep comparison figures</title><style>'
        'body{margin:28px auto;padding:0 24px;max-width:1600px;'
        f"color:{chart_style['ink']};background:{chart_style['paper']};"
        'font:16px/1.6 Inter,-apple-system,sans-serif}'
        'section{margin:36px 0}svg{display:block;width:100%;height:auto}'
        f"p{{max-width:1000px;color:{chart_style['muted']}}}"
        + (f"table{{border-collapse:collapse;width:100%;margin:20px 0 36px;background:white}}"
           f"th,td{{padding:9px 12px;text-align:left;border-bottom:1px solid {chart_style['line']}}}"
           f"caption{{text-align:left;color:{chart_style['muted']};padding:8px 0}}"
           if summary == "mean-median-max" else "")
        + '</style><h1>Sweep comparison figures</h1>'
        f"<p>Summary: {html.escape(summary)}. Source snapshot: "
        f"{html.escape(str(manifest['source_generated_at']))}.<br>"
        f"Source SHA-256: {manifest['source_sha256']}</p>"
        + "\n".join(gallery) + "</html>\n"
    )
    (output_dir / "comparison-manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Portable dashboard HTML or snapshot JSON")
    parser.add_argument("--output-dir", type=Path, help="Default: comparison-figures beside INPUT; alternate summaries use comparison-figures-mean-median-max")
    parser.add_argument("--browser", help="Path to Chrome/Chromium for local PNG screenshots")
    parser.add_argument("--svg-only", action="store_true", help="Write SVGs/gallery/manifest without a browser")
    parser.add_argument("--summary", choices=["mean", "mean-median-max"], default="mean",
                        help="Add mean/median/max tables and heatmaps; point plots retain mean markers, SD bars and faint points")
    args = parser.parse_args()
    directory = "comparison-figures" if args.summary == "mean" else "comparison-figures-mean-median-max"
    output_dir = args.output_dir or args.input.parent / directory
    manifest = build_figures(args.input, output_dir, args.browser, args.svg_only, args.summary)
    print(f"Comparison figures: {output_dir.resolve()}")
    print(f"Source snapshot: {manifest['source_generated_at']}")


if __name__ == "__main__":
    main()
