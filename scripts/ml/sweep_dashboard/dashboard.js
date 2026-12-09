(() => {
  'use strict';
  const data = JSON.parse(document.getElementById('sweep-data').textContent);
  const meta = data.meta;
  const rows = data.values.map(values => Object.fromEntries(data.columns.map((key,i)=>[key,values[i]])));
  const $ = id => document.getElementById(id);
  const escape = value => String(value).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const charts = globalThis.SweepCharts;
  const {fields, titles, labels, colors} = charts;
  const validation = Boolean(data.validation);
  const higher = () => !['mse','mae'].includes(state.metric);
  const display = (value, digits=2) => value === null || !Number.isFinite(value) ? '—' : higher() ? `${(100*value).toFixed(digits)}%` : value.toFixed(4);
  const difference = value => value === null ? '—' : `${value >= 0 ? '+' : '−'}${Math.abs(value * (higher()?100:1)).toFixed(higher()?2:4)}${higher()?' pp':''}`;
  const letter = i => String.fromCharCode(65+i);
  function group(name, selections={}) {
    return {name, selections:Object.fromEntries(fields.map(f => [f, selections[f] || [...meta.dimensions[f]]]))};
  }
  const presets = {
    levels:() => [group('Level 2',{level:[2]}),group('Level 3',{level:[3]})],
    heads:() => [group('Linear',{head:['linear']}),group('MLP',{head:['mlp']})],
    aggregation:() => meta.dimensions.aggregation.map(x => group(labels[x],{aggregation:[x]})),
    masks:() => meta.dimensions.mask.map(x => group(labels[x],{mask:[x]})),
    objectives:() => meta.dimensions.objective.map(x => group(labels[x],{objective:[x]}))
  };
  const defaults = () => ({metric:validation?'validation_f1':'f1', basis:'matched', seeds:[0,1,2], groups:presets.levels(), heatmapRows:'aggregation', heatmapColumns:'objective'});
  let state = defaults();
  let current = [], pairs = [], page = 0, contextFields = [];
  function restore(saved) {
    if(!saved || !Array.isArray(saved.groups) || saved.groups.length < 2 || saved.groups.length > 6) return;
    if(!(validation?['validation_f1']:['f1','precision','recall','specificity','accuracy','auroc','mse','mae']).includes(saved.metric)) return;
    if(!['matched','available'].includes(saved.basis)) return;
    if(!Array.isArray(saved.seeds) || saved.seeds.some(s => !meta.seeds.includes(s)) || (validation&&new Set(saved.seeds).size!==3)) return;
    const groups = saved.groups.map(g => {
      if(typeof g.name !== 'string' || !g.selections) throw new Error('Invalid group');
      for(const f of fields) if(!Array.isArray(g.selections[f]) || g.selections[f].some(v => !meta.dimensions[f].includes(v))) throw new Error('Invalid selection');
      return group(g.name.slice(0,60),Object.fromEntries(fields.map(f => [f,[...new Set(g.selections[f])]])));
    });
    const heatmapRows=fields.includes(saved.heatmapRows)?saved.heatmapRows:'aggregation';
    const heatmapColumns=fields.includes(saved.heatmapColumns)&&saved.heatmapColumns!==heatmapRows?saved.heatmapColumns:heatmapRows==='objective'?'aggregation':'objective';
    state = {metric:saved.metric,basis:saved.basis,seeds:[...new Set(saved.seeds)].sort(),groups,heatmapRows,heatmapColumns};
  }
  try {
    const hash = location.hash.startsWith('#view=') ? JSON.parse(decodeURIComponent(location.hash.slice(6))) : null;
    restore(hash || JSON.parse($('initial-view').textContent));
  } catch { $('feedback').textContent = 'Saved view could not be read; showing the default comparison.'; }

  function filterSummary(g,f) {
    const values = g.selections[f];
    return !values.length ? 'None selected' : values.length === meta.dimensions[f].length ? `All ${meta.dimensions[f].length}` : values.map(x=>labels[x] || `Level ${x}`).join(', ');
  }
  function renderGroups() {
    $('metric').value=state.metric; $('basis').value=state.basis;
    document.querySelectorAll('.seeds input').forEach(el=>el.checked=state.seeds.includes(Number(el.value)));
    $('groups').innerHTML = state.groups.map((g,i)=>`<article class="group" style="--group-color:${colors[i]}">
      <div class="group-header"><span class="group-letter">${letter(i)}</span><input class="group-name" data-group-name="${i}" value="${escape(g.name)}" maxlength="60" aria-label="Group ${letter(i)} name"><button class="remove-group" data-remove="${i}" aria-label="Remove group ${letter(i)}" ${state.groups.length===2?'disabled':''}>×</button></div>
      ${fields.map(f=>`<div class="filter-row"><span class="filter-label">${titles[f]}</span><details class="filter" data-group="${i}" data-field="${f}"><summary aria-label="${letter(i)} ${titles[f]}"><span>${escape(filterSummary(g,f))}</span></summary><div class="filter-options"><button data-select="all" data-group="${i}" data-field="${f}">All</button><button data-select="none" data-group="${i}" data-field="${f}">None</button>${meta.dimensions[f].map((v,j)=>`<label><input type="checkbox" data-group="${i}" data-field="${f}" data-option="${j}" ${g.selections[f].includes(v)?'checked':''}>${escape(labels[v] || `Level ${v}`)}</label>`).join('')}</div></details></div>`).join('')}
      <div class="group-count" id="group-count-${i}"></div></article>`).join('');
    $('add-group').disabled=state.groups.length>=6;
  }

  function calculate() {
    const result=charts.compare({rows,dimensions:meta.dimensions,...state});
    current=result.groups;
    pairs=result.pairs;
    contextFields=result.contextFields;
    return result;
  }

  function renderResults() {
    const {shared,groups}=calculate();
    const matched=state.basis==='matched';
    const averaged=contextFields.map(f=>titles[f].toLowerCase()).join(', ') || 'no remaining dimensions';
    $('coverage').innerHTML = matched ? `<strong>${shared.size} shared settings</strong> · ${state.seeds.length} seed${state.seeds.length===1?'':'s'} per configuration · Matched across ${escape(averaged)}.` : '<strong>All available settings.</strong> Each group uses its own configurations; differences may also reflect uneven parameter coverage.';
    const warnings=[];
    if(!state.seeds.length)warnings.push('Select at least one seed.');
    if(groups.some(g=>!g.eligible.length))warnings.push('A group has no eligible configurations. Level 2 and 3 transformers are excluded from this snapshot.');
    if(groups.some(g=>g.excludedMetric))warnings.push(`Missing selected metric or seed: ${groups.filter(g=>g.excludedMetric).map(g=>`${letter(g.index)} excludes ${g.excludedMetric}`).join('; ')} configurations. Missing metrics are never treated as zero.`);
    if(groups.some(g=>g.excludedMatch))warnings.push(`Outside the shared settings: ${groups.filter(g=>g.excludedMatch).map(g=>`${letter(g.index)} excludes ${g.excludedMatch}`).join('; ')} configurations.`);
    if(matched&&!shared.size)warnings.push('No matching settings remain. Broaden the selections or choose another metric.');
    if(!matched)warnings.push('This view does not control for different parameter mixes. Use matching settings to isolate the selected contrast.');
    $('selection-warning').hidden=!warnings.length;
    $('selection-warning').textContent=warnings.join(' ');
    $('result-cards').innerHTML=groups.map((g,i)=>{
      const delta=i&&g.value!==null&&groups[0].value!==null?g.value-groups[0].value:null;
      const favorable=delta!==null&&(higher()?delta>=0:delta<=0);
      return `<article class="result-card" style="--group-color:${colors[i]}"><div class="result-title"><span class="color-dot"></span>${letter(i)} · ${escape(g.name)}</div><div class="result-number">${display(g.value)}</div><div class="result-subtitle">${g.configs.length} configurations · ${g.configs.length*state.seeds.length} runs<br>Configuration SD ${display(g.configSD)} · Seed SD ${display(g.seedSD)}</div><div class="result-delta ${i&&!favorable?'negative':''}">${i?`${difference(delta)} vs A`:`${escape(labels[state.metric])} · ${higher()?'higher':'lower'} is better`}</div></article>`;
    }).join('');
    groups.forEach(g=>$(`group-count-${g.index}`).textContent=`${g.configs.length} used / ${g.eligible.length} eligible configurations${g.excludedMetric?` · ${g.excludedMetric} missing metric/seed`:''}`);
    drawChart();
    renderHeatmapControls();
    drawHeatmap();
    $('pair-summary').innerHTML=`<table class="pair-table"><thead><tr><th>Comparison</th><th>Difference</th><th>${matched?'Matched settings':'Shared settings'}</th><th>Second group wins / ties / loses</th></tr></thead><tbody>${pairs.map(p=>`<tr><td>${letter(p.b.index)} − ${letter(p.a.index)} <span class="fine-print">${escape(p.b.name)} vs ${escape(p.a.name)}</span></td><td class="${p.delta!==null&&(higher()?p.delta>=0:p.delta<=0)?'positive':'negative'}">${difference(p.delta)}</td><td>${matched?p.keys.length:'Not paired'}</td><td>${matched&&p.keys.length?`<span class="wins"><span class="winbar"><span style="width:${100*p.wins/p.keys.length}%;background:${colors[p.b.index]}"></span><span style="width:${100*p.ties/p.keys.length}%;background:#c8d0ca"></span><span style="width:${100*p.losses/p.keys.length}%;background:${colors[p.a.index]}"></span></span>${p.wins} / ${p.ties} / ${p.losses}</span>`:'—'}</td></tr>`).join('')}</tbody></table>`;
    $('detail-count').textContent=`${groups.reduce((n,g)=>n+g.configs.length,0)} group–configuration entries`;
    page=0;renderTable();
    try { if(window===window.top)history.replaceState(null,'',`#view=${encodeURIComponent(JSON.stringify(state))}`); } catch { /* Embedded previews may disallow history changes. */ }
  }

  function drawChart() {
    const container=$('performance-chart');
    container.innerHTML=charts.distribution({groups:current,metric:state.metric,width:Math.max(280,container.clientWidth)});
  }

  function renderHeatmapControls() {
    for(const [id,value,other] of [['heatmap-rows',state.heatmapRows,state.heatmapColumns],['heatmap-columns',state.heatmapColumns,state.heatmapRows]]) {
      $(id).innerHTML=fields.map(f=>`<option value="${f}" ${f===value?'selected':''} ${f===other?'disabled':''}>${titles[f]}</option>`).join('');
    }
  }

  function drawHeatmap() {
    const selected=new Map();
    current.forEach(g=>g.configs.forEach(c=>c.selectedRuns.forEach(r=>selected.set(r.run_id,r))));
    const dimensions=Object.fromEntries(fields.map(f=>[f,meta.dimensions[f].filter(v=>state.groups.some(g=>g.selections[f].includes(v)))]));
    const data=charts.heatmapData({rows:[...selected.values()],dimensions,metric:state.metric,seeds:state.seeds,basis:state.basis,rowField:state.heatmapRows,columnField:state.heatmapColumns});
    const values=data.values.flat().filter(Number.isFinite);
    const container=$('interaction-chart');
    container.innerHTML=charts.heatmap({data,width:Math.max(640,container.clientWidth),domain:values.length?[Math.min(...values),Math.max(...values)]:undefined});
    $('heatmap-coverage').textContent=values.length?`Cells use the selected comparison groups. ${state.basis==='matched'?`${data.sharedCount} shared settings per populated cell; remaining parameters are matched.`:'All available configurations are averaged within each cell.'} Missing combinations are blank. Colors show ${labels[state.metric].toLowerCase()}.`:'No results for the selected heatmap dimensions.';
  }

  function filteredDetails() {
    const query=$('table-search').value.trim().toLowerCase();
    let entries=current.flatMap(g=>g.configs.map(c=>({g,c})));
    if(query)entries=entries.filter(({g,c})=>[g.name,...fields.map(f=>`${c[f]} ${labels[c[f]]||''}`),...c.selectedRuns.map(r=>r.run_id)].join(' ').toLowerCase().includes(query));
    const sort=$('table-sort').value;
    entries.sort((a,b)=>sort==='settings'?a.c.key.localeCompare(b.c.key):((sort==='best')==higher()?b.c.value-a.c.value:a.c.value-b.c.value));
    return entries;
  }
  function renderTable() {
    const entries=filteredDetails(),pages=Math.max(1,Math.ceil(entries.length/25));page=Math.max(0,Math.min(page,pages-1));
    $('configuration-table').innerHTML=entries.slice(page*25,(page+1)*25).map(({g,c})=>`<tr><td><span class="color-dot" style="--group-color:${colors[g.index]}"></span> ${letter(g.index)}</td><td>${c.level}</td><td>${escape(labels[c.head])}</td><td>${escape(labels[c.aggregation])}</td><td>${escape(labels[c.mask])}</td><td>${escape(labels[c.objective])}</td><td>${display(c.value)}</td><td>${display(c.seedSD)}</td><td>${c.selectedRuns.map(r=>`<a href="${escape(r.mlflow_url)}" target="_blank" rel="noopener noreferrer" title="${escape(r.run_id)}">s${r.seed}</a>`).join(' ')}</td></tr>`).join('') || '<tr><td colspan="9">No matching configurations.</td></tr>';
    $('page-label').textContent=`${entries.length? page*25+1:0}–${Math.min(entries.length,(page+1)*25)} of ${entries.length}`;
    $('prev-page').disabled=page===0;$('next-page').disabled=page>=pages-1;
  }
  function csv(data) {
    if(!data.length)return '';
    const columns=Object.keys(data[0]);
    const cell=x=>{
      const value=typeof x==='string'&&/^[\s]*[=+@-]/.test(x)?`'${x}`:String(x??'');
      return `"${value.replaceAll('"','""')}"`;
    };
    return [columns.map(cell).join(','),...data.map(row=>columns.map(c=>cell(row[c])).join(','))].join('\r\n');
  }
  function download(content,name,type) {
    const url=URL.createObjectURL(new Blob([content],{type})),a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),2000);
    $('feedback').textContent=`Saved ${name}`;
  }

  $('groups').addEventListener('change',event=>{
    const el=event.target;
    if(el.dataset.groupName!==undefined){state.groups[Number(el.dataset.groupName)].name=el.value || 'Untitled group';renderResults();return;}
    if(el.dataset.option===undefined)return;
    const i=Number(el.dataset.group),f=el.dataset.field,v=meta.dimensions[f][Number(el.dataset.option)],values=state.groups[i].selections[f];
    state.groups[i].selections[f]=el.checked?[...new Set([...values,v])]:values.filter(x=>x!==v);
    el.closest('details').querySelector('summary span').textContent=filterSummary(state.groups[i],f);renderResults();
  });
  $('groups').addEventListener('click',event=>{
    const remove=event.target.closest('[data-remove]');
    if(remove&&state.groups.length>2){state.groups.splice(Number(remove.dataset.remove),1);renderGroups();renderResults();return;}
    const select=event.target.closest('[data-select]');
    if(select){const i=Number(select.dataset.group),f=select.dataset.field;state.groups[i].selections[f]=select.dataset.select==='all'?[...meta.dimensions[f]]:[];const details=select.closest('details');details.querySelector('summary span').textContent=filterSummary(state.groups[i],f);details.querySelectorAll('input').forEach(x=>x.checked=select.dataset.select==='all');renderResults();}
  });
  document.addEventListener('click',event=>document.querySelectorAll('details.filter[open]').forEach(el=>{if(!el.contains(event.target))el.open=false;}));
  $('heatmap-rows').addEventListener('change',()=>{state.heatmapRows=$('heatmap-rows').value;renderHeatmapControls();drawHeatmap();});
  $('heatmap-columns').addEventListener('change',()=>{state.heatmapColumns=$('heatmap-columns').value;renderHeatmapControls();drawHeatmap();});
  $('metric').addEventListener('change',()=>{state.metric=$('metric').value;renderResults();});
  $('basis').addEventListener('change',()=>{state.basis=$('basis').value;renderResults();});
  document.querySelector('.seeds').addEventListener('change',()=>{state.seeds=[...document.querySelectorAll('.seeds input:checked')].map(x=>Number(x.value));renderResults();});
  document.querySelector('.presets').addEventListener('click',event=>{const key=event.target.dataset.preset;if(presets[key]){state.groups=presets[key]();renderGroups();renderResults();}});
  $('reset').addEventListener('click',()=>{state=defaults();renderGroups();renderResults();});
  $('add-group').addEventListener('click',()=>{if(state.groups.length<6){state.groups.push(group(`Group ${letter(state.groups.length)}`));renderGroups();renderResults();}});
  $('table-search').addEventListener('input',()=>{page=0;renderTable();});
  $('table-sort').addEventListener('change',()=>{page=0;renderTable();});
  $('prev-page').addEventListener('click',()=>{page--;renderTable();});$('next-page').addEventListener('click',()=>{page++;renderTable();});
  $('download-data').addEventListener('click',()=>download(csv(rows),'mammaprint-sweep-runs.csv','text/csv;charset=utf-8'));
  $('download-selected').addEventListener('click',()=>{
    const seen=new Set(),selected=filteredDetails().flatMap(({c})=>c.selectedRuns).filter(r=>{if(seen.has(r.run_id))return false;seen.add(r.run_id);return true;});
    download(csv(selected),'mammaprint-selected-runs.csv','text/csv;charset=utf-8');
  });
  $('download-comparison').addEventListener('click',()=>download(csv(current.map(g=>({
    group:letter(g.index),name:g.name,metric:state.metric,basis:state.basis,seeds:state.seeds.join('|'),
    ...Object.fromEntries(fields.map(f=>[f,g.selections[f].join('|')])),
    mean:g.value,configuration_sd:g.configSD,pooled_seed_sd:g.seedSD,configurations:g.configs.length,
    runs:g.configs.length*state.seeds.length,matched_settings:state.basis==='matched'?g.blocks.size:null,
    excluded_missing_metric_or_seed:g.excludedMetric,excluded_nonmatching:g.excludedMatch,
    difference_vs_a:g.value!==null&&current[0].value!==null?g.value-current[0].value:null,snapshot:meta.generated_at
  }))),'mammaprint-comparison.csv','text/csv;charset=utf-8'));
  $('share-view').addEventListener('click',()=>{
    const doc=document.documentElement.cloneNode(true);doc.querySelector('#initial-view').textContent=JSON.stringify(state).replaceAll('<','\\u003c');
    download('<!doctype html>\n'+doc.outerHTML,'mammaprint-comparison.html','text/html;charset=utf-8');
  });
  $('snapshot-date').textContent=`Snapshot · ${new Date(meta.generated_at).toLocaleDateString('en-GB',{day:'numeric',month:'short',year:'numeric',timeZone:'UTC'})}`;
  $('scope-count').textContent=`${meta.run_count.toLocaleString()} runs / ${meta.configuration_count} configurations`;
  $('provenance').textContent=`Snapshot ${meta.generated_at} · MLflow experiment ${meta.experiment_id} · One canonical scored attempt per configuration and seed. Exclusions are based on level and aggregation, not hardware allocation. CSV SHA-256: ${meta.csv_sha256}`;
  if(validation){
    document.title='MammaPrint · Validation sweep';
    document.querySelector('.intro h1').textContent='MammaPrint validation sweep';
    document.querySelector('.intro .eyebrow').hidden=true;
    document.querySelector('.intro .lede').textContent='Rank configurations by validation F1 or compare groups across the sweep.';
    document.querySelector('.seeds').hidden=true;
    $('metric').replaceChildren(new Option('Validation F1','validation_f1'));
    $('chart-method').textContent='SD shows variation among configurations. Masks and levels can change which slides enter validation.';
    $('evidence-method').textContent='Group differences and win counts refer to matched configurations. Patient-bootstrap intervals appear under one-factor comparisons when all six runs have verified predictions.';
    const label=document.createElement('label');
    label.textContent='Group by ';
    const selector=document.createElement('select');
    selector.append(new Option('Choose a setting',''));
    fields.forEach(field=>selector.append(new Option(titles[field],field)));
    selector.addEventListener('change',()=>{
      const field=selector.value;
      if(!field)return;
      state.groups=meta.dimensions[field].map(value=>group(labels[value]||`Level ${value}`,{[field]:[value]}));
      selector.value='';
      renderGroups();renderResults();
    });
    label.append(selector);
    document.querySelector('.toolbar:has(#metric)').append(label);
  }
  renderGroups();renderResults();
  if(typeof ResizeObserver!=='undefined')new ResizeObserver(()=>{drawChart();drawHeatmap();}).observe($('performance-chart'));
})();
