'use strict';

// Integration check for an already-generated report; intercept every HTTP request.
// Usage: node tests/ml/check_bucket_report.cjs /absolute/path/to/index.html
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');

async function main() {
  if (!process.argv[2]) throw new Error('Supply a generated index.html path');
  const file = path.resolve(process.argv[2]);
  const output = path.dirname(file);
  const channel = process.env.CHROME_CHANNEL || 'chrome';
  const browser = await chromium.launch({headless:true, ...(channel === 'chromium' ? {} : {channel})});
  try {
    const context = await browser.newContext({viewport:{width:1280,height:1000}, reducedMotion:'reduce'});
    const requests = [];
    await context.route('**/*', route => {
      if (/^https?:/.test(route.request().url())) {
        requests.push(route.request().url());
        return route.fulfill({status:200,contentType:'text/html',body:'<title>External target intercepted locally</title>'});
      }
      return route.continue();
    });
    const errors = [];
    const page = await context.newPage();
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(pathToFileURL(file).href);
    const data = await page.locator('#bucket-data').evaluate(node => JSON.parse(node.textContent));
    assert.equal(await page.title(), data.config.title);
    assert.equal(await page.locator('#selected-section').isVisible(), data.selected_cases.length > 0);
    assert.equal(await page.locator('#selected-list li').count(), data.selected_cases.length);
    for (let i = 0; i < data.selected_cases.length; i++) {
      const item = page.locator('#selected-list li').nth(i);
      assert((await item.textContent()).includes(data.selected_cases[i].note));
    }
    assert.equal(await page.evaluate(() => window.injected), undefined);
    const states = [];
    for (const grouping of ['index','error']) {
      await page.locator('#grouping').selectOption(grouping);
      assert.equal(await page.locator('.slide-table tbody tr').count(), data.cases.length);
      const group = data.groups[grouping];
      assert.equal(await page.locator('#index-key').isVisible(), grouping === 'index');
      assert.equal(await page.locator('#axis-description').textContent(), 'X: ' + group.x_label + ' · Y: ' + group.y_label);
      for (const metric of ['count','mae']) {
        await page.locator('#measure').selectOption(metric);
        assert.equal(await page.locator('.heat-cell').count(), group.cells.length);
        const selected = group.cells.find(cell => cell.count > 0);
        const cell = page.locator('button[data-bucket-id="' + selected.id + '"]');
        assert.equal(await cell.textContent(), metric === 'count' ? String(selected.count) : selected.mae.toFixed(4));
        assert.equal(await page.locator('.matrix tbody tr').first().locator('th').textContent(), group.y.at(-1));
        await cell.hover();
        const tooltip = await page.locator('#tooltip').textContent();
        assert(tooltip.includes(selected.count + ' / ' + data.cases.length));
        assert(tooltip.includes(selected.mae.toFixed(4)));
        assert(!/\d\.\d{8,}/.test(tooltip));
        if (grouping === 'index' && metric === 'count') await chartScreenshot();
        await cell.click();
        const summary = page.locator('#bucket-' + selected.id + ' > summary');
        await page.waitForFunction(id => {
          const node = document.getElementById('bucket-' + id);
          const box = node.querySelector('summary').getBoundingClientRect();
          return node.open && box.top >= -1 && box.top < 150;
        }, selected.id);
        assert(await summary.evaluate(node => node === document.activeElement));
        assert(await summary.evaluate(node => node.classList.contains('bucket-highlight')));
        const links = await page.locator('.slide-table a').evaluateAll(nodes => nodes.map(node => ({slide:node.closest('tr').dataset.slideId,href:node.getAttribute('href')})));
        const lookup = new Map(data.cases.map(item => [item.slide_id,item.viewer_url]));
        for (const item of links) assert.equal(item.href, lookup.get(item.slide));
        states.push({grouping,metric,slide_count:data.cases.length,hover:true,focus:true,scroll:true,highlight:true,links_preserved:true});
      }
      await page.locator('#measure').selectOption('count');
      const allowedWidths = await page.locator('#bucket-width option:not(:disabled)').evaluateAll(options => options.map(option => option.value));
      for (const width of allowedWidths.slice(1)) {
        await page.locator('#bucket-width').selectOption(width);
        const regroupedIds = await page.locator('.slide-table tbody tr').evaluateAll(rows => rows.map(row => row.dataset.slideId).sort());
        assert.deepEqual(regroupedIds, data.cases.map(item => item.slide_id).sort());
        const values = (await page.locator('.heat-cell').allTextContents()).map(Number);
        assert.equal(values.reduce((sum, count) => sum + count, 0), data.cases.length);
        assert.equal(values.length, await page.locator('#bucket-list details').count());
      }
      await page.locator('#bucket-width').selectOption('default');
      assert.equal(await page.locator('.heat-cell').count(), group.cells.length);
    }
    // Native keyboard activation also works for empty buckets.
    await page.locator('#grouping').selectOption('index');
    const empty = data.groups.index.cells.find(cell => !cell.count);
    if (empty) {
      const cell = page.locator('button[data-bucket-id="' + empty.id + '"]');
      await cell.focus();
      await cell.press('Enter');
      assert(await page.locator('#bucket-' + empty.id).evaluate(node => node.open));
      assert((await page.locator('#bucket-' + empty.id).textContent()).includes('No slides in this bucket.'));
    }
    await page.emulateMedia({reducedMotion:'no-preference'});
    const target = data.groups.index.cells.find(cell => cell.count);
    const button = page.locator('button[data-bucket-id="' + target.id + '"]');
    await button.hover();
    await button.click();
    await page.waitForFunction(id => {
      const summary = document.getElementById('bucket-' + id).querySelector('summary');
      const box = summary.getBoundingClientRect();
      return box.top >= -1 && box.top < 150 && summary.classList.contains('bucket-highlight');
    }, target.id);
    await page.screenshot({path:path.join(output,'browser-highlight.png')});
    await page.waitForFunction(() => !document.querySelector('.bucket-highlight'), null, {timeout:5000});
    assert.equal(requests.length, 0, 'Report must function without any HTTP requests');
    const link = page.locator('#bucket-' + target.id + ' a').first();
    let popupChecked = false;
    if (await link.count()) {
      const expected = await link.getAttribute('href');
      const popupPromise = page.waitForEvent('popup');
      await link.click();
      const popup = await popupPromise;
      await popup.waitForLoadState('domcontentloaded');
      assert.equal(new URL(popup.url()).hostname, new URL(expected).hostname);
      assert.equal(new URL(popup.url()).hash, new URL(expected).hash);
      await popup.close();
      await page.bringToFront();
      popupChecked = true;
    }
    const plotStates = [];
    await page.emulateMedia({reducedMotion:'reduce'});
    for (const grouping of ['index-dots','error-dots']) {
      await page.locator('#grouping').selectOption(grouping);
      assert.equal(await page.locator('#width-control').isVisible(), false);
      const marks = page.locator('.plot-point');
      const markPositions = await marks.evaluateAll(nodes => nodes.map(node => ({
        id: node.dataset.slideId, x: parseFloat(node.style.left), y: parseFloat(node.style.top),
        mismatch: node.classList.contains('mismatch'),
      })));
      assert.deepEqual(markPositions.map(mark => mark.id), data.cases.map(item => item.slide_id));
      assert.deepEqual(markPositions.map(mark => mark.mismatch), data.cases.map(item => !item.same_class));
      assert(markPositions.every(mark => Number.isFinite(mark.x) && Number.isFinite(mark.y)));
      assert.equal(await page.locator('.scatter .identity').count(), grouping === 'index-dots' && data.config.task === 'regression' ? 1 : 0);
      await page.locator('.scatter').scrollIntoViewIfNeeded();
      const clickable = await marks.evaluateAll(nodes => nodes.find(node => {
        const box = node.getBoundingClientRect();
        return document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2) === node;
      })?.dataset.caseIndex);
      assert.notEqual(clickable, undefined, 'At least one plot point must be pointer-accessible');
      await marks.nth(Number(clickable)).click();
      const title = page.locator('#case-title');
      assert((await title.textContent()).startsWith(data.cases[Number(clickable)].slide_id + ' ·'));
      const first = page.locator('.plot-point[tabindex="0"]');
      const firstIndex = Number(await first.getAttribute('data-case-index'));
      const next = (firstIndex + 1) % data.cases.length;
      await first.press('ArrowRight');
      assert.equal(await page.locator('.plot-point:focus').getAttribute('data-case-index'), String(next));
      await marks.nth(next).press('Enter');
      assert((await title.textContent()).startsWith(data.cases[next].slide_id + ' ·'));
      assert(await title.evaluate(node => node === document.activeElement && node.classList.contains('bucket-highlight')));
      const nearby = page.locator('.overlap-picker select');
      let overlapChecked = false;
      const pair = markPositions.flatMap((point, index) => markPositions.slice(index+1)
        .filter(other => Math.hypot(point.x-other.x, point.y-other.y) <= 8)
        .map(other => [index, data.cases.findIndex(item => item.slide_id === other.id)]))[0];
      if (pair) {
        await marks.nth(pair[0]).press('Enter');
        await nearby.selectOption(String(pair[1]));
        const item = data.cases[pair[1]];
        assert((await title.textContent()).startsWith(item.slide_id + ' ·'));
        if (item.viewer_url) assert.equal(await page.locator('#case-content a').getAttribute('href'), item.viewer_url);
        overlapChecked = true;
      }
      await page.locator('.scatter').scrollIntoViewIfNeeded();
      await page.screenshot({path:path.join(output,'browser-' + grouping + '.png')});
      plotStates.push({grouping,slides:markPositions.length,pointerChecked:true,overlapChecked});
    }
    const widths = [];
    for (const width of [1280,390,320]) {
      await page.setViewportSize({width,height:1000});
      await page.evaluate(() => scrollTo(0,0));
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),
        JSON.stringify(await page.evaluate(() => ({width:innerWidth,scrollWidth:document.documentElement.scrollWidth}))));
      widths.push(width);
      if (width === 1280 || width === 390) await page.screenshot({path:path.join(output,'browser-' + width + '.png')});
    }
    await page.emulateMedia({colorScheme:'dark'});
    await page.screenshot({path:path.join(output,'browser-dark.png')});
    assert.deepEqual(errors, []);
    const result = {browser:channel,states,plotStates,empty_bucket_keyboard_check:!!empty,
      normal_scroll_highlight_and_cleanup:true,selected_cases:data.selected_cases.length,
      report_http_requests:0,external_popup_intercepted:popupChecked,responsive_widths:widths,page_errors:errors};
    fs.writeFileSync(path.join(output,'browser-validation.json'),JSON.stringify(result,null,2)+'\n');
    console.log(JSON.stringify(result));
    await context.close();

    async function chartScreenshot() {
      await page.locator('#chart').screenshot({path:path.join(output,'browser-matrix.png')});
    }
  } finally { await browser.close(); }
}

main().catch(error => {console.error(error.stack);process.exitCode=1;});
