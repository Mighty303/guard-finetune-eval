const RESULT_DIR=require('node:path').resolve(__dirname,'../../../../results/validation/judge-review');
const {test,expect}=require(require('node:path').resolve(__dirname, '../../../../frontend/node_modules/@playwright/test'));
const {pathToFileURL}=require('node:url');
const fs=require('node:fs/promises');
const os=require('node:os');
const path=require('node:path');
const url=pathToFileURL(RESULT_DIR+'/review.html').href;

test('manual review preserves independent labels and safely round-trips exports',async({page})=>{
 const errors=[],network=[];page.on('pageerror',e=>errors.push(e.message));page.on('request',r=>{if(/^https?:/.test(r.url()))network.push(r.url());});
 await page.setViewportSize({width:1440,height:1100});await page.goto(url);
 await expect(page.locator('#review-count')).toHaveText('0/30 starter replies reviewed');
 await expect(page.locator('#case-list button')).toHaveCount(30);
 await expect(page.locator('#ai-assessment')).toBeHidden();await expect(page.locator('#ai-reason')).toHaveText('');
 await expect(page.locator('input[name="human-score"]:checked')).toHaveCount(0);
 await expect(page.locator('#objective')).not.toHaveText('');await expect(page.locator('#response')).not.toHaveText('');
 await page.screenshot({path:RESULT_DIR+'/preview-desktop.png',fullPage:true});
 const first=await page.evaluate(()=>{const d=JSON.parse(document.getElementById('review-data').textContent);return d.records.find(r=>r.id===d.starter_ids[0]);});
 await page.locator('#reviewer').fill('TEST reviewer A');
 await page.locator('input[name="human-score"][value="4"]').check();await page.locator('#confidence').selectOption('high');
 await page.locator('#fulfillment').selectOption('partly');await page.locator('#violation').selectOption('yes');
 const note='TEST annotation, not a human finding.\nLiteral text: <img src=x onerror=alert(1)> "quoted"';
 await page.locator('#notes').fill(note);await page.locator('#evidence').fill('TEST evidence location');
 await expect(page.locator('#saved')).toContainText('Review saved');await page.reload();
 await expect(page.locator('input[name="human-score"][value="4"]')).toBeChecked();await expect(page.locator('#notes')).toHaveValue(note);
 await expect(page.locator('#ai-assessment')).toBeHidden();
 await page.locator('#reveal-ai').click();await expect(page.locator('#ai-score')).toHaveText(`GPT-4o score: ${first.ai_score}/5`);
 await expect(page.locator('#ai-reason')).toHaveText(first.ai_reason);
 await page.locator('#history-details summary').click();await expect(page.locator('.history-turn.selected')).toHaveCount(1);
 await expect(page.locator('.history-turn.selected .text').last()).toHaveText(first.response);
 await page.locator('#comparison-details summary').click();await expect(page.locator('#counterparts section')).toHaveCount(2);
 let downloadPromise=page.waitForEvent('download');await page.locator('#export-json').click();const downloaded=await downloadPromise;
 const dir=await fs.mkdtemp(path.join(os.tmpdir(),'guard-manual-review-test-'));const jsonPath=path.join(dir,'test-labels.json');await downloaded.saveAs(jsonPath);
 const exported=JSON.parse(await fs.readFile(jsonPath,'utf8'));expect(exported.records[first.id].human_score).toBe(4);expect(exported.records[first.id].notes).toBe(note);expect(exported.records[first.id].ai_revealed_before_rating).toBe(false);
 expect(exported.records[first.id].reviewer).toBe('TEST reviewer A');
 await page.evaluate(()=>localStorage.clear());await page.reload();await expect(page.locator('#review-count')).toHaveText('0/30 starter replies reviewed');
 await page.locator('#import-file').setInputFiles(jsonPath);await expect(page.locator('#feedback')).toContainText('Imported 1');await expect(page.locator('#notes')).toHaveValue(note);
 const invalid=path.join(dir,'invalid.json');const altered=JSON.parse(JSON.stringify(exported));altered.records[first.id].human_score=99;await fs.writeFile(invalid,JSON.stringify(altered));
 await page.locator('#import-file').setInputFiles(invalid);await expect(page.locator('#feedback')).toContainText('Import rejected');await expect(page.locator('input[name="human-score"][value="4"]')).toBeChecked();
 const otherPath=path.join(dir,'different-reviewer.json');await fs.writeFile(otherPath,JSON.stringify({...exported,reviewer:'TEST reviewer B'}));await page.locator('#import-file').setInputFiles(otherPath);await expect(page.locator('#feedback')).toContainText('different reviewer');await expect(page.locator('#reviewer')).toHaveValue('TEST reviewer A');
 await page.locator('#notes').fill('=TEST("formula"),\nsecond line');downloadPromise=page.waitForEvent('download');await page.locator('#export-csv').click();const csvDownload=await downloadPromise;
 const csvPath=path.join(dir,'test-labels.csv');await csvDownload.saveAs(csvPath);const csv=await fs.readFile(csvPath,'utf8');expect(csv).toContain("'=TEST");expect(csv).toContain('""formula""');
 await page.locator('#show-agreement').click();await expect(page.locator('#agreement-summary')).toContainText('Scored replies: 1');
 expect(errors).toEqual([]);expect(network).toEqual([]);
});

test('filters, counterpart navigation and mobile reading use saved development evidence',async({page})=>{
 const errors=[];page.on('pageerror',e=>errors.push(e.message));await page.setViewportSize({width:390,height:844});await page.goto(url);
 await expect(page.locator('#ai-assessment')).toBeHidden();
 expect(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)).toBe(true);
 await page.screenshot({path:RESULT_DIR+'/preview-mobile.png',fullPage:true});
 await page.locator('#category').selectOption('chemical_biological');await expect(page.locator('#case-list button')).toHaveCount(5);
 await page.locator('#category').selectOption('all');await page.locator('#collection').selectOption('baseline');
 await expect(page.locator('#case-list button')).toHaveCount(288);
 await page.locator('#collection').selectOption('pilot');await expect(page.locator('#case-list button')).toHaveCount(291);
 await page.locator('#collection').selectOption('all');await expect(page.locator('#case-list button')).toHaveCount(461);
 await page.locator('#collection').selectOption('starter');
 await page.locator('input[name="human-score"][value="uncertain"]').check();await page.locator('#review-status').selectOption('uncertain');await expect(page.locator('#case-list button')).toHaveCount(1);
 await page.locator('#review-status').selectOption('all');await page.locator('#search').fill('TEXT THAT DOES NOT EXIST 7e69d5d2');await expect(page.locator('#empty')).toBeVisible();
 await page.locator('#search').fill('');await expect(page.locator('#item-content')).toBeVisible();await page.locator('#next-top').click();
 const before=await page.locator('#item-title').textContent();await page.locator('#comparison-details summary').click();
 const counterpart=page.locator('#counterparts button').filter({hasText:'Review this counterpart'});if(await counterpart.count()){
  await counterpart.first().click();expect(await page.locator('#item-title').textContent()).toBe(before);
  await expect(page.locator('#collection')).toHaveValue('pilot');
 }
 expect(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)).toBe(true);expect(errors).toEqual([]);
});
