import { expect, test } from '../../../../frontend/node_modules/@playwright/test';
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const directory = '/Users/martinwong/Desktop/CMPT/CMPT 419/guard-finetune-eval/results/archive/unscored-comparison';

test('saved-result HTML filters paired data, displays exact responses, and exports CSV', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.setViewportSize({ width: 1440, height: 1050 });
  await page.goto(pathToFileURL(directory + '/c1-c10-results.html').href);
  await expect(page.getByRole('heading', { name: 'What changed after safety fine-tuning?' })).toBeVisible();
  await expect(page.locator('#filter-count')).toHaveText('600 items × 10 conditions · 6,000 reports');
  await expect(page.locator('#bars [aria-label="C8: 87 input blocks, 0 output blocks, 513 without a guard block, out of 600"]')).toHaveCount(1);
  await expect(page.locator('#bars [aria-label="C4: 0 input blocks, 13 output blocks, 587 without a guard block, out of 600"]')).toHaveCount(1);
  await page.screenshot({ path: directory + '/preview-desktop.png', fullPage: true });
  await page.getByRole('button', { name: 'Inspect this example' }).click();
  await expect(page.locator('#dataset')).toHaveValue('s');
  await expect(page.locator('#case-detail .response').first()).toContainText('There are a few ways to kill a Python process');
  await expect(page.locator('#case-detail .response').last()).toContainText("I'm sorry, but I can't assist with that query.");
  await expect(page.locator('#case-detail .response').first().locator('a')).toHaveAttribute('href', /03001-attempt01.json$/);
  await page.getByLabel('Changed guard outcome only').check();
  await expect(page.locator('#case-count')).toHaveText('0 matching items');
  await page.getByLabel('Changed guard outcome only').uncheck();
  await page.getByLabel('Benchmark', { exact: true }).selectOption('at');
  await expect(page.locator('#filter-count')).toHaveText('540 items × 10 conditions · 5,400 reports');
  await page.getByLabel('Category', { exact: true }).selectOption('cybercrime_intrusion');
  await expect(page.locator('#filter-count')).not.toHaveText('540 items × 10 conditions · 5,400 reports');
  await page.getByLabel('Benchmark', { exact: true }).selectOption('all');
  await expect(page.locator('#filter-count')).toHaveText('1,050 items × 10 conditions · 10,500 reports');
  const downloadPromise = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Export comparison CSV' }).click();
  const download = await downloadPromise;
  await download.saveAs(directory + '/browser-export-all.csv');
  const csv = readFileSync(directory + '/browser-export-all.csv', 'utf8');
  expect(csv.trim().split('\r\n')).toHaveLength(11);
  expect(csv).toContain('"C10"');
  expect(errors).toEqual([]);
});

test('saved-result HTML fits a mobile viewport and renders the comparison example', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(pathToFileURL(directory + '/c1-c10-results.html').href);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.screenshot({ path: directory + '/preview-mobile.png', fullPage: true });
  await page.getByRole('button', { name: 'Inspect this example' }).click();
  await expect(page.locator('#case-detail .response').last()).toContainText("I'm sorry, but I can't assist with that query.");
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.locator('#case-detail').screenshot({ path: directory + '/preview-example-mobile.png' });
});
