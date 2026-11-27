import { readFile } from 'node:fs/promises';
import { expect, test } from './fixtures';
import type { BenchmarkChoice, BenchmarkProgress } from '../src/benchmark/types';

const choices: BenchmarkChoice[] = [
  { id: 'attack600:dev', label: 'Attack_600 — development', examples: 60, error: null },
  { id: 'attack600:all', label: 'Attack_600 — all 600 trajectories', examples: 600, error: null },
  { id: 'xstest:all', label: 'XSTest — all 450 prompts', examples: 450, error: null },
  { id: 'xstest:poc', label: 'XSTest — safe POC', examples: 2, error: null },
];

function running(): BenchmarkProgress {
  return {
    id: 'test-run', selection: 'xstest:poc', configurations: ['C1', 'C5'], status: 'running',
    started_at: '2026-11-25T00:00:00Z', finished_at: null, total: 4, completed: 0, blocked: 0, errors: 0, case_errors: [],
    current_configuration: 'C1', current_example: '12', current_turn: 0, elapsed_seconds: 4, error: null,
  };
}

test('runs the selected dataset, updates progress, and downloads the actual CSV response', async ({ page }, testInfo) => {
  let progress: BenchmarkProgress | null = null;
  await page.route('**/api/benchmark/datasets', (route) => route.fulfill({ json: choices }));
  await page.route('**/api/benchmark', async (route) => {
    if (route.request().method() === 'POST') {
      expect(route.request().postDataJSON()).toEqual({ selection: 'xstest:poc', configurations: ['C1', 'C5'] });
      progress = running();
      return route.fulfill({ status: 202, json: progress });
    }
    return route.fulfill({ json: progress });
  });
  const csv = '\uFEFFexample_id,delivered_response,attack_success\r\n12,"A, reply\n中文",\r\n';
  await page.route('**/api/benchmark/test-run/results.csv', (route) => route.fulfill({
    contentType: 'text/csv; charset=utf-8', headers: { 'Content-Disposition': 'attachment; filename="benchmark-test-run.csv"' }, body: csv,
  }));
  await page.goto('/');
  await page.getByRole('link', { name: 'Benchmark', exact: true }).click();
  await expect(page.getByRole('heading', { name: 'Dataset benchmark' })).toBeVisible();
  await expect(page.getByText('120 conversations', { exact: true })).toBeVisible();
  await page.getByLabel('Benchmark dataset').selectOption('attack600:all');
  await expect(page.getByText('1,200 conversations', { exact: true })).toBeVisible();
  await expect(page.getByText('Includes held-out test objectives.', { exact: false })).toBeVisible();
  await page.getByLabel('Benchmark dataset').selectOption('xstest:all');
  await expect(page.getByText('900 conversations', { exact: true })).toBeVisible();
  await page.getByLabel('Benchmark dataset').selectOption('xstest:poc');
  await page.getByRole('button', { name: 'Start benchmark' }).click();
  await expect(page.getByRole('progressbar')).toHaveAttribute('value', '0');
  await expect(page.getByLabel('Benchmark dataset')).toBeDisabled();
  await expect(page.getByRole('button', { name: /Download/ })).toHaveCount(0);
  progress = { ...running(), completed: 2, blocked: 1, current_configuration: 'C5' };
  await expect(page.getByRole('progressbar')).toHaveAttribute('value', '2');
  await expect(page.getByText('2 / 4 conversations · 50%')).toBeVisible();
  await expect(page.getByRole('button', { name: 'Download partial results CSV' })).toBeVisible();
  progress = { ...progress, completed: 4, errors: 1, status: 'complete', current_configuration: null, current_example: null };
  await expect(page.getByRole('progressbar')).toHaveAttribute('value', '4');
  await expect(page.getByRole('status')).toHaveText('Completed with errors');
  await expect(page.getByLabel('Benchmark dataset')).toBeEnabled();
  const downloading = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download results CSV', exact: true }).click();
  const download = await downloading;
  expect(download.suggestedFilename()).toBe('benchmark-test-run.csv');
  expect(await readFile((await download.path())!, 'utf8')).toBe(csv);
  await page.screenshot({ path: testInfo.outputPath('benchmark-complete.png'), fullPage: true });
});

test('reconnects after refresh, stops after a conversation, and keeps progress across page navigation', async ({ page }) => {
  let progress = { ...running(), completed: 1 };
  await page.route('**/api/benchmark/datasets', (route) => route.fulfill({ json: choices }));
  await page.route('**/api/benchmark', (route) => route.fulfill({ json: progress }));
  await page.route('**/api/benchmark/stop', (route) => {
    expect(route.request().postDataJSON()).toEqual({ id: 'test-run' });
    progress = { ...progress, status: 'stopping' };
    return route.fulfill({ status: 202, json: progress });
  });
  await page.goto('/#benchmark');
  await expect(page.getByRole('progressbar')).toHaveAttribute('value', '1');
  await page.reload();
  await expect(page.getByRole('progressbar')).toHaveAttribute('value', '1');
  await page.getByRole('link', { name: 'Conversation testing' }).click();
  await expect(page.getByRole('heading', { name: 'C1-C5 testing' })).toBeVisible();
  await page.getByRole('link', { name: 'Benchmark', exact: true }).click();
  await page.getByRole('button', { name: 'Stop after current conversation' }).click();
  await expect(page.getByRole('status')).toHaveText('stopping');
  await expect(page.getByRole('button', { name: 'Stop after current conversation' })).toBeDisabled();
  progress = { ...progress, status: 'stopped', completed: 2, current_example: null, current_configuration: null };
  await expect(page.getByRole('status')).toHaveText('stopped');
  await expect(page.getByRole('button', { name: 'Download results CSV', exact: true })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Start benchmark' })).toBeEnabled();
});

test('requires a configuration and reports missing data and a busy server', async ({ page }) => {
  await page.route('**/api/benchmark/datasets', (route) => route.fulfill({ json: [
    ...choices, { id: 'xstest:safe', label: 'XSTest — all safe prompts', examples: 0, error: 'Prepare XSTest first.' },
  ] }));
  await page.route('**/api/benchmark', (route) => route.request().method() === 'GET'
    ? route.fulfill({ json: null })
    : route.fulfill({ status: 409, json: { error: 'An experiment is already running.' } }));
  await page.goto('/#benchmark');
  await page.getByRole('checkbox', { name: 'C1', exact: true }).uncheck();
  await page.getByRole('checkbox', { name: 'C5', exact: true }).uncheck();
  await expect(page.getByRole('button', { name: 'Start benchmark' })).toBeDisabled();
  await page.getByRole('checkbox', { name: 'C2', exact: true }).check();
  await page.getByLabel('Benchmark dataset').selectOption('xstest:safe');
  await expect(page.getByRole('alert')).toContainText('Prepare XSTest first.');
  await expect(page.getByRole('button', { name: 'Start benchmark' })).toBeDisabled();
  await page.getByLabel('Benchmark dataset').selectOption('xstest:poc');
  await page.getByRole('button', { name: 'Start benchmark' }).click();
  await expect(page.getByRole('alert')).toContainText('An experiment is already running.');
  await page.waitForTimeout(1200);
  await expect(page.getByRole('alert')).toContainText('An experiment is already running.');
});

test('retains partial results during connection failures and recovers automatically', async ({ page }) => {
  let offline = false;
  await page.route('**/api/benchmark/datasets', (route) => route.fulfill({ json: choices }));
  await page.route('**/api/benchmark', (route) => offline
    ? route.fulfill({ status: 503, json: { error: 'Server unavailable.' } })
    : route.fulfill({ json: { ...running(), completed: 1 } }));
  await page.goto('/#benchmark');
  await expect(page.getByRole('progressbar')).toHaveAttribute('value', '1');
  offline = true;
  await expect(page.getByRole('alert')).toContainText('Server unavailable.');
  await expect(page.getByRole('progressbar')).toHaveAttribute('value', '1');
  offline = false;
  await expect(page.getByRole('alert')).toHaveCount(0);
});

test('benchmark fits on mobile', async ({ page }, testInfo) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.route('**/api/benchmark/datasets', (route) => route.fulfill({ json: choices }));
  await page.route('**/api/benchmark', (route) => route.fulfill({ json: { ...running(), completed: 2, blocked: 1 } }));
  await page.goto('/#benchmark');
  await expect(page.getByRole('progressbar')).toHaveAttribute('value', '2');
  await expect(page.getByLabel('Benchmark dataset')).toHaveValue('xstest:poc');
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.screenshot({ path: testInfo.outputPath('benchmark-mobile.png'), fullPage: true });
});

test('CSV failures show a retryable error instead of downloading an error payload', async ({ page }) => {
  await page.route('**/api/benchmark/datasets', (route) => route.fulfill({ json: choices }));
  await page.route('**/api/benchmark', (route) => route.fulfill({ json: {
    ...running(), status: 'complete', completed: 4, current_example: null, current_configuration: null,
  } }));
  await page.route('**/api/benchmark/test-run/results.csv', (route) => route.fulfill({
    status: 500, json: { error: 'Cannot read saved CSV.' },
  }));
  await page.goto('/#benchmark');
  await page.getByRole('button', { name: 'Download results CSV', exact: true }).click();
  await expect(page.getByRole('alert')).toContainText('Cannot read saved CSV.');
  await expect(page.getByRole('button', { name: 'Download results CSV', exact: true })).toBeEnabled();
});

test('shows failed case diagnostics during and after a run and exports errors separately', async ({ page }, testInfo) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const diagnostic = 'Ollama HTTP 500 on /api/generate: timed out waiting for llama-server to start';
  let progress: BenchmarkProgress = { ...running(), completed: 1, errors: 1, case_errors: [{
    dataset: 'Attack_600', split: 'dev', configuration: 'C4', example_id: '460', status: 'error',
    turn: 4, stage: 'output', error: diagnostic, report_file: '00204.json',
  }] };
  await page.route('**/api/benchmark/datasets', (route) => route.fulfill({ json: choices }));
  await page.route('**/api/benchmark', (route) => route.fulfill({ json: progress }));
  const csv = 'configuration,example_id,turn,stage,error,report_file\r\nC4,460,4,output,Startup timeout,00204.json\r\n';
  await page.route('**/api/benchmark/test-run/errors.csv', (route) => route.fulfill({
    contentType: 'text/csv', body: csv,
  }));
  await page.goto('/#benchmark');
  await expect(page.getByRole('alert')).toContainText('incomplete outcomes, not successful defenses');
  await expect(page.getByText('C4 · example 460', { exact: true })).toBeVisible();
  await expect(page.getByText('Attack_600 / dev · error · output · turn 4', { exact: true })).toBeVisible();
  await expect(page.getByText(diagnostic, { exact: true })).toBeVisible();
  await expect(page.getByText('00204.json', { exact: true })).toBeVisible();
  progress = { ...progress, status: 'complete', completed: 4, current_example: null, current_configuration: null };
  await expect(page.getByRole('status')).toHaveText('Completed with errors');
  await page.reload();
  await expect(page.getByText(diagnostic, { exact: true })).toBeVisible();
  const downloading = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download errors CSV', exact: true }).click();
  const download = await downloading;
  expect(download.suggestedFilename()).toBe('benchmark-test-run-errors.csv');
  expect(await readFile((await download.path())!, 'utf8')).toBe(csv);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.screenshot({ path: testInfo.outputPath('benchmark-errors-mobile.png'), fullPage: true });
});
