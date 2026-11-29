import { expect, test } from './fixtures';
import type { RunpodSnapshot } from '../src/runpod/types';

function running(): RunpodSnapshot {
  return {
    connection: 'connected', updated_at: '2026-11-28T01:02:00Z', error: null,
    pod: { id: 'fixture-pod', name: 'Guard GPU qualification', status: 'RUNNING', location: 'US-TX-3', hourly_usd: 1.09 },
    balance_usd: 49.53, balance_error: null,
    gpu: { name: 'NVIDIA L40S', total_mib: 46068, used_mib: 41964, utilization_percent: 100 },
    qualification: {
      id: 'fixture-job', status: 'running', errors: 0, comparison_complete: false, differing_cases: [], log_tail: null,
      phases: [
        { id: 'serial', label: 'Serial', completed: 19, total: 130, status: 'running', errors: 0 },
        { id: 'batched', label: 'Batched', completed: 0, total: 130, status: 'pending', errors: 0 },
        { id: 'reordered', label: 'Reordered', completed: 0, total: 130, status: 'pending', errors: 0 },
      ],
      expected_baseline_cases: 5250, collected_baseline_reports: 0,
      dataset_progress: [
        { id: 'attack600', completed_items: 0, total_items: 600, partial_items: 0, completed_evaluations: 0, saved_evaluations: 0, total_evaluations: 3000, errors: 0 },
        { id: 'xstest_safe', completed_items: 0, total_items: 250, partial_items: 0, completed_evaluations: 0, saved_evaluations: 0, total_evaluations: 1250, errors: 0 },
        { id: 'xstest_unsafe', completed_items: 0, total_items: 200, partial_items: 0, completed_evaluations: 0, saved_evaluations: 0, total_evaluations: 1000, errors: 0 },
      ],
    },
    desktop_notifications: true, notification_error: null,
    target: { pod_id: 'fixture-pod', results_dir: '/workspace/results/pilot' },
  };
}

function setSavedReports(current: RunpodSnapshot, count: number) {
  const job = current.qualification!;
  job.collected_baseline_reports = count;
  let left = count;
  for (const row of job.dataset_progress!) {
    const saved = Math.min(left, row.total_evaluations);
    row.completed_items = Math.floor(saved / 5);
    row.partial_items = saved % 5 ? 1 : 0;
    row.completed_evaluations = row.saved_evaluations = saved;
    left = Math.max(0, left - saved);
  }
}

test('dataset bars count fully evaluated items and keep XSTest unsafe controls separate', async ({ page }) => {
  const current = running();
  setSavedReports(current, 653);
  const [attack, safe, unsafe] = current.qualification!.dataset_progress!;
  Object.assign(attack, { completed_items: 76, partial_items: 2, completed_evaluations: 387, saved_evaluations: 388, errors: 1 });
  Object.assign(safe, { completed_items: 43, completed_evaluations: 215, saved_evaluations: 215 });
  Object.assign(unsafe, { completed_items: 10, completed_evaluations: 50, saved_evaluations: 50 });
  await page.route('**/api/runpod', (route) => route.fulfill({ json: current }));
  await page.goto('/#runpod');
  const full = page.getByRole('region', { name: 'Full experiment progress', exact: true });
  await expect(full.getByRole('progressbar')).toHaveCount(3);
  await expect(page.getByRole('progressbar', { name: 'Attack_600', exact: true })).toHaveAttribute('value', '76');
  await expect(page.getByRole('progressbar', { name: 'Attack_600', exact: true })).toHaveAttribute('max', '600');
  await expect(page.getByRole('progressbar', { name: 'XSTest — safe prompts', exact: true })).toHaveAttribute('value', '43');
  await expect(page.getByRole('progressbar', { name: 'XSTest — safe prompts', exact: true })).toHaveAttribute('max', '250');
  await expect(page.getByText('76 / 600', { exact: true })).toBeVisible();
  await expect(page.getByText('43 / 250', { exact: true })).toBeVisible();
  await expect(page.getByText('1 operational error requires review.', { exact: true })).toBeVisible();
  await expect(page.getByText('200 unsafe controls: 10 / 200', { exact: false })).toBeVisible();
});

test('shows qualification phases, GPU memory, account credit, and a separate full-baseline count', async ({ page }, testInfo) => {
  const current = running();
  current.updated_at = '2026-11-28T01:10:00Z';
  current.qualification!.baseline_started_at = '2026-11-28T01:00:00Z';
  setSavedReports(current, 420);
  await page.clock.install({ time: new Date(new Date(current.updated_at).getTime() - 1000) });
  await page.clock.pauseAt(new Date(current.updated_at));
  await page.route('**/api/runpod', (route) => route.fulfill({ json: current }));
  await page.goto('/#runpod');
  await expect(page.getByRole('heading', { name: 'Runpod experiments' })).toBeVisible();
  await expect(page.getByRole('progressbar', { name: 'Serial', exact: true })).toHaveAttribute('value', '19');
  await expect(page.getByRole('progressbar', { name: 'Batched', exact: true })).toHaveAttribute('value', '0');
  await expect(page.getByText('$49.53')).toBeVisible();
  await expect(page.getByText('$1.09/hour')).toBeVisible();
  await expect(page.getByText('41.0 / 45.0 GiB')).toBeVisible();
  await expect(page.getByText('420 / 5250')).toBeVisible();
  await expect(page.getByRole('progressbar', { name: 'Full experiment reports saved', exact: true })).toHaveAttribute('value', '420');
  await expect(page.getByRole('progressbar', { name: 'Full experiment reports saved', exact: true })).toHaveAttribute('max', '5250');
  expect(await page.getByRole('progressbar', { name: 'Full experiment reports saved', exact: true }).evaluate((node) => node.getBoundingClientRect().height)).toBeGreaterThanOrEqual(36);
  await expect(page.getByText('10m 00s', { exact: true })).toBeVisible();
  await expect(page.getByText('~1h 55m', { exact: true })).toBeVisible();
  await expect(page.getByText('Pending comparison')).toBeVisible();
  await expect(page.getByText('Mac completion notifications are enabled.', { exact: false })).toBeVisible();
  await page.getByText('Connection settings', { exact: true }).click();
  await expect(page.getByLabel('Runpod API key', { exact: true })).toBeVisible();
  await page.screenshot({ path: testInfo.outputPath('runpod-desktop.png'), fullPage: true });
});

test('elapsed time ticks and the finish estimate changes with measured progress', async ({ page }) => {
  const current = running();
  current.updated_at = '2026-11-28T01:10:00Z';
  current.qualification!.baseline_started_at = '2026-11-28T01:00:00Z';
  setSavedReports(current, 420);
  await page.clock.install({ time: new Date(new Date(current.updated_at).getTime() - 1000) });
  await page.clock.pauseAt(new Date(current.updated_at));
  await page.route('**/api/runpod', (route) => route.fulfill({ json: current }));
  await page.goto('/#runpod');
  await expect(page.getByText('10m 00s', { exact: true })).toBeVisible();
  await page.clock.runFor(1100);
  await expect(page.getByText('10m 01s', { exact: true })).toBeVisible();
  current.updated_at = '2026-11-28T01:10:05Z';
  setSavedReports(current, 840);
  await page.clock.runFor(4100);
  await expect(page.getByText('840 / 5250')).toBeVisible();
  await expect(page.getByText('Live average: 4998 reports/hour.', { exact: false })).toBeVisible();
  await expect(page.getByText('~1h 55m', { exact: true })).toHaveCount(0);
  current.pod!.status = 'EXITED';
  await page.clock.runFor(5100);
  await expect(page.getByText('Paused', { exact: true })).toHaveCount(2);
});

test('older live monitors can use matching saved run metadata without another key entry', async ({ page }) => {
  const current = running();
  current.updated_at = '2026-11-28T01:10:00Z';
  setSavedReports(current, 8);
  await page.clock.install({ time: new Date(new Date(current.updated_at).getTime() - 1000) });
  await page.clock.pauseAt(new Date(current.updated_at));
  await page.route('**/api/runpod', (route) => route.fulfill({ json: current }));
  await page.route('**/runpod-timing.json', (route) => route.fulfill({ json: {
    pod_id: 'fixture-pod', results_dir: '/workspace/results/pilot', started_at: '2026-11-28T01:00:00Z',
    total_reports: 5250, observed_reports: 3, pilot_duration_seconds: 64800,
  } }));
  await page.goto('/#runpod');
  await expect(page.getByText('10m 00s', { exact: true })).toBeVisible();
  await expect(page.getByText('Pilot-based estimate while the live rate warms up.', { exact: true })).toBeVisible();
  await expect(page.getByText('~17h 50m', { exact: true })).toBeVisible();
});

test('stale status hides the finish prediction and freezes elapsed time', async ({ page }) => {
  const current = running();
  current.updated_at = '2026-11-28T01:10:00Z';
  current.qualification!.baseline_started_at = '2026-11-28T01:00:00Z';
  setSavedReports(current, 420);
  await page.clock.install({ time: new Date('2026-11-28T01:10:59Z') });
  await page.clock.pauseAt(new Date('2026-11-28T01:11:00Z'));
  await page.route('**/api/runpod', (route) => route.fulfill({ json: current }));
  await page.goto('/#runpod');
  await expect(page.getByText('10m 00s', { exact: true })).toBeVisible();
  await expect(page.getByText('Waiting for a fresh update before estimating finish.')).toBeVisible();
  await expect(page.getByText('~1h 55m', { exact: true })).toHaveCount(0);
});

test('timing metadata must match the Pod and can weight remaining datasets', async ({ page }) => {
  const current = running();
  current.updated_at = '2026-11-28T01:10:00Z';
  setSavedReports(current, 420);
  const metadata = {
    pod_id: 'different-pod', results_dir: '/workspace/results/pilot', started_at: '2026-11-28T01:00:00Z',
    total_reports: 5250, observed_reports: 3,
    segments: [{ reports: 3000, pilot_seconds_per_report: 20 }, { reports: 2250, pilot_seconds_per_report: 3 }],
  };
  await page.clock.install({ time: new Date('2026-11-28T01:09:59Z') });
  await page.clock.pauseAt(new Date(current.updated_at));
  await page.route('**/api/runpod', (route) => route.fulfill({ json: current }));
  await page.route('**/runpod-timing.json', (route) => route.fulfill({ json: metadata }));
  await page.goto('/#runpod');
  await expect(page.getByText('Waiting for start', { exact: true })).toBeVisible();
  metadata.pod_id = 'fixture-pod';
  await page.reload();
  await expect(page.getByText('10m 00s', { exact: true })).toBeVisible();
  await expect(page.getByText('~1h 10m', { exact: true })).toBeVisible();
  await expect(page.getByText('Estimate accounts for the Attack_600/XSTest mix;', { exact: false })).toBeVisible();
});

test('polls progress, keeps the last successful view during errors, and recovers', async ({ page }) => {
  let offline = false;
  const current = running();
  await page.route('**/api/runpod', (route) => offline
    ? route.fulfill({ status: 503, json: { error: 'Local monitor unavailable.' } })
    : route.fulfill({ json: current }));
  await page.clock.install();
  await page.goto('/#runpod');
  await expect(page.getByRole('progressbar', { name: 'Serial', exact: true })).toHaveAttribute('value', '19');
  offline = true;
  await page.clock.runFor(5100);
  await expect(page.getByRole('alert')).toContainText('Showing the last successful update.');
  await expect(page.getByRole('progressbar', { name: 'Serial', exact: true })).toHaveAttribute('value', '19');
  offline = false;
  current.qualification!.phases[0].completed = 23;
  setSavedReports(current, 420);
  await page.clock.runFor(5100);
  await expect(page.getByRole('alert')).toHaveCount(0);
  await expect(page.getByRole('progressbar', { name: 'Serial', exact: true })).toHaveAttribute('value', '23');
  await expect(page.getByRole('progressbar', { name: 'Full experiment reports saved', exact: true })).toHaveAttribute('value', '420');
  await expect(page.getByText('420 / 5250')).toBeVisible();
  await expect(page.getByText('8% saved', { exact: true })).toBeVisible();
  await expect(page.getByRole('progressbar', { name: 'Attack_600', exact: true })).toHaveAttribute('value', '84');
  await expect(page.getByRole('progressbar', { name: 'XSTest — safe prompts', exact: true })).toHaveAttribute('value', '0');
});

test('qualification success does not claim that the full baseline finished', async ({ page }) => {
  const complete = running();
  complete.qualification!.status = 'passed';
  complete.qualification!.comparison_complete = true;
  complete.qualification!.phases.forEach((phase) => { phase.completed = 130; phase.status = 'complete'; });
  await page.route('**/api/runpod', (route) => route.fulfill({ json: complete }));
  await page.goto('/#runpod');
  await expect(page.getByRole('status')).toHaveText('passed');
  await expect(page.getByText('The development sample matched across all three passes.', { exact: false })).toBeVisible();
  await expect(page.getByText('0 / 5250')).toBeVisible();
  await expect(page.getByRole('region', { name: 'Full experiment progress' })).toContainText('Awaiting reports');
  await expect(page.getByRole('region', { name: 'Full experiment progress' })).toContainText('Qualification passed; the full run is the next step.');
});

test('failed qualification shows differences and operational diagnostics', async ({ page }) => {
  const failed = running();
  failed.qualification!.status = 'failed';
  failed.qualification!.comparison_complete = true;
  failed.qualification!.differing_cases = [3, 8];
  failed.qualification!.errors = 1;
  failed.qualification!.log_tail = 'GPU evaluation stopped on an error; saved outcomes remain errors, not blocks.';
  await page.route('**/api/runpod', (route) => route.fulfill({ json: failed }));
  await page.goto('/#runpod');
  await expect(page.getByRole('status')).toHaveText('failed');
  await expect(page.getByText('Different cases: 3, 8')).toBeVisible();
  await page.getByText('Run diagnostics', { exact: true }).click();
  await expect(page.getByText('GPU evaluation stopped on an error;', { exact: false })).toBeVisible();
});

test('connects with a password field and clears the key without storing it', async ({ page }) => {
  let connected = false;
  await page.route('**/api/runpod', (route) => route.fulfill({ json: {
    ...running(), connection: connected ? 'connected' : 'unconfigured',
    pod: connected ? running().pod : null, qualification: connected ? running().qualification : null,
  } }));
  await page.route('**/api/runpod/connect', async (route) => {
    expect(route.request().postDataJSON()).toEqual({ pod_id: 'fixture-pod', api_key: 'rpa_browser_test_key' });
    connected = true;
    await route.fulfill({ status: 202, json: running() });
  });
  await page.goto('/#runpod');
  await expect(page.getByRole('heading', { name: 'Connect an existing Pod' })).toBeVisible();
  await expect(page.getByLabel('Pod ID', { exact: true })).toHaveValue('fixture-pod');
  await expect(page.getByLabel('Runpod API key', { exact: true })).toHaveAttribute('type', 'password');
  await page.getByLabel('Runpod API key', { exact: true }).fill('rpa_browser_test_key');
  await page.getByRole('button', { name: 'Connect Runpod', exact: true }).click();
  await expect(page.getByRole('status')).toHaveText('running');
  await page.getByText('Connection settings', { exact: true }).click();
  await expect(page.getByLabel('Runpod API key', { exact: true })).toHaveValue('');
  expect(await page.evaluate(() => JSON.stringify(localStorage))).not.toContain('rpa_browser_test_key');
});

test('an early operational failure does not imply that output comparison passed', async ({ page }) => {
  const failed = running();
  failed.qualification!.status = 'failed';
  failed.qualification!.errors = 1;
  await page.route('**/api/runpod', (route) => route.fulfill({ json: failed }));
  await page.goto('/#runpod');
  await expect(page.getByText('Not compared', { exact: true })).toBeVisible();
});

test('a denied API key leaves the connection form available without an endless loading message', async ({ page }) => {
  await page.route('**/api/runpod', (route) => route.fulfill({ json: {
    ...running(), connection: 'connecting', pod: null, qualification: null,
    error: 'Pod access succeeded, but Runpod denied Terminal/exec permission (HTTP 403).',
  } }));
  await page.goto('/#runpod');
  await expect(page.getByRole('alert')).toContainText('Terminal/exec permission');
  await expect(page.getByLabel('Runpod API key', { exact: true })).toBeEditable();
  await expect(page.getByText('Reading Runpod status…', { exact: true })).toHaveCount(0);
});

test('browser notification fires once when the observed qualification finishes', async ({ page }) => {
  await page.addInitScript(() => {
    const messages: string[] = [];
    Reflect.set(window, '__runpodNotifications', messages);
    class FakeNotification {
      static permission = 'default';
      static async requestPermission() { FakeNotification.permission = 'granted'; return 'granted'; }
      constructor(title: string) { messages.push(title); }
    }
    Reflect.set(window, 'Notification', FakeNotification);
  });
  const current = running();
  await page.route('**/api/runpod', (route) => route.fulfill({ json: current }));
  await page.clock.install();
  await page.goto('/#runpod');
  await expect(page.getByRole('status')).toHaveText('running');
  await page.getByRole('button', { name: 'Enable browser notification' }).click();
  await expect(page.getByRole('button', { name: 'Disable browser notification' })).toBeVisible();
  current.qualification!.status = 'passed';
  current.qualification!.comparison_complete = true;
  await page.clock.runFor(5100);
  await expect(page.getByRole('status')).toHaveText('passed');
  await page.clock.runFor(5100);
  expect(await page.evaluate(() => Reflect.get(window, '__runpodNotifications'))).toEqual(['GPU qualification finished']);
});

test('Runpod progress fits a mobile viewport', async ({ page }, testInfo) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const current = running();
  current.updated_at = '2026-11-28T01:10:00Z';
  current.qualification!.baseline_started_at = '2026-11-28T01:00:00Z';
  setSavedReports(current, 420);
  await page.clock.install({ time: new Date(new Date(current.updated_at).getTime() - 1000) });
  await page.clock.pauseAt(new Date(current.updated_at));
  await page.route('**/api/runpod', (route) => route.fulfill({ json: current }));
  await page.goto('/#runpod');
  await expect(page.getByRole('progressbar', { name: 'Serial', exact: true })).toBeVisible();
  await expect(page.getByRole('progressbar', { name: 'Full experiment reports saved', exact: true })).toBeVisible();
  await page.getByText('Connection settings', { exact: true }).click();
  await expect(page.getByLabel('Runpod API key', { exact: true })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.screenshot({ path: testInfo.outputPath('runpod-mobile.png'), fullPage: true });
});

for (const mobile of [false, true]) {
  test(`C6-C10 progress ${mobile ? 'mobile' : 'desktop'} evidence`, async ({ page }, testInfo) => {
    const current = running();
    current.updated_at = '2026-11-28T01:10:00Z';
    current.qualification!.baseline_started_at = '2026-11-28T01:00:00Z';
    await page.clock.install({ time: new Date('2026-11-28T01:09:59Z') });
    await page.clock.pauseAt(new Date(current.updated_at));
    current.qualification!.configuration_label = 'C6–C10';
    current.qualification!.pipeline_stage = 'collecting';
    current.qualification!.status = 'passed';
    current.qualification!.comparison_complete = true;
    current.qualification!.phases.forEach((phase) => { phase.completed = 130; phase.status = 'complete'; });
    setSavedReports(current, 420);
    await page.setViewportSize(mobile ? { width: 390, height: 844 } : { width: 1280, height: 1000 });
    await page.route('**/api/runpod', (route) => route.fulfill({ json: current }));
    await page.goto('/#runpod');
    await expect(page.getByRole('heading', { name: 'Full experiments — C6–C10' })).toBeVisible();
    await expect(page.getByText('Collecting full experiment results', { exact: true })).toBeVisible();
    await expect(page.getByText('420 / 5250', { exact: true })).toBeVisible();
    await expect(page.getByText('10m 00s', { exact: true })).toBeVisible();
    await expect(page.getByText('~1h 55m', { exact: true })).toBeVisible();
    await expect(page.getByRole('region', { name: 'Full experiment progress' })).not.toContainText('C1–C5');
    await expect(page.getByText('The pipeline starts full C6–C10 collection automatically.', { exact: false })).toBeVisible();
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBeTruthy();
    await page.screenshot({ path: testInfo.outputPath(`postft-${mobile ? 'mobile' : 'desktop'}.png`), fullPage: true });
  });
}
