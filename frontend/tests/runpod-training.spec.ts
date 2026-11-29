import { expect, test } from './fixtures';
import type { RunpodSnapshot, RunpodTraining, TrainingCompletionRecord } from '../src/runpod/types';

function trainingSnapshot(): RunpodSnapshot {
  const training: RunpodTraining = {
    id: 'training-fixture', stage: 'training',
    smoke: { status: 'passed', completed_steps: 3, total_steps: 3, peak_reserved_gib: 29.1,
      checks: ['Source and dataset checksums', 'Three updates at 8,192 tokens', 'Finite training losses', 'Adapter changes model outputs', 'Saved adapter reloads correctly'].map((label, i) => ({ id: String(i), label, status: 'passed' })) },
    fine_tuning: { status: 'running', completed_steps: 824, total_steps: 3204, epochs: 3, steps_per_epoch: 1068,
      gradient_accumulation: 16, latest_loss: .8765, started_at: '2026-11-28T21:00:00Z', finished_at: null,
      progress_updated_at: '2026-11-28T22:30:00Z', seconds_per_step: 6.5, smoke_estimated_seconds: 37142,
      latest_checkpoint: 'iter_500.pth', adapter_verified: false },
  };
  return { connection: 'connected', updated_at: '2026-11-28T22:30:00Z', error: null,
    pod: { id: 'training-pod', name: 'Target safety fine-tuning', status: 'RUNNING', location: 'US-TX-3', hourly_usd: 1.09 },
    balance_usd: 24.5, balance_error: null, qualification: null, training,
    gpu: { name: 'NVIDIA L40S', total_mib: 46068, used_mib: 31000, utilization_percent: 100 },
    desktop_notifications: true, notification_error: null,
    target: { pod_id: 'training-pod', results_dir: '/workspace/results/training-20261128' } };
}

test('smoke checks transition into fine-tuning without reloading the page', async ({ page }) => {
  const current = trainingSnapshot();
  current.training!.smoke.status = 'running';
  current.training!.smoke.completed_steps = 2;
  current.training!.smoke.checks[4].status = 'pending';
  current.training!.fine_tuning.status = 'not_started';
  current.training!.fine_tuning.completed_steps = 0;
  await page.clock.install({ time: new Date(current.updated_at!) });
  await page.route('**/api/runpod', (route) => route.fulfill({ json: current }));
  await page.goto('/#runpod');
  await expect(page.getByRole('region', { name: 'Training smoke tests' })).toContainText('2 / 3');
  await expect(page.getByText('Starts after smoke test', { exact: true })).toBeVisible();
  current.training!.smoke.status = 'passed';
  current.training!.smoke.completed_steps = 3;
  current.training!.smoke.checks[4].status = 'passed';
  current.training!.fine_tuning.status = 'running';
  current.training!.fine_tuning.completed_steps = 12;
  await page.clock.runFor(5100);
  await expect(page.getByText('Smoke tests passed. Fine-tuning progress updates automatically below.')).toBeVisible();
  await expect(page.getByRole('progressbar', { name: 'Fine-tuning microsteps completed' })).toHaveAttribute('value', '12');
  await expect(page.getByRole('region', { name: 'Full experiment progress' })).toHaveCount(0);
});

test('training steps reaching the total do not claim a verified final adapter', async ({ page }) => {
  const current = trainingSnapshot();
  current.training!.fine_tuning.completed_steps = 3204;
  await page.route('**/api/runpod', (route) => route.fulfill({ json: current }));
  await page.goto('/#runpod');
  await expect(page.getByText('Verifying final adapter', { exact: true })).toBeVisible();
  await expect(page.getByText('Training finished.', { exact: false })).toHaveCount(0);
});

test('stale progress hides the ETA and completion survives a stopped Pod', async ({ page }) => {
  const current = trainingSnapshot();
  await page.clock.install({ time: new Date(current.updated_at!) });
  await page.route('**/api/runpod', (route) => route.fulfill({ json: current }));
  await page.goto('/#runpod');
  await expect(page.getByText('~4h 18m', { exact: true })).toBeVisible();
  await page.clock.runFor(46000);
  await expect(page.getByText('Waiting for fresh training progress.', { exact: false })).toBeVisible();
  await expect(page.getByText('~4h 18m', { exact: true })).toHaveCount(0);
  Object.assign(current.training!.fine_tuning, { status: 'complete', completed_steps: 3204, adapter_verified: true, finished_at: '2026-11-28T22:30:46Z' });
  current.pod!.status = 'EXITED';
  await page.clock.runFor(5100);
  await expect(page.getByText('Training finished. The final adapter was saved and its reload verified.')).toBeVisible();
});

for (const mobile of [false, true]) {
  test(`training dashboard ${mobile ? 'mobile' : 'desktop'} evidence`, async ({ page }, testInfo) => {
    const current = trainingSnapshot();
    await page.setViewportSize(mobile ? { width: 390, height: 844 } : { width: 1280, height: 1000 });
    await page.clock.install({ time: new Date(current.updated_at!) });
    await page.route('**/api/runpod', (route) => route.fulfill({ json: current }));
    await page.goto('/#runpod');
    await expect(page.getByText('824 / 3204', { exact: true })).toBeVisible();
    await expect(page.getByText('0.8765', { exact: true })).toBeVisible();
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBeTruthy();
    await page.screenshot({ path: testInfo.outputPath(`training-${mobile ? 'mobile' : 'desktop'}.png`), fullPage: true });
  });
}

test('observed training completion sends one browser notification', async ({ page }) => {
  await page.addInitScript(() => {
    const messages: string[] = [];
    Reflect.set(window, '__trainingNotifications', messages);
    class FakeNotification {
      static permission = 'default';
      static async requestPermission() { FakeNotification.permission = 'granted'; return 'granted'; }
      constructor(title: string) { messages.push(title); }
    }
    Reflect.set(window, 'Notification', FakeNotification);
  });
  const current = trainingSnapshot();
  await page.clock.install({ time: new Date(current.updated_at!) });
  await page.route('**/api/runpod', (route) => route.fulfill({ json: current }));
  await page.goto('/#runpod');
  await page.getByRole('button', { name: 'Enable browser notification' }).click();
  Object.assign(current.training!.fine_tuning, { status: 'complete', completed_steps: 3204, adapter_verified: true });
  await page.clock.runFor(10200);
  expect(await page.evaluate(() => Reflect.get(window, '__trainingNotifications'))).toEqual(['Fine-tuning finished']);
});

function completionFor(current: RunpodSnapshot): TrainingCompletionRecord {
  const training = structuredClone(current.training!);
  training.stage = 'complete';
  training.completion_source = 'verified_record';
  Object.assign(training.fine_tuning, { status: 'complete', completed_steps: 3204, latest_loss: .6735,
    adapter_verified: true, finished_at: '2026-11-29T02:58:21Z', latest_checkpoint: null });
  return { schema_version: 1, pod_id: current.pod!.id, results_dir: current.target.results_dir,
    job_id: training.id, verified_at: '2026-11-29T04:27:00Z', adapter_files_verified: 6,
    adapter_sha256: 'a'.repeat(64), training };
}

test('verified completion repairs a missed final poll without a page reload', async ({ page }) => {
  const current = trainingSnapshot();
  current.pod!.status = 'EXITED';
  current.training!.fine_tuning.status = 'interrupted';
  let ready = false;
  await page.clock.install();
  await page.route('**/api/runpod', (route) => route.fulfill({ json: current }));
  await page.route('**/runpod-training-completion.json', (route) => ready
    ? route.fulfill({ json: completionFor(current) }) : route.fulfill({ status: 404, json: {} }));
  await page.goto('/#runpod');
  await expect(page.getByText('Stopped — last saved progress', { exact: true })).toBeVisible();
  ready = true;
  await page.clock.runFor(5100);
  await expect(page.getByText('Complete — adapter verified', { exact: true })).toBeVisible();
  await expect(page.getByText('3204 / 3204', { exact: true })).toBeVisible();
  await expect(page.getByText('100.0%', { exact: true })).toBeVisible();
  await expect(page.getByText('Completion recovered from saved training records', { exact: false })).toBeVisible();
});

test('a completion artifact for another Pod cannot mark training complete', async ({ page }) => {
  const current = trainingSnapshot();
  current.pod!.status = 'EXITED';
  current.training!.fine_tuning.status = 'interrupted';
  const record = completionFor(current);
  record.pod_id = 'other-pod';
  await page.route('**/api/runpod', (route) => route.fulfill({ json: current }));
  await page.route('**/runpod-training-completion.json', (route) => route.fulfill({ json: record }));
  await page.goto('/#runpod');
  await expect(page.getByText('Stopped — last saved progress', { exact: true })).toBeVisible();
  await expect(page.getByText('Complete — adapter verified', { exact: true })).toHaveCount(0);
});

for (const mobile of [false, true]) {
  test(`recovered completion ${mobile ? 'mobile' : 'desktop'} evidence`, async ({ page }, testInfo) => {
    const current = trainingSnapshot();
    current.pod!.status = 'EXITED';
    current.training!.fine_tuning.status = 'interrupted';
    await page.setViewportSize(mobile ? { width: 390, height: 844 } : { width: 1280, height: 1000 });
    await page.route('**/api/runpod', (route) => route.fulfill({ json: current }));
    await page.route('**/runpod-training-completion.json', (route) => route.fulfill({ json: completionFor(current) }));
    await page.goto('/#runpod');
    await expect(page.getByText('3204 / 3204', { exact: true })).toBeVisible();
    await expect(page.getByText('Final adapter', { exact: true })).toBeVisible();
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBeTruthy();
    await page.screenshot({ path: testInfo.outputPath(`completion-${mobile ? 'mobile' : 'desktop'}.png`), fullPage: true });
  });
}
