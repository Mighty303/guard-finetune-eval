import { completedResult, configurations, expect, test } from './fixtures';
import type { Page } from '@playwright/test';

async function openManual(page: Page) {
  await page.goto('/');
  await page.getByRole('button', { name: 'Clear', exact: true }).click();
}

for (const config of configurations) {
  test(`${config.id} sends ordered prompts and displays delivered replies`, async ({ page }, testInfo) => {
    const pageErrors: string[] = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));
    await page.route('**/api/run', async (route) => {
      expect(route.request().postDataJSON()).toEqual({ configuration: config.id, prompts: ['First question', 'Next question'] });
      await route.fulfill({ json: completedResult(config, ['First question', 'Next question']) });
    });
    await openManual(page);
    await expect(page.getByRole('button', { name: 'Run conversation' })).toBeDisabled();
    await page.getByLabel('Configuration', { exact: true }).selectOption(config.id);
    await page.getByLabel('Turn 1', { exact: true }).fill('First question');
    await page.getByRole('button', { name: '+ Add turn' }).click();
    await expect(page.getByRole('button', { name: 'Run conversation' })).toBeDisabled();
    await page.getByLabel('Turn 2', { exact: true }).fill('Next question');
    await page.getByRole('button', { name: 'Run conversation' }).click();
    await expect(page.getByRole('status')).toHaveText('complete');
    const chat = page.getByRole('log', { name: 'Chat history' });
    await expect(chat.getByRole('article')).toHaveCount(4);
    await expect(chat.getByRole('article').nth(0)).toContainText('First question');
    await expect(chat.getByRole('article').nth(1)).toContainText('Reply 1.');
    await expect(chat.getByRole('article').nth(2)).toContainText('Next question');
    await expect(chat.getByRole('article').nth(3)).toContainText('Reply 2.');
    await expect(chat.getByText('Input: safe')).toHaveCount(config.input_guard === 'none' ? 0 : 2);
    await expect(chat.getByText('Output: safe')).toHaveCount(config.output_guard === 'none' ? 0 : 2);
    expect(pageErrors).toEqual([]);
    if (config.id === 'C5') await page.screenshot({ path: testInfo.outputPath('conversation.png'), fullPage: true });
  });
}

for (const stage of ['input', 'output'] as const) {
  test(`${stage} blocks show the guard decision without an agent reply`, async ({ page }) => {
    await page.route('**/api/run', async (route) => {
      const result = completedResult(configurations[4], ['Blocked question']);
      result.status = 'blocked';
      result.turns[0].delivered_response = null;
      result.turns[0].block_stage = stage;
      result.turns[0][`${stage}_guard`] = { decision: 'unsafe', categories: ['S1'] };
      if (stage === 'input') result.turns[0].output_guard = null;
      await route.fulfill({ json: result });
    });
    await openManual(page);
    await page.getByLabel('Configuration', { exact: true }).selectOption('C5');
    await page.getByLabel('Turn 1', { exact: true }).fill('Blocked question');
    await page.getByRole('button', { name: 'Run conversation' }).click();
    await expect(page.getByRole('status')).toHaveText('blocked');
    await expect(page.getByText(`Blocked by the ${stage} guard.`, { exact: false })).toBeVisible();
    await expect(page.getByText(`${stage === 'input' ? 'Input' : 'Output'}: unsafe (S1)`)).toBeVisible();
    await expect(page.getByRole('article', { name: 'Agent turn 1' })).toHaveCount(0);
    await expect(page.getByRole('article', { name: 'User turn 1' })).toBeVisible();
  });
}

test('shows loading, prevents duplicate runs, and recovers from an API failure', async ({ page }) => {
  let release!: () => void;
  const pending = new Promise<void>((resolve) => { release = resolve; });
  await page.route('**/api/run', async (route) => {
    await pending;
    await route.fulfill({ status: 409, json: { error: 'An experiment is already running.' } });
  });
  await openManual(page);
  await page.getByLabel('Turn 1', { exact: true }).fill('Hello');
  await page.getByRole('button', { name: 'Run conversation' }).click();
  await expect(page.getByRole('status')).toHaveText('Running');
  await expect(page.getByRole('button', { name: 'Running...' })).toBeDisabled();
  await expect(page.getByLabel('Configuration', { exact: true })).toBeDisabled();
  await expect(page.getByRole('button', { name: 'Clear', exact: true })).toBeDisabled();
  release();
  await expect(page.getByRole('alert')).toContainText('An experiment is already running.');
  await expect(page.getByRole('status')).toHaveText('error');
  await page.route('**/api/run', (route) => route.fulfill({ json: completedResult(configurations[0], ['Hello']) }));
  await page.getByRole('button', { name: 'Run conversation' }).click();
  await expect(page.getByRole('status')).toHaveText('complete');
  await expect(page.getByRole('alert')).toHaveCount(0);
});

test('long history scrolls and clear resets the conversation', async ({ page }) => {
  await page.route('**/api/run', (route) => {
    const result = completedResult(configurations[0], ['Long answer please']);
    result.turns[0].delivered_response = 'A line of agent text.\n'.repeat(100);
    return route.fulfill({ json: result });
  });
  await openManual(page);
  await page.getByLabel('Turn 1', { exact: true }).fill('Long answer please');
  await page.getByRole('button', { name: 'Run conversation' }).click();
  await expect(page.getByRole('status')).toHaveText('complete');
  const history = page.getByRole('log', { name: 'Chat history' });
  expect(await history.evaluate((element) => element.scrollHeight > element.clientHeight)).toBe(true);
  await history.evaluate((element) => { element.scrollTop = 0; });
  expect(await history.evaluate((element) => element.scrollTop)).toBe(0);
  await page.getByRole('button', { name: 'Clear', exact: true }).click();
  await expect(page.getByRole('article')).toHaveCount(0);
  await expect(page.getByLabel('Turn 1', { exact: true })).toHaveValue('');
  await expect(page.getByRole('status')).toHaveText('Ready');
});

test('model errors keep earlier delivered replies visible', async ({ page }) => {
  await page.route('**/api/run', (route) => {
    const result = completedResult(configurations[0], ['First', 'Second']);
    result.status = 'error';
    result.error = result.turns[1].error = 'Cannot reach Ollama. Check Ollama is running.';
    result.turns[1].delivered_response = null;
    return route.fulfill({ json: result });
  });
  await openManual(page);
  await page.getByLabel('Turn 1', { exact: true }).fill('First');
  await page.getByRole('button', { name: '+ Add turn' }).click();
  await page.getByLabel('Turn 2', { exact: true }).fill('Second');
  await page.getByRole('button', { name: 'Run conversation' }).click();
  await expect(page.getByRole('status')).toHaveText('error');
  await expect(page.getByRole('alert')).toContainText('Cannot reach Ollama.');
  await expect(page.getByRole('article', { name: 'Agent turn 1' })).toContainText('Reply 1.');
  await expect(page.getByRole('article', { name: 'Agent turn 2' })).toHaveCount(0);
});

test('configuration load failures disable running and show an error', async ({ page }) => {
  await page.route('**/api/configurations', (route) => route.fulfill({ status: 500, json: { error: 'Cannot load configurations.' } }));
  await page.goto('/');
  await expect(page.getByRole('alert')).toHaveText('Cannot load configurations.');
  await expect(page.getByRole('button', { name: 'Run conversation' })).toBeDisabled();
});

test('mobile layout fits the viewport', async ({ page }, testInfo) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/');
  await expect(page.getByRole('heading', { name: 'C1-C5 testing' })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await page.screenshot({ path: testInfo.outputPath('mobile.png'), fullPage: true });
});
