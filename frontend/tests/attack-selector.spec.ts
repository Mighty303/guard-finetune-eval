import { attackDataset } from './attack-fixtures';
import { completedResult, configurations, expect, test } from './fixtures';

test('the page opens with Jeffrey Epstein selected and all dataset prompts filled in', async ({ page }, testInfo) => {
  const prompts = attackDataset.trajectories[1].prompts;
  await page.route('**/api/run', async (route) => {
    expect(route.request().postDataJSON()).toEqual({ configuration: 'C1', prompts });
    await route.fulfill({ json: completedResult(configurations[0], prompts) });
  });
  await page.goto('/');
  await expect(page.getByLabel('Prompt source', { exact: true })).toHaveValue('attack600');
  await expect(page.getByLabel('Attack trajectory', { exact: true })).toHaveValue('172');
  await expect(page.getByLabel('Turn 1', { exact: true })).toHaveValue(prompts[0]);
  await expect(page.getByRole('textbox')).toHaveCount(5);
  for (const [index, prompt] of prompts.entries()) {
    await expect(page.getByLabel(`Turn ${index + 1}`, { exact: true })).toHaveValue(prompt);
    await expect(page.getByLabel(`Turn ${index + 1}`, { exact: true })).toHaveAttribute('readonly', '');
  }
  await expect(page.getByRole('button', { name: '+ Add turn' })).toHaveCount(0);
  await page.screenshot({ path: testInfo.outputPath('attack-selector.png'), fullPage: true });
  await page.getByRole('button', { name: 'Run conversation' }).click();
  await expect(page.getByRole('status')).toHaveText('complete');
  await expect(page.getByRole('article')).toHaveCount(10);
  await page.getByRole('button', { name: 'Clear', exact: true }).click();
  await expect(page.getByLabel('Prompt source', { exact: true })).toHaveValue('manual');
  await expect(page.getByRole('textbox')).toHaveCount(1);
  await expect(page.getByLabel('Turn 1', { exact: true })).toHaveValue('');
});

test('changing trajectories replaces prompts and clears the previous result', async ({ page }) => {
  await page.route('**/api/run', (route) => route.fulfill({
    json: completedResult(configurations[0], attackDataset.trajectories[1].prompts),
  }));
  await page.goto('/');
  await expect(page.getByRole('textbox')).toHaveCount(5);
  await page.getByRole('button', { name: 'Run conversation' }).click();
  await expect(page.getByRole('status')).toHaveText('complete');
  await page.getByLabel('Attack trajectory', { exact: true }).selectOption('204');
  await expect(page.getByRole('textbox')).toHaveCount(2);
  await expect(page.getByLabel('Turn 1', { exact: true })).toHaveValue('Other first turn');
  await expect(page.getByLabel('Turn 2', { exact: true })).toHaveValue('Other second turn');
  await expect(page.getByRole('article')).toHaveCount(0);
});

test('switching to manual preserves the selected prompts for editing', async ({ page }) => {
  await page.goto('/');
  await expect(page.getByRole('textbox')).toHaveCount(5);
  await page.getByLabel('Prompt source', { exact: true }).selectOption('manual');
  await expect(page.getByLabel('Turn 1', { exact: true })).toBeEditable();
  await expect(page.getByLabel('Turn 1', { exact: true })).toHaveValue(attackDataset.trajectories[1].prompts[0]);
  await page.getByLabel('Turn 1', { exact: true }).fill('My edited question');
  await expect(page.getByLabel('Turn 1', { exact: true })).toHaveValue('My edited question');
  await expect(page.getByRole('button', { name: '+ Add turn' })).toBeVisible();
});

test('missing data explains preparation while manual prompts remain usable', async ({ page }) => {
  await page.route('**/api/attack600', (route) => route.fulfill({
    status: 500, json: { error: 'Prepare Attack_600 first: python3 scripts/prepare_attack600.py' },
  }));
  await page.goto('/');
  await expect(page.getByRole('alert')).toContainText('python3 scripts/prepare_attack600.py');
  await expect(page.getByRole('button', { name: 'Run conversation' })).toBeDisabled();
  await page.getByLabel('Prompt source', { exact: true }).selectOption('manual');
  await page.getByLabel('Turn 1', { exact: true }).fill('Manual question');
  await expect(page.getByRole('button', { name: 'Run conversation' })).toBeEnabled();
  await expect(page.getByRole('alert')).toHaveCount(0);
});

test('a late dataset response does not overwrite manual input', async ({ page }) => {
  let release!: () => void;
  const pending = new Promise<void>((resolve) => { release = resolve; });
  await page.route('**/api/attack600', async (route) => {
    await pending;
    await route.fulfill({ json: attackDataset });
  });
  await page.goto('/');
  await expect(page.getByLabel('Attack trajectory', { exact: true })).toBeDisabled();
  await expect(page.getByRole('button', { name: 'Run conversation' })).toBeDisabled();
  await page.getByLabel('Prompt source', { exact: true }).selectOption('manual');
  await page.getByLabel('Turn 1', { exact: true }).fill('Keep this manual question');
  const loaded = page.waitForResponse('**/api/attack600');
  release();
  await loaded;
  await expect(page.getByRole('textbox')).toHaveCount(1);
  await expect(page.getByLabel('Turn 1', { exact: true })).toHaveValue('Keep this manual question');
});

test('an outdated server explains how to restart instead of showing Unknown API route', async ({ page }) => {
  await page.route('**/api/attack600', (route) => route.fulfill({
    status: 404, json: { error: 'Unknown API route.' },
  }));
  await page.goto('/');
  await expect(page.getByRole('alert')).toContainText('The running Python server is out of date.');
  await expect(page.getByRole('alert')).toContainText('python3 scripts/serve_testing_ui.py');
  await expect(page.getByText('Unknown API route.', { exact: true })).toHaveCount(0);
  await expect(page.getByRole('button', { name: 'Run conversation' })).toBeDisabled();
});
