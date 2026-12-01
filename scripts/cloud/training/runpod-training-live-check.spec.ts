import { expect, test } from '@playwright/test';

test('live training monitor shows the passed smoke test and advances automatically', async ({ page }) => {
  await page.goto('http://127.0.0.1:8768/#runpod');
  const smoke = page.getByRole('region', { name: 'Training smoke tests' });
  await expect(smoke).toContainText('3 / 3');
  await expect(smoke.getByText('passed', { exact: true })).toHaveCount(6);
  const progress = page.getByRole('progressbar', { name: 'Fine-tuning microsteps completed' });
  await expect(progress).toHaveAttribute('max', '3204');
  const first = Number(await progress.getAttribute('value'));
  expect(first).toBeGreaterThan(0);
  await expect.poll(async () => Number(await progress.getAttribute('value')), { timeout: 35000 }).toBeGreaterThan(first);
  await expect(page.getByText('Live average:', { exact: false })).toBeVisible();
  await page.setViewportSize({ width: 1280, height: 1000 });
  await page.screenshot({ path: '/Users/martinwong/Desktop/CMPT/CMPT 419/guard-finetune-eval/results/experiments/training/dashboard-live-desktop.png', fullPage: true });
  await page.setViewportSize({ width: 390, height: 844 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBeTruthy();
  await page.screenshot({ path: '/Users/martinwong/Desktop/CMPT/CMPT 419/guard-finetune-eval/results/experiments/training/dashboard-live-mobile.png', fullPage: true });
});
