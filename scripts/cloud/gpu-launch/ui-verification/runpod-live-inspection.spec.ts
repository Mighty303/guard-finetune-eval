import { expect, test } from '@playwright/test';

test('inspect the current local Runpod page without changing the running job', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 1100 });
  await page.goto('http://127.0.0.1:8767/#runpod');
  const panel = page.getByRole('region', { name: 'Full experiment progress' });
  await expect(panel.getByRole('progressbar')).toHaveAttribute('max', '5250');
  await expect(panel.getByText('Running for', { exact: true })).toBeVisible();
  await expect(panel.getByText('Waiting for start', { exact: true })).toHaveCount(0);
  await expect(panel.getByText('Warming up', { exact: true })).toHaveCount(0);
  expect(await panel.getByRole('progressbar').evaluate(node => node.getBoundingClientRect().height)).toBeGreaterThanOrEqual(36);
  await page.screenshot({ path: '../docs/pr-evidence/runpod-desktop.png', fullPage: true });
  await page.setViewportSize({ width: 390, height: 844 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.screenshot({ path: '../docs/pr-evidence/runpod-mobile.png', fullPage: true });
});
