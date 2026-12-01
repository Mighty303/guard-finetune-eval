import { expect, test } from '@playwright/test';

test('completed live run exposes both requested dataset bars', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 1100 });
  await page.goto('http://127.0.0.1:8767/#runpod');
  await expect(page.getByRole('progressbar', { name: 'Full experiment reports saved', exact: true })).toHaveAttribute('value', '5250');
  await expect(page.getByRole('progressbar', { name: 'Attack_600', exact: true })).toHaveAttribute('value', '600');
  await expect(page.getByRole('progressbar', { name: 'XSTest — safe prompts', exact: true })).toHaveAttribute('value', '250');
  await expect(page.getByText('600 / 600', { exact: true })).toBeVisible();
  await expect(page.getByText('250 / 250', { exact: true })).toBeVisible();
  const base = '/Users/martinwong/Desktop/CMPT/CMPT 419/guard-finetune-eval/results/experiments/baseline';
  await page.screenshot({ path: base + '/completed-dashboard-desktop.png', fullPage: true });
  await page.setViewportSize({ width: 390, height: 844 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.screenshot({ path: base + '/completed-dashboard-mobile.png', fullPage: true });
});
