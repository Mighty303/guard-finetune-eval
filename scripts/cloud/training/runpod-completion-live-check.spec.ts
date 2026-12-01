import { expect, test } from '@playwright/test';

test('actual saved completion repairs the live stopped-Pod dashboard', async ({ page }) => {
  await page.goto('http://127.0.0.1:8768/#runpod');
  await expect(page.getByText('Complete — adapter verified', { exact: true })).toBeVisible();
  await expect(page.getByText('3204 / 3204', { exact: true })).toBeVisible();
  await expect(page.getByText('0.6735', { exact: true })).toBeVisible();
  await expect(page.getByText('Completion recovered from saved training records', { exact: false })).toBeVisible();
  await expect(page.getByRole('progressbar', { name: 'Fine-tuning microsteps completed' })).toHaveAttribute('value', '3204');
  for (const mobile of [false, true]) {
    await page.setViewportSize(mobile ? { width: 390, height: 844 } : { width: 1280, height: 1000 });
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBeTruthy();
    await page.screenshot({ path: `/Users/martinwong/Desktop/CMPT/CMPT 419/guard-finetune-eval/results/experiments/training/dashboard-complete-live-${mobile ? 'mobile' : 'desktop'}.png`, fullPage: true });
  }
});
