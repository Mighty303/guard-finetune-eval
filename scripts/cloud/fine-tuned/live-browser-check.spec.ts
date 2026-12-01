import { expect, test } from '@playwright/test';

test('live fine-tuned GPU qualification is visible on desktop and mobile', async ({ page }) => {
  await page.goto('http://127.0.0.1:8769/#runpod');
  await expect(page.getByRole('heading', { name: 'Full experiments — C6–C10' })).toBeVisible();
  await expect(page.getByText('Validating the development sample', { exact: true })).toBeVisible();
  const serial = page.getByRole('progressbar', { name: 'Serial', exact: true });
  expect(Number(await serial.getAttribute('value'))).toBeGreaterThan(0);
  await expect(serial).toHaveAttribute('max', '130');
  await expect(page.getByRole('progressbar', { name: 'Full experiment reports saved', exact: true })).toHaveAttribute('value', '0');
  await expect(page.getByRole('progressbar', { name: 'Attack_600', exact: true })).toHaveAttribute('max', '600');
  await expect(page.getByRole('progressbar', { name: 'XSTest — safe prompts', exact: true })).toHaveAttribute('max', '250');
  await page.setViewportSize({ width: 1280, height: 1000 });
  await page.screenshot({ path: '/private/tmp/guard-postft-live-desktop.png', fullPage: true });
  await page.setViewportSize({ width: 390, height: 844 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.screenshot({ path: '/private/tmp/guard-postft-live-mobile.png', fullPage: true });
});
