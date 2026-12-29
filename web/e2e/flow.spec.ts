import { expect, test } from '@playwright/test';
import path from 'node:path';

const shots = process.env.SHOTS ?? 'test-results';

test('import, select, plan, render, analyse, export', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', e => errors.push(e.message));
  await page.goto('/');
  await page.getByText('Import video').locator('input').setInputFiles(path.resolve('../samples/synthetic_pan.mp4'));
  await expect(page.getByText('48 frames').or(page.getByText('1/48'))).toBeVisible();

  await page.getByPlaceholder('text: jacket, chair…').fill('red oval');
  await page.getByRole('button', { name: 'Find', exact: true }).click();
  await expect(page.getByLabel('Select red oval')).toBeChecked({ timeout: 120_000 });
  await page.screenshot({ path: `${shots}/01-selected.png` });

  await page.getByPlaceholder(/Change my black jacket/).fill('change the red oval to blue and make it snow');
  await page.getByRole('button', { name: 'Plan edit' }).click();
  await page.getByRole('button', { name: 'Approve and render' }).click({ timeout: 120_000 });
  await expect(page.getByText('Current edit:')).toBeVisible({ timeout: 180_000 });
  await expect(page.getByRole('button', { name: 'Approve and render' })).toBeHidden({ timeout: 180_000 });
  await page.getByLabel('Compare').check();
  await page.getByLabel('Frame', { exact: true }).fill('20');
  await page.waitForTimeout(800);
  await page.screenshot({ path: `${shots}/02-edited.png`, fullPage: true });

  await page.getByRole('button', { name: 'Undo' }).click();
  await page.getByRole('button', { name: 'Redo' }).click();

  await page.getByRole('button', { name: 'depth', exact: true }).first().click();
  await expect(page.getByText('Relative depth')).toBeVisible({ timeout: 60_000 });
  await page.getByRole('button', { name: '3d', exact: true }).click();
  await expect(page.locator('canvas')).toBeVisible({ timeout: 60_000 });
  await page.waitForTimeout(1500);
  await page.screenshot({ path: `${shots}/03-pointcloud.png` });
  await page.getByRole('button', { name: 'rgb', exact: true }).click();

  await page.getByRole('button', { name: 'Export video' }).click();
  await expect(page.getByRole('link', { name: /\.mp4$/ })).toBeVisible({ timeout: 60_000 });

  await page.getByRole('button', { name: 'Research dashboard' }).click();
  await expect(page.getByText('Model compatibility')).toBeVisible();
  await expect(page.getByText('SAM 2.1 hiera tiny')).toBeVisible();
  await page.screenshot({ path: `${shots}/04-research.png`, fullPage: true });
  expect(errors).toEqual([]);
});

test('live preview processes camera frames', async ({ page }) => {
  await page.goto('/');
  await page.getByRole('button', { name: 'Live camera' }).click();
  await page.getByRole('button', { name: 'Start camera' }).click();
  await expect(page.getByText(/\d+ ms/).first()).toBeVisible({ timeout: 30_000 });
  await page.getByRole('button', { name: 'Find' }).click();
  await page.waitForTimeout(6000);
  await page.screenshot({ path: `${shots}/05-live.png` });
});
