import { expect, test } from '@playwright/test';
import { execFileSync } from 'node:child_process';
import path from 'node:path';

const shots = process.env.SHOTS ?? 'test-results';
const clip = path.resolve('../samples/synthetic_pan.mp4');

test('brush selection and replacement audio', async ({ page }, info) => {
  await page.goto('/');
  await page.waitForLoadState('networkidle');
  await page.getByText('Import video').locator('input').setInputFiles(clip);
  await page.waitForResponse(r => r.url().endsWith('/api/projects') && r.request().method() === 'POST', { timeout: 60_000 });
  await expect(page.getByText('1/48')).toBeVisible({ timeout: 30_000 });

  // Find the red oval by text first only to learn where it is, then select it again by brush.
  await page.getByPlaceholder('text: jacket, chair…').fill('red oval');
  await page.getByRole('button', { name: 'Find', exact: true }).click();
  await expect(page.getByLabel('Select red oval')).toBeChecked({ timeout: 120_000 });
  const box = await page.getByText('red oval', { exact: true }).locator('..').boundingBox();
  await page.getByLabel('Select red oval').uncheck();
  await page.getByRole('button', { name: 'Brush' }).click();
  await page.mouse.move(box!.x + box!.width * 0.35, box!.y + box!.height * 0.5);
  await page.mouse.down();
  await page.mouse.move(box!.x + box!.width * 0.65, box!.y + box!.height * 0.5, { steps: 20 });
  await page.mouse.up();
  await expect(page.getByLabel('Select object 2')).toBeChecked({ timeout: 120_000 });
  await page.screenshot({ path: `${shots}/06-brush.png` });

  const tone = info.outputPath('tone.m4a');
  execFileSync('ffmpeg', ['-v', 'error', '-y', '-f', 'lavfi', '-i', 'sine=duration=0.5', tone]);
  await page.getByLabel('I am authorised to use replacement audio').check();
  await page.locator('input[accept="audio/*"]').setInputFiles(tone);
  await expect(page.getByRole('link', { name: /_newaudio\.mp4$/ })).toBeVisible({ timeout: 60_000 });
});
