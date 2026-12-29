import { expect, test } from '@playwright/test';
import { execFileSync } from 'node:child_process';
import { tmpdir } from 'node:os';
import path from 'node:path';

const shots = process.env.SHOTS ?? 'test-results';

// The fake camera plays a moving red oval on a 2 s loop, so it jumps back to the start again and again and the
// selection has to be found again each time. Chrome's built-in test pattern is too unstable to select.
const feed = path.join(tmpdir(), 'reelact-camera.y4m');
execFileSync('ffmpeg', ['-v', 'error', '-y', '-i', path.resolve('../samples/synthetic_pan.mp4'), '-pix_fmt', 'yuv420p', feed]);
test.use({ launchOptions: { args: ['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream', `--use-file-for-fake-video-capture=${feed}`] } });

test('live background upload, then record into the editor', async ({ page }, info) => {
  const errors: string[] = [];
  page.on('pageerror', e => errors.push(e.message));
  const lock: boolean[] = [];
  page.on('websocket', ws => ws.on('framereceived', f => { if (typeof f.payload === 'string') lock.push(f.payload.includes('"selected": true'));
    if (typeof f.payload === 'string' && /notice": "|"error"/.test(f.payload)) console.log(f.payload); }));
  await page.goto('/');
  await page.getByRole('button', { name: 'Live camera' }).click();
  await page.getByLabel('Effect').selectOption('replace_background');
  const plate = info.outputPath('plate.png');
  execFileSync('ffmpeg', ['-v', 'error', '-y', '-f', 'lavfi', '-i', 'color=c=blue:s=640x360', '-frames:v', '1', plate]);
  await page.locator('input[accept="image/*"]').setInputFiles(plate); // chosen before the camera starts
  await page.getByRole('button', { name: 'Start camera' }).click();
  await expect(page.getByText(/\d+ ms/).first()).toBeVisible({ timeout: 30_000 });
  await page.locator('input.field:not([type])').fill('red oval');
  await page.getByRole('button', { name: 'Find' }).click();
  await expect(page.getByText('locked')).toBeVisible({ timeout: 30_000 });
  await page.waitForTimeout(8000); // several jumps, and long enough for the upload size to change
  const since = lock.slice(lock.indexOf(true));
  console.log(`locked on ${since.filter(Boolean).length} of ${since.length} frames after selection`);
  expect(since.filter(Boolean).length / since.length).toBeGreaterThan(0.8);
  await expect(page.getByText('locked')).toBeVisible();
  await page.screenshot({ path: `${shots}/07-live-background.png` });

  await page.getByRole('button', { name: 'Record output' }).click();
  await page.waitForTimeout(4000);
  await page.getByRole('button', { name: 'Stop & open in editor' }).click();
  await expect(page.getByText(/^1\/\d+$/)).toBeVisible({ timeout: 60_000 });
  await expect(page.locator('select.field').first()).toContainText('live');
  await page.screenshot({ path: `${shots}/08-recorded.png` });
  expect(errors).toEqual([]);
});
