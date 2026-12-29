import { defineConfig } from '@playwright/test';

// Run ./start.sh first. Uses a fake camera for Live mode.
export default defineConfig({
  testDir: 'e2e', timeout: 240_000, workers: 1, reporter: 'line',
  use: { baseURL: 'http://127.0.0.1:3300', viewport: { width: 1500, height: 1000 }, screenshot: 'only-on-failure', permissions: ['camera'],
    launchOptions: { args: ['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream'] } },
});
