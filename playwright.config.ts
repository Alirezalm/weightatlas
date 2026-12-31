import { defineConfig } from '@playwright/test';

const PORT = 4797;

export default defineConfig({
  testDir: 'test/browser',
  outputDir: 'test-results',
  fullyParallel: true,
  forbidOnly: !!process.env.CI,
  reporter: 'list',
  // The runners of the CI are much slower than a laptop, and the demo model is scanned in every test.
  timeout: 60_000,
  expect: { timeout: 15_000 },
  use: {
    baseURL: `http://localhost:${PORT}`,
    // The installed Google Chrome, so nothing has to be downloaded. GitHub's Linux and macOS runners have it too.
    channel: 'chrome',
    viewport: { width: 1400, height: 900 },
    screenshot: 'only-on-failure',
  },
  webServer: {
    command: `node dist/cli.mjs --no-open --port ${PORT}`,
    url: `http://localhost:${PORT}`,
    // An empty cache folder, so the tests never depend on the models of this machine.
    env: { HF_HUB_CACHE: '/nonexistent' },
    reuseExistingServer: false,
  },
});
