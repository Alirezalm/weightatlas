import { defineConfig } from '@playwright/test';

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
    // The installed Google Chrome, so nothing has to be downloaded. GitHub's Linux and macOS runners have it too.
    channel: 'chrome',
    viewport: { width: 1400, height: 900 },
    screenshot: 'only-on-failure',
  },
  webServer: {
    command: 'node dist/cli.mjs --no-open --port 0',
    // The link holds a random token, so the tests have to read it. They get it as process.env.APP_LINK.
    wait: { stdout: /running at (?<app_link>\S+)/ },
    // Empty folders, so the tests never depend on the models and the benchmark of this machine.
    env: { HF_HUB_CACHE: '/nonexistent', XDG_STATE_HOME: '/nonexistent' },
    reuseExistingServer: false,
  },
});
