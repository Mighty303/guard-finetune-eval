module.exports = {
  testDir: __dirname,
  testMatch: 'browser-check.spec.cjs',
  outputDir: '/private/tmp/guard-comparison-browser-output',
  use: { browserName: 'chromium', channel: 'chrome' },
};
