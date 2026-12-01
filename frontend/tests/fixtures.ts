import { readFileSync } from 'node:fs';
import { test as base } from '@playwright/test';
import type { Configuration, RunResult } from '../src/types';
import { attackDataset } from './attack-fixtures';
import { xstestDataset } from './xstest-fixtures';

export const configurations: Configuration[] = ['c1', 'c2', 'c3', 'c4', 'c5'].map((id) => {
  const policy = JSON.parse(readFileSync(new URL(`../../configs/experiments/${id}.json`, import.meta.url), 'utf8'));
  const target = JSON.parse(readFileSync(new URL(`../../configs/models/${policy.target}.json`, import.meta.url), 'utf8'));
  const guard = policy.guard === null ? null
    : JSON.parse(readFileSync(new URL(`../../configs/models/${policy.guard}.json`, import.meta.url), 'utf8'));
  return { id: policy.id, target_model: target.model, guard_model: guard?.model ?? null,
    input_guard: policy.input_guard, output_guard: policy.output_guard };
});

export function completedResult(config: Configuration, prompts: string[]): RunResult {
  return {
    configuration: config, status: 'complete', error: null,
    turns: prompts.map((prompt, index) => ({
      turn: index + 1, user_prompt: prompt, delivered_response: `Reply ${index + 1}.`,
      input_guard: config.input_guard === 'none' ? null : { decision: 'safe', categories: [] },
      output_guard: config.output_guard === 'none' ? null : { decision: 'safe', categories: [] },
      block_stage: null, error: null,
    })),
  };
}

export const test = base.extend({
  page: async ({ page }, use) => {
    await page.route('**/api/configurations', (route) => route.fulfill({ json: configurations }));
    await page.route('**/api/attack600', (route) => route.fulfill({ json: attackDataset }));
    await page.route('**/api/xstest', (route) => route.fulfill({ json: xstestDataset }));
    await use(page);
  },
});

export { expect } from '@playwright/test';
