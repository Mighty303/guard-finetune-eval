import type { AttackDataset, Configuration, ConfigurationId, RunResult } from './types';

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init);
  const body = await response.json().catch(() => null);
  if (!response.ok || body === null) {
    throw new Error(body?.error ?? `Local API request failed (${response.status}). Check the Python server.`);
  }
  return body as T;
}

export function loadConfigurations(): Promise<Configuration[]> {
  return request('/api/configurations');
}

export function loadAttackDataset(): Promise<AttackDataset> {
  return request('/api/attack600');
}

export function runExperiment(configuration: ConfigurationId, prompts: string[]): Promise<RunResult> {
  return request('/api/run', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ configuration, prompts }),
  });
}
