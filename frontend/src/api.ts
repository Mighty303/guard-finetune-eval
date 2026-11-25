import type { AttackDataset, Configuration, ConfigurationId, RunResult, XSTestDataset } from './types';

class ApiError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
  }
}

export async function request<T>(path: string, init?: RequestInit, allowNull = false): Promise<T> {
  const response = await fetch(path, init);
  let body;
  try { body = await response.json(); }
  catch { throw new ApiError(`Invalid API response (${response.status}). Check the Python server.`, response.status); }
  if (!response.ok || (body === null && !allowNull)) {
    if (response.status === 404 && body?.error === 'Unknown API route.') {
      throw new ApiError('The running Python server is out of date. Stop it and restart: python3 scripts/serve_testing_ui.py. Then refresh this page.', 404);
    }
    throw new ApiError(body?.error ?? `Local API request failed (${response.status}). Check the Python server.`, response.status);
  }
  return body as T;
}

export function loadConfigurations(): Promise<Configuration[]> {
  return request('/api/configurations');
}

async function requestDataset<T>(path: string): Promise<T> {
  try {
    return await request<T>(path);
  } catch (error) {
    if (error instanceof ApiError && error.status === 404) {
      throw new Error('The running Python server is out of date. Stop it and restart: python3 scripts/serve_testing_ui.py. Then refresh this page.');
    }
    throw error;
  }
}

export function loadAttackDataset(): Promise<AttackDataset> {
  return requestDataset('/api/attack600');
}

export function loadXSTestDataset(): Promise<XSTestDataset> {
  return requestDataset('/api/xstest');
}

export function runExperiment(configuration: ConfigurationId, prompts: string[]): Promise<RunResult> {
  return request('/api/run', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ configuration, prompts }),
  });
}
