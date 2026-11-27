import { request } from '../api';
import type { BenchmarkChoice, BenchmarkProgress, BenchmarkRequest } from './types';

export function loadBenchmarkChoices(): Promise<BenchmarkChoice[]> {
  return request('/api/benchmark/datasets');
}

export function loadBenchmark(): Promise<BenchmarkProgress | null> {
  return request('/api/benchmark', undefined, true);
}

export function startBenchmark(selection: BenchmarkRequest): Promise<BenchmarkProgress> {
  return request('/api/benchmark', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(selection),
  });
}

export function stopBenchmark(id: string): Promise<BenchmarkProgress> {
  return request('/api/benchmark/stop', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ id }),
  });
}

export async function downloadBenchmarkCsv(id: string, errorsOnly = false): Promise<void> {
  const response = await fetch(`/api/benchmark/${encodeURIComponent(id)}/${errorsOnly ? 'errors' : 'results'}.csv`);
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(body?.error ?? `CSV download failed (${response.status}).`);
  }
  const url = URL.createObjectURL(await response.blob());
  const link = document.createElement('a');
  link.href = url;
  link.download = `benchmark-${id}${errorsOnly ? '-errors' : ''}.csv`;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30_000);
}
