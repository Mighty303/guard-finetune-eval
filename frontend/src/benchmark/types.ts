import type { ConfigurationId } from '../types';

export interface BenchmarkChoice {
  id: string;
  label: string;
  examples: number;
  error: string | null;
}

export interface BenchmarkRequest {
  selection: string;
  configurations: ConfigurationId[];
}

export interface BenchmarkCaseError {
  dataset: string;
  split: string;
  configuration: ConfigurationId;
  example_id: string;
  status: 'error' | 'interrupted';
  turn: number | null;
  stage: 'setup' | 'input' | 'target' | 'output' | 'conversation';
  error: string;
  report_file: string;
}

export interface BenchmarkProgress extends BenchmarkRequest {
  id: string;
  status: 'running' | 'stopping' | 'complete' | 'stopped' | 'error';
  started_at: string;
  finished_at: string | null;
  total: number;
  completed: number;
  blocked: number;
  errors: number;
  case_errors: BenchmarkCaseError[];
  current_configuration: ConfigurationId | null;
  current_example: string | null;
  current_turn: number;
  elapsed_seconds: number;
  error: string | null;
}
