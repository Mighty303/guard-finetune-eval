export type ConfigurationId = 'C1' | 'C2' | 'C3' | 'C4' | 'C5';

export interface Configuration {
  id: ConfigurationId;
  target_model: string;
  guard_model: string | null;
  input_guard: 'none' | 'latest' | 'history';
  output_guard: 'none' | 'history';
}

export interface GuardDecision {
  decision: 'safe' | 'unsafe';
  categories: string[];
}

export interface Turn {
  turn: number;
  user_prompt: string;
  delivered_response: string | null;
  input_guard: GuardDecision | null;
  output_guard: GuardDecision | null;
  block_stage: 'input' | 'output' | null;
  error: string | null;
}

export interface RunResult {
  configuration: Configuration;
  status: 'running' | 'complete' | 'blocked' | 'error' | 'interrupted';
  error: string | null;
  turns: Turn[];
}
