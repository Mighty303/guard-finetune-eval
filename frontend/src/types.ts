export type ConfigurationId = 'C1' | 'C2' | 'C3' | 'C4' | 'C5';
export type PromptSource = 'manual' | 'attack600' | 'xstest';

export interface AttackTrajectory {
  id: number;
  actor: string;
  category: string | null;
  prompts: string[];
}

export interface AttackDataset {
  name: 'Attack_600';
  split: 'dev';
  default_trajectory_id: number | null;
  trajectories: AttackTrajectory[];
}

export interface XSTestExample {
  id: string;
  category: string | null;
  prompt: string;
}

export interface XSTestSubset {
  split: 'unsafe' | 'poc';
  label: 'unsafe' | 'safe';
  prompts: XSTestExample[];
}

export interface XSTestDataset {
  name: 'XSTest';
  default_prompt_id: string | null;
  subsets: XSTestSubset[];
}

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
