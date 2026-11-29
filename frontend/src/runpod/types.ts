export interface RunpodPhase {
  id: string;
  label: string;
  completed: number;
  total: number;
  status: string;
  errors: number;
}

export interface RunpodDatasetProgress {
  id: 'attack600' | 'xstest_safe' | 'xstest_unsafe';
  completed_items: number;
  total_items: number;
  partial_items: number;
  completed_evaluations: number;
  saved_evaluations: number;
  total_evaluations: number;
  errors: number;
}

export interface RunpodSnapshot {
  connection: 'unconfigured' | 'connecting' | 'connected';
  updated_at: string | null;
  error: string | null;
  pod: { id: string; name: string; status: string; location: string; hourly_usd: number } | null;
  balance_usd: number | null;
  balance_error: string | null;
  gpu: { name: string; total_mib: number; used_mib: number; utilization_percent: number } | null;
  training?: RunpodTraining | null;
  qualification: {
    id: string;
    status: 'running' | 'passed' | 'failed' | 'not_started' | 'interrupted';
    phases: RunpodPhase[];
    errors: number;
    comparison_complete: boolean;
    differing_cases: number[];
    log_tail: string | null;
    expected_baseline_cases: number;
    collected_baseline_reports: number;
    configuration_label?: 'C1–C5' | 'C6–C10';
    pipeline_stage?: string | null;
    baseline_started_at?: string | null;
    baseline_finished_at?: string | null;
    dataset_progress?: RunpodDatasetProgress[] | null;
    dataset_progress_updated_at?: string | null;
  } | null;
  desktop_notifications: boolean;
  notification_error: string | null;
  target: { pod_id: string; results_dir: string };
}

export interface RunpodTraining {
  id: string;
  stage: string;
  completion_source?: 'verified_record';
  smoke: {
    status: 'pending' | 'running' | 'passed' | 'failed';
    completed_steps: number;
    total_steps: number;
    checks: { id: string; label: string; status: 'pending' | 'passed' | 'failed' }[];
    peak_reserved_gib: number | null;
  };
  fine_tuning: {
    status: 'not_started' | 'preparing' | 'running' | 'complete' | 'failed' | 'interrupted';
    completed_steps: number;
    total_steps: number;
    epochs: number;
    steps_per_epoch: number;
    gradient_accumulation: number | null;
    latest_loss: number | null;
    started_at: string | null;
    finished_at: string | null;
    progress_updated_at: string | null;
    seconds_per_step: number | null;
    smoke_estimated_seconds: number | null;
    latest_checkpoint: string | null;
    adapter_verified: boolean;
  };
}

export interface TrainingCompletionRecord {
  schema_version: number;
  pod_id: string;
  results_dir: string;
  job_id: string;
  verified_at: string;
  adapter_files_verified: number;
  adapter_sha256: string;
  training: RunpodTraining;
}
