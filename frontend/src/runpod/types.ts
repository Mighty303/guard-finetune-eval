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
    baseline_started_at?: string | null;
    baseline_finished_at?: string | null;
    dataset_progress?: RunpodDatasetProgress[] | null;
    dataset_progress_updated_at?: string | null;
  } | null;
  desktop_notifications: boolean;
  notification_error: string | null;
  target: { pod_id: string; results_dir: string };
}
