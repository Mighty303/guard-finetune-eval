import type { RunpodSnapshot, TrainingCompletionRecord } from './types';

export function recoverTrainingCompletion(snapshot: RunpodSnapshot, record: TrainingCompletionRecord): RunpodSnapshot {
  const run = record?.training?.fine_tuning;
  if (!['EXITED', 'STOPPED'].includes(snapshot.pod?.status ?? '') || record?.schema_version !== 1
    || record.pod_id !== snapshot.pod?.id || record.pod_id !== snapshot.target.pod_id
    || record.results_dir !== snapshot.target.results_dir || record.job_id !== record.training?.id
    || (snapshot.training && record.job_id !== snapshot.training.id)
    || record.training?.completion_source !== 'verified_record' || run?.status !== 'complete'
    || run.adapter_verified !== true || !Number.isSafeInteger(run.total_steps) || run.total_steps <= 0
    || run.completed_steps !== run.total_steps || !Number.isFinite(run.latest_loss)
    || !Number.isSafeInteger(record.adapter_files_verified) || record.adapter_files_verified < 2
    || typeof record.adapter_sha256 !== 'string' || !/^[0-9a-f]{64}$/.test(record.adapter_sha256)
    || !Number.isFinite(Date.parse(record.verified_at)) || !Number.isFinite(Date.parse(run.finished_at ?? ''))
    || !Array.isArray(record.training.smoke?.checks)) return snapshot;
  return { ...snapshot, training: record.training };
}
