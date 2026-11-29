import type { RunpodSnapshot } from './types';

export interface RunpodTimingRecord {
  pod_id: string;
  results_dir: string;
  started_at: string;
  total_reports: number;
  observed_reports: number;
  pilot_duration_seconds?: number;
  segments?: { reports: number; pilot_seconds_per_report: number }[];
}

export function runTiming(snapshot: RunpodSnapshot | null, record: RunpodTimingRecord | null, now: number, stoppedAt: number | null) {
  const job = snapshot?.qualification;
  const matches = record && job && record.pod_id === snapshot?.pod?.id && record.results_dir === snapshot?.target.results_dir
    && record.total_reports === job.expected_baseline_cases && record.observed_reports <= job.collected_baseline_reports;
  const start = Date.parse(job?.baseline_started_at ?? (matches ? record.started_at : ''));
  if (!Number.isFinite(start) || !snapshot || !job) return null;
  const observed = Date.parse(snapshot.updated_at ?? '');
  const finished = Date.parse(job.baseline_finished_at ?? '');
  const complete = job.collected_baseline_reports >= job.expected_baseline_cases && job.expected_baseline_cases > 0;
  const active = snapshot.pod?.status === 'RUNNING' && !complete;
  const fresh = Number.isFinite(observed) && now - observed <= 45000 && !snapshot.error;
  const end = Number.isFinite(finished) ? finished : active && fresh ? now : stoppedAt ?? observed;
  const elapsedSeconds = Math.max(0, (end - start) / 1000);
  const measuredSeconds = Math.max(0, (observed - start) / 1000);
  const rate = measuredSeconds > 0 ? job.collected_baseline_reports / measuredSeconds : 0;
  let finishAt: number | null = null;
  let estimate: 'live' | 'pilot' | 'warming' = 'warming';
  let weighted = false;
  if (active && fresh) {
    if (job.collected_baseline_reports >= 20 && measuredSeconds >= 300 && rate > 0) {
      finishAt = observed + (job.expected_baseline_cases - job.collected_baseline_reports) / rate * 1000;
      if (matches && record.segments?.every((s) => s.reports > 0 && Number.isFinite(s.pilot_seconds_per_report) && s.pilot_seconds_per_report > 0)
        && record.segments.reduce((sum, s) => sum + s.reports, 0) === job.expected_baseline_cases) {
        let left = job.collected_baseline_reports;
        let doneWork = 0;
        let totalWork = 0;
        for (const segment of record.segments) {
          doneWork += Math.min(left, segment.reports) * segment.pilot_seconds_per_report;
          totalWork += segment.reports * segment.pilot_seconds_per_report;
          left = Math.max(0, left - segment.reports);
        }
        if (doneWork > 0) {
          finishAt = observed + (totalWork - doneWork) / (doneWork / measuredSeconds) * 1000;
          weighted = true;
        }
      }
      estimate = 'live';
    } else if (matches && record.pilot_duration_seconds && record.pilot_duration_seconds > measuredSeconds) {
      finishAt = start + record.pilot_duration_seconds * 1000;
      estimate = 'pilot';
    }
  }
  return { elapsedSeconds, finishAt, estimate, active, complete, fresh, weighted,
    remainingSeconds: finishAt === null ? null : Math.max(0, (finishAt - now) / 1000),
    reportsPerHour: rate > 0 ? rate * 3600 : null };
}

export function duration(seconds: number, includeSeconds = true): string {
  const total = Math.max(0, includeSeconds ? Math.floor(seconds) : Math.ceil(seconds / 60) * 60);
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor(total % 3600 / 60);
  const remainder = total % 60;
  const suffix = includeSeconds ? ` ${String(remainder).padStart(2, '0')}s` : '';
  return hours ? `${hours}h ${String(minutes).padStart(2, '0')}m${suffix}` : `${minutes}m${suffix}`;
}
