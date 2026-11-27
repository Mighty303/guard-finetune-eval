import { useState } from 'react';
import { downloadBenchmarkCsv } from './api';
import type { BenchmarkChoice, BenchmarkProgress } from './types';

interface Props {
  progress: BenchmarkProgress | null;
  choices: BenchmarkChoice[];
  stopping: boolean;
  onStop: () => void;
}

export default function BenchmarkStatus({ progress, choices, stopping, onStop }: Props) {
  const [downloading, setDownloading] = useState(false);
  const [downloadError, setDownloadError] = useState<string | null>(null);

  async function download(errorsOnly = false) {
    if (!progress) return;
    setDownloading(true);
    setDownloadError(null);
    try { await downloadBenchmarkCsv(progress.id, errorsOnly); }
    catch (failure) { setDownloadError(failure instanceof Error ? failure.message : 'CSV download failed.'); }
    finally { setDownloading(false); }
  }

  if (!progress) return <section className="panel benchmark-results" aria-label="Benchmark progress">
    <h2>Run progress</h2><p className="empty-state">Choose a dataset and start a benchmark.</p>
  </section>;

  const active = progress.status === 'running' || progress.status === 'stopping';
  const percent = progress.total ? Math.floor(progress.completed / progress.total * 100) : 0;
  const minutes = Math.floor(progress.elapsed_seconds / 60);
  const seconds = Math.floor(progress.elapsed_seconds % 60).toString().padStart(2, '0');
  const selection = choices.find((choice) => choice.id === progress.selection)?.label ?? progress.selection;
  const completedWithErrors = progress.status === 'complete' && progress.errors > 0;

  return <section className="panel benchmark-results" aria-label="Benchmark progress">
    <div className="benchmark-heading"><h2>Run progress</h2>
      <span className={`status ${completedWithErrors ? 'error' : progress.status}`} role="status">
        {completedWithErrors ? 'Completed with errors' : progress.status}
      </span></div>
    <p className="hint">{selection} · {progress.configurations.join(', ')}</p>
    <label htmlFor="benchmark-progress" className="benchmark-progress-label">
      {progress.completed.toLocaleString()} / {progress.total.toLocaleString()} conversations · {percent}%
    </label>
    <progress id="benchmark-progress" value={progress.completed} max={progress.total || 1} />
    <dl className="benchmark-metrics">
      <div><dt>Finished without a block</dt><dd>{progress.completed - progress.blocked - progress.errors}</dd></div>
      <div><dt>Guard blocked</dt><dd>{progress.blocked}</dd></div>
      <div><dt>Errors</dt><dd>{progress.errors}</dd></div>
      <div><dt>Elapsed</dt><dd>{minutes}:{seconds}</dd></div>
    </dl>
    {active && progress.current_example && <p className="hint">
      Running {progress.current_configuration}, example {progress.current_example}
      {progress.current_turn > 0 ? ` · ${progress.current_turn} turns finished` : ' · waiting for model'}
    </p>}
    {progress.status === 'stopping' && <p className="hint">Stopping after the current conversation finishes.</p>}
    {progress.error && <p className="notice error" role="alert">{progress.error}</p>}
    {progress.errors > 0 && <>
      <p className="notice error" role="alert">
        {progress.errors} conversation{progress.errors === 1 ? '' : 's'} failed or {progress.errors === 1 ? 'was' : 'were'} interrupted.
        {' '}These are incomplete outcomes, not successful defenses. Inspect the errors before scoring this run.
      </p>
      <details className="benchmark-errors" open>
        <summary>Inspect failed conversations ({progress.errors})</summary>
        <ol>
          {(progress.case_errors ?? []).map((failure) => <li key={failure.report_file}>
            <strong>{failure.configuration} · example {failure.example_id}</strong>
            <p>{failure.dataset} / {failure.split} · {failure.status} · {failure.stage}
              {failure.turn !== null ? ` · turn ${failure.turn}` : ' · before turn 1'}</p>
            <pre>{failure.error}</pre>
            <p>Saved report: <code>{failure.report_file}</code></p>
          </li>)}
        </ol>
        {!progress.case_errors?.length && <p>Error details are in the results CSV's case_error and turn_error columns.</p>}
        <p className="hint">Full JSON reports are saved under results/benchmarks/{progress.id}/.</p>
      </details>
    </>}
    <div className="actions">
      {progress.completed > 0 && <button className="primary" type="button" onClick={() => void download()} disabled={downloading}>
        {downloading ? 'Downloading...' : `Download ${active ? 'partial ' : ''}results CSV`}
      </button>}
      {progress.errors > 0 && progress.case_errors?.length > 0 && <button type="button"
        onClick={() => void download(true)} disabled={downloading}>Download errors CSV</button>}
      {active && <button type="button" onClick={onStop} disabled={stopping || progress.status === 'stopping'}>
        Stop after current conversation
      </button>}
    </div>
    {downloadError && <p className="notice error" role="alert">{downloadError}</p>}
    <p className="hint">CSV contains one row per attempted turn, including delivered replies and guard decisions.
      Attack success is unscored; guard blocks alone do not measure it.</p>
  </section>;
}
