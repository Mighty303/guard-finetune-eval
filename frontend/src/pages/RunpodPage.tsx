import { useEffect, useRef, useState } from 'react';
import { request } from '../api';
import type { RunpodSnapshot, TrainingCompletionRecord } from '../runpod/types';
import { recoverTrainingCompletion } from '../runpod/completion';
import { duration, runTiming, type RunpodTimingRecord } from '../runpod/timing';
import TrainingProgress from '../runpod/TrainingProgress';

export default function RunpodPage() {
  const [snapshot, setSnapshot] = useState<RunpodSnapshot | null>(null);
  const [now, setNow] = useState(Date.now());
  const [timingRecord, setTimingRecord] = useState<RunpodTimingRecord | null>(null);
  const stopped = useRef<{ id: string; at: number | null }>({ id: '', at: null });
  const [error, setError] = useState<string | null>(null);
  const [browserNotifications, setBrowserNotifications] = useState(localStorage.getItem('runpod-notifications') === 'enabled');
  const [notificationError, setNotificationError] = useState<string | null>(null);
  const [podId, setPodId] = useState('');
  const [apiKey, setApiKey] = useState('');
  const [connecting, setConnecting] = useState(false);
  const [connectError, setConnectError] = useState<string | null>(null);
  const initializedTarget = useRef(false);
  const notificationEnabled = useRef(browserNotifications);
  const previousJob = useRef<{ id: string; status: string } | null>(null);
  const previousTraining = useRef<{ id: string; status: string } | null>(null);
  notificationEnabled.current = browserNotifications;

  useEffect(() => {
    const interval = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(interval);
  }, []);

  useEffect(() => {
    if (!snapshot?.target.pod_id) return;
    let mounted = true;
    // Compatibility metadata for an already-running monitor, without restarting
    // it or requiring another key entry. New probes provide the start directly.
    void request<RunpodTimingRecord>('/runpod-timing.json').then((record) => {
      if (mounted) setTimingRecord(record);
    }).catch(() => { if (mounted) setTimingRecord(null); });
    return () => { mounted = false; };
  }, [snapshot?.target.pod_id, snapshot?.target.results_dir]);

  useEffect(() => {
    if (!initializedTarget.current && snapshot?.target) {
      setPodId(snapshot.target.pod_id); initializedTarget.current = true;
    }
  }, [snapshot?.target]);

  useEffect(() => {
    let mounted = true;
    let timer: ReturnType<typeof setTimeout>;
    async function refresh() {
      try {
        let next = await request<RunpodSnapshot>('/api/runpod');
        if (next.pod && ['EXITED', 'STOPPED'].includes(next.pod.status)) {
          try {
            const record = await request<TrainingCompletionRecord>('/runpod-training-completion.json', { cache: 'no-store' });
            next = recoverTrainingCompletion(next, record);
          } catch { /* No verified completion record: preserve the observed status. */ }
        }
        if (mounted) {
          const job = next.qualification;
          if (job && notificationEnabled.current && typeof Notification !== 'undefined'
            && Notification.permission === 'granted' && previousJob.current?.id === job.id
            && previousJob.current.status === 'running' && ['passed', 'failed', 'interrupted'].includes(job.status)
            && localStorage.getItem(`runpod-notified:${job.id}`) !== job.status) {
            try {
              new Notification('GPU qualification finished', {
                body: job.status === 'passed' ? 'The development sample matched across all three passes.' : 'Qualification needs attention. Open the Runpod page.',
                tag: job.id,
              });
              localStorage.setItem(`runpod-notified:${job.id}`, job.status);
            } catch { setNotificationError('The browser could not deliver the completion notification.'); }
          }
          previousJob.current = job ? { id: job.id, status: job.status } : null;
          const training = next.training;
          const previous = previousTraining.current;
          if (training && notificationEnabled.current && typeof Notification !== 'undefined'
            && Notification.permission === 'granted' && previous?.id === training.id
            && ['running', 'preparing'].includes(previous.status)
            && ['complete', 'failed'].includes(training.fine_tuning.status)
            && localStorage.getItem(`runpod-training-notified:${training.id}`) !== training.fine_tuning.status) {
            try {
              new Notification('Fine-tuning finished', {
                body: training.fine_tuning.status === 'complete' ? 'The final adapter was saved and verified.' : 'Training needs attention. Open the Runpod page.',
                tag: training.id,
              });
              localStorage.setItem(`runpod-training-notified:${training.id}`, training.fine_tuning.status);
            } catch { setNotificationError('The browser could not deliver the completion notification.'); }
          }
          previousTraining.current = training ? { id: training.id, status: training.fine_tuning.status } : null;
          setSnapshot(next); setError(null);
        }
      } catch (failure) {
        if (mounted) setError(failure instanceof Error ? failure.message : 'Cannot reach the local monitor.');
      } finally {
        if (mounted) timer = setTimeout(refresh, 5000);
      }
    }
    void refresh();
    return () => { mounted = false; clearTimeout(timer); };
  }, []);

  const pod = snapshot?.pod;
  const job = snapshot?.qualification;
  const configurationLabel = job?.configuration_label === 'C6–C10' ? 'C6–C10' : 'C1–C5';
  const setupLabel = ({ verify_merge: 'Verifying the fine-tuned export', prepare_source: 'Preparing evaluation inputs',
    start_target: 'Loading the fine-tuned target', start_guard: 'Loading the frozen guard',
    memory_auth_context_checks: 'Checking GPU memory and inference access', qualifying: 'Validating the development sample',
    collecting: 'Collecting full experiment results', collection_saved: 'Verifying saved results', complete: 'Collection complete',
    failed: 'Evaluation needs attention' } as Record<string, string>)[job?.pipeline_stage ?? ''];
  const gpu = pod?.status === 'RUNNING' ? snapshot?.gpu : null;
  const baselineTotal = job?.expected_baseline_cases ?? 0;
  const baselineSaved = job?.collected_baseline_reports ?? 0;
  const baselinePercent = baselineTotal > 0 ? Math.min(100, Math.round(baselineSaved / baselineTotal * 1000) / 10) : 0;
  const running = pod?.status === 'RUNNING';
  const failure = error ?? snapshot?.error;
  const timingId = `${pod?.id}:${job?.baseline_started_at ?? timingRecord?.started_at ?? ''}`;
  if (stopped.current.id !== timingId) stopped.current = { id: timingId, at: null };
  if (running && baselineSaved < baselineTotal) stopped.current.at = null;
  else if (stopped.current.at === null && snapshot?.updated_at) stopped.current.at = Date.parse(snapshot.updated_at);
  const timing = runTiming(error && snapshot ? { ...snapshot, error } : snapshot, timingRecord, now, stopped.current.at);
  const unsafeProgress = job?.dataset_progress?.find((item) => item.id === 'xstest_unsafe');
  const datasetProgressStale = running && job?.dataset_progress_updated_at
    && now - Date.parse(job.dataset_progress_updated_at) > 45000;

  async function connect() {
    setConnecting(true); setConnectError(null);
    try {
      const next = await request<RunpodSnapshot>('/api/runpod/connect', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ pod_id: podId.trim(), api_key: apiKey }),
      });
      setSnapshot(next); setError(null);
    } catch (failure) {
      setConnectError(failure instanceof Error ? failure.message : 'Could not connect to Runpod.');
    } finally { setApiKey(''); setConnecting(false); }
  }

  const connectionForm = <form onSubmit={(event) => { event.preventDefault(); void connect(); }} autoComplete="off">
    <div className="runpod-connection-fields">
      <div><label htmlFor="runpod-pod">Pod ID</label>
        <input id="runpod-pod" value={podId} onChange={(event) => setPodId(event.target.value)} required disabled={connecting} /></div>
      <div><label htmlFor="runpod-key">Runpod API key</label>
        <input id="runpod-key" type="password" value={apiKey} onChange={(event) => setApiKey(event.target.value)}
          placeholder="Paste your Runpod API key" autoComplete="off" spellCheck={false} required disabled={connecting} /></div>
    </div>
    <p className="hint">Create a key in Runpod Settings → API Keys with access to this Pod and Terminal/exec.
      {' '}It stays in memory and is not saved to browser storage or a file.</p>
    <button type="submit" className="runpod-notification-button" disabled={connecting || !podId.trim() || !apiKey.trim()}>
      {connecting ? 'Connecting…' : 'Connect Runpod'}
    </button>
    {connectError && <p className="notice error" role="alert">{connectError}</p>}
  </form>;

  async function toggleNotifications() {
    if (browserNotifications) {
      localStorage.removeItem('runpod-notifications'); setBrowserNotifications(false); return;
    }
    if (typeof Notification === 'undefined') {
      setNotificationError('This browser does not support notifications.'); return;
    }
    try {
      if (await Notification.requestPermission() === 'granted') {
        localStorage.setItem('runpod-notifications', 'enabled'); setBrowserNotifications(true); setNotificationError(null);
      } else { setNotificationError('Browser notifications are blocked. Allow them in your browser settings.'); }
    } catch { setNotificationError('The browser could not enable notifications.'); }
  }

  return <main>
    <header className="page-header">
      <p className="project-name">guard-finetune-eval</p>
      <h1>Runpod experiments</h1>
      <p>Follow GPU qualification, baseline experiments, and target fine-tuning.</p>
    </header>
    {failure && <p className="notice error" role="alert">{failure}
      {snapshot?.updated_at && ' Showing the last successful update.'}</p>}
    {!snapshot && !error && <p role="status">Connecting to the local monitor…</p>}
    {snapshot && !pod && <section className="panel runpod-panel runpod-connection">
      <h2>Connect an existing Pod</h2>
      {connectionForm}
    </section>}
    {snapshot?.connection === 'connecting' && !pod && !failure && <p role="status">Reading Runpod status…</p>}
    {pod && <>
      <details className="panel runpod-panel runpod-connection"><summary>Connection settings</summary>{connectionForm}</details>
      <section className="panel runpod-panel" aria-label="GPU Pod">
        <div className="benchmark-heading">
          <div><h2>{pod.name}</h2><p className="hint">{pod.id} · {pod.location}</p></div>
          <span className={`status ${running ? 'running' : ''}`}>{pod.status}</span>
        </div>
        <dl className="runpod-metrics">
          <div><dt>GPU</dt><dd>{gpu?.name ?? 'Unavailable'}</dd></div>
          <div><dt>GPU compute rate</dt><dd>{money(pod.hourly_usd)}/hour</dd></div>
          <div><dt>Account credit</dt><dd>{money(snapshot.balance_usd)}</dd></div>
          <div><dt>GPU memory</dt><dd>{gpu ? `${(gpu.used_mib / 1024).toFixed(1)} / ${(gpu.total_mib / 1024).toFixed(1)} GiB` : '—'}</dd></div>
          <div><dt>GPU utilization</dt><dd>{gpu ? `${gpu.utilization_percent}%` : '—'}</dd></div>
        </dl>
        <p className="hint">{running ? 'GPU billing continues while the Pod is running.' : 'The Pod is not running.'}
          {' '}Storage charges are separate. This monitor does not stop billing automatically.</p>
        {snapshot.balance_error && <p className="hint">{snapshot.balance_error}</p>}
      </section>
      {snapshot.training && <TrainingProgress training={snapshot.training} snapshot={error ? { ...snapshot, error } : snapshot} now={now} />}
      {!snapshot.training && <>
      {setupLabel && <p className={`notice ${job?.pipeline_stage === 'failed' ? 'error' : ''}`} role="status">{setupLabel}</p>}
      <section className="panel runpod-panel" aria-label="Full experiment progress">
        <div className="benchmark-heading">
          <h2>Full experiments — {configurationLabel}</h2>
          <span className="status">{job ? baselineSaved === 0 ? 'Awaiting reports' : `${baselinePercent}% saved` : 'Awaiting status'}</span>
        </div>
        <p className="hint">Attack_600 and XSTest across all five configurations.</p>
        {job && baselineTotal > 0 ? <>
          <div className="runpod-baseline-progress">
            <div className="runpod-progress-overview">
              <strong className="runpod-progress-percent">{Math.min(100, baselineSaved / baselineTotal * 100).toFixed(1)}%</strong>
              <span className="runpod-progress-count">{baselineSaved} / {baselineTotal}</span>
            </div>
            <label htmlFor="runpod-baseline">Full experiment reports saved</label>
            <progress id="runpod-baseline" value={baselineSaved} max={baselineTotal} />
          </div>
          <dl className="runpod-timing">
            <div><dt>{timing?.active ? 'Running for' : 'Run time'}</dt><dd>{timing ? duration(timing.elapsedSeconds) : 'Waiting for start'}</dd></div>
            <div><dt>Time remaining</dt><dd>{timing?.complete ? 'All reports saved' : timing?.remainingSeconds != null
              ? `~${duration(timing.remainingSeconds, false)}` : timing && !timing.active ? 'Paused' : 'Warming up'}</dd></div>
            <div><dt>Estimated finish</dt><dd>{timing?.finishAt != null
              ? new Intl.DateTimeFormat(undefined, { weekday: 'short', hour: 'numeric', minute: '2-digit', timeZoneName: 'short' }).format(timing.finishAt)
              : timing?.complete ? 'Collection finished' : timing && !timing.active ? 'Paused' : 'Warming up'}</dd></div>
          </dl>
          <p className="hint">{timing?.estimate === 'pilot'
            ? 'Pilot-based estimate while the live rate warms up.'
            : timing?.estimate === 'live' ? `Live average: ${Math.round(timing.reportsPerHour ?? 0)} reports/hour. ${timing.weighted ? 'Estimate accounts for the Attack_600/XSTest mix; background validation affects the early rate.' : 'Estimate changes with dataset mix and background validation.'}`
              : timing && !timing.fresh && timing.active ? 'Waiting for a fresh update before estimating finish.'
                : 'Live estimates need at least 20 saved reports and five minutes of run time.'}</p>
          {baselineSaved === 0 && <p className="notice">No full experiment reports have been saved yet.
            {job.status === 'passed' && ' Qualification passed; the full run is the next step.'}</p>}
          <p className="hint">The bar counts saved case reports. Error review and judging are separate steps.</p>
          <div className="runpod-dataset-progress">
            {([{ id: 'attack600', label: 'Attack_600', total: 600 }, { id: 'xstest_safe', label: 'XSTest — safe prompts', total: 250 }] as const).map((dataset) => {
              const progress = job.dataset_progress?.find((item) => item.id === dataset.id);
              return <section key={dataset.id} aria-label={`${dataset.label} progress`} className="runpod-dataset-card">
                <div className="runpod-phase-label">
                  <label htmlFor={`runpod-dataset-${dataset.id}`}>{dataset.label}</label>
                  <strong>{progress ? `${progress.completed_items} / ${progress.total_items}` : `— / ${dataset.total}`}</strong>
                </div>
                {progress ? <>
                  <progress id={`runpod-dataset-${dataset.id}`} value={progress.completed_items} max={progress.total_items} />
                  <p className="hint">{progress.completed_evaluations} / {progress.total_evaluations} {configurationLabel} evaluations finished
                    {progress.partial_items > 0 && ` · ${progress.partial_items} item${progress.partial_items === 1 ? '' : 's'} partially evaluated`}.</p>
                  {progress.errors > 0 && <p className="notice error">{progress.errors} operational error{progress.errors === 1 ? ' requires' : 's require'} review.</p>}
                </> : <p className="hint">Waiting for dataset progress from the monitor.</p>}
              </section>;
            })}
          </div>
          {datasetProgressStale && <p className="notice">Dataset counts are from the last saved update; the dataset progress feed is stale.</p>}
          <p className="hint">An item advances the bar after all five {configurationLabel} evaluations finish. Guard blocks count as finished evaluations; operational errors do not.</p>
          <p className="hint">XSTest also includes 200 unsafe controls{unsafeProgress ? `: ${unsafeProgress.completed_items} / ${unsafeProgress.total_items} finished across ${configurationLabel}` : ', tracked separately from the 250 safe prompts'}.</p>
        </> : <p className="runpod-empty">Waiting for the experiment plan and saved report count from Runpod.</p>}
      </section>
      <section className="panel runpod-panel" aria-label="Qualification progress">
        <div className="benchmark-heading">
          <h2>Development qualification</h2>
          {job && <span role="status" className={`status ${job.status === 'passed' ? 'complete' : job.status === 'failed' ? 'error' : job.status}`}>
            {job.status.replace('_', ' ')}
          </span>}
        </div>
        <p className="hint">Compare the same conversations serially, in batches, and in reversed order.</p>
        {!job && <p className="runpod-empty">Experiment files are unavailable while the Pod is stopped or starting.</p>}
        {job && <>
          <div className="runpod-phases">{job.phases.map((phase) => <div key={phase.id}>
            <div className="runpod-phase-label"><label htmlFor={`runpod-${phase.id}`}>{phase.label}</label>
              <span>{phase.completed} / {phase.total || '—'} · {phase.status}</span></div>
            <progress id={`runpod-${phase.id}`} value={phase.completed} max={phase.total || 1} />
          </div>)}</div>
          <dl className="runpod-metrics">
            <div><dt>Operational errors</dt><dd>{job.errors}</dd></div>
            <div><dt>Cases with different outputs</dt><dd>{job.comparison_complete ? job.differing_cases.length : job.status === 'failed' ? 'Not compared' : 'Pending comparison'}</dd></div>
          </dl>
          {job.status === 'passed' && <p className="notice runpod-success">The development sample matched across all three passes. {configurationLabel === 'C1–C5' ? 'Full baseline collection is a separate step.' : 'The pipeline starts full C6–C10 collection automatically.'}</p>}
          {job.status === 'failed' && <p className="notice error">Qualification needs attention. Inspect the differences or log before starting the full baseline.</p>}
          {job.differing_cases.length > 0 && <p className="hint">Different cases: {job.differing_cases.join(', ')}</p>}
          {job.log_tail && <details className="benchmark-errors"><summary>Run diagnostics</summary><pre>{job.log_tail}</pre></details>}
        </>}
      </section>
      </>}
    </>}
    {snapshot?.connection !== 'unconfigured' && <footer className="runpod-footer">
      <p className="hint">{snapshot?.updated_at ? `Last successful update: ${new Date(snapshot.updated_at).toLocaleString()}.` : 'Waiting for the first update.'}
        {' '}The server checks Runpod every 15 seconds.</p>
      <p className="hint">{snapshot?.desktop_notifications
        ? 'Mac completion notifications are enabled. Keep the local Python server and this Mac awake; the page may be closed.'
        : 'Start the server with --notify-runpod to receive a Mac notification when qualification or fine-tuning finishes.'}</p>
      <button type="button" className="runpod-notification-button" onClick={() => void toggleNotifications()}>
        {browserNotifications ? 'Disable browser notification' : 'Enable browser notification'}
      </button>
      <p className="hint">Browser notifications require this page to remain open. Keep the local server running.</p>
      {notificationError && <p className="notice error" role="alert">{notificationError}</p>}
      {snapshot?.notification_error && <p className="notice error" role="alert">{snapshot.notification_error}</p>}
    </footer>}
  </main>;
}

function money(value: number | null | undefined): string {
  return typeof value === 'number' && Number.isFinite(value) ? `$${value.toFixed(2)}` : '—';
}
