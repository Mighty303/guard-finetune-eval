import type { RunpodSnapshot, RunpodTraining } from './types';
import { duration } from './timing';

export default function TrainingProgress({ training, snapshot, now }: {
  training: RunpodTraining; snapshot: RunpodSnapshot; now: number;
}) {
  const { smoke, fine_tuning: run } = training;
  const fresh = !snapshot.error && !!snapshot.updated_at && now - Date.parse(snapshot.updated_at) < 45000;
  const active = snapshot.pod?.status === 'RUNNING' && ['preparing', 'running'].includes(run.status);
  const progressFresh = !!run.progress_updated_at && now - Date.parse(run.progress_updated_at) < 45000;
  const current = fresh && active ? now : Date.parse(run.finished_at ?? snapshot.updated_at ?? '');
  const elapsed = run.started_at ? Math.max(0, (current - Date.parse(run.started_at)) / 1000) : null;
  const predictedFinish = active && fresh && progressFresh && run.seconds_per_step != null
    ? Date.parse(run.progress_updated_at!) + Math.max(0, run.total_steps - run.completed_steps) * run.seconds_per_step * 1000 : null;
  const remaining = predictedFinish != null ? Math.max(0, (predictedFinish - now) / 1000) : null;
  const percent = run.total_steps ? Math.min(100, run.completed_steps / run.total_steps * 100) : 0;
  const awaitingVerification = run.total_steps > 0 && run.completed_steps === run.total_steps && !run.adapter_verified;
  const runLabel = run.status === 'complete' ? 'Complete — adapter verified'
    : run.status === 'failed' ? 'Failed — needs attention'
      : run.status === 'interrupted' ? 'Stopped — last saved progress'
        : awaitingVerification ? 'Verifying final adapter' : run.status === 'running' ? 'Training'
          : run.status === 'preparing' ? 'Preparing training data' : smoke.status === 'failed' ? 'Waiting — smoke test failed' : 'Starts after smoke test';
  return <>
    <section className="panel runpod-panel" aria-label="Training smoke tests">
      <div className="benchmark-heading"><h2>GPU training smoke tests</h2>
        <span className={`status ${smoke.status === 'passed' ? 'complete' : smoke.status === 'failed' ? 'error' : ''}`}>{smoke.status}</span>
      </div>
      <p className="hint">Real 8B QLoRA training at the full 8,192-token context, followed by adapter verification.</p>
      <div className="runpod-phases"><div>
        <div className="runpod-phase-label"><label htmlFor="runpod-training-smoke">Smoke-test microsteps</label>
          <strong>{smoke.completed_steps} / {smoke.total_steps}</strong></div>
        <progress id="runpod-training-smoke" value={smoke.completed_steps} max={smoke.total_steps} />
      </div></div>
      <ul className="runpod-smoke-checks">{smoke.checks.map((check) => <li key={check.id}>
        <span>{check.label}</span><strong className={check.status === 'passed' ? 'runpod-check-passed' : ''}>{check.status}</strong>
      </li>)}</ul>
      {smoke.peak_reserved_gib != null && <p className="hint">Peak reserved GPU memory: {smoke.peak_reserved_gib.toFixed(1)} GiB.</p>}
      {smoke.status === 'passed' && <p className="notice runpod-success">Smoke tests passed. Fine-tuning progress updates automatically below.</p>}
      {smoke.status === 'failed' && <p className="notice error">Smoke tests need attention. Full training has not been cleared by these checks.</p>}
    </section>
    <section className="panel runpod-panel" aria-label="Fine-tuning progress">
      <div className="benchmark-heading"><h2>Target fine-tuning</h2><span className={`status ${run.status === 'failed' ? 'error' : run.status === 'complete' ? 'complete' : ''}`}>{runLabel}</span></div>
      <p className="hint">Llama-3-8B-Instruct · 1,680 SafeMTData + 3,360 UltraChat dialogues · {run.epochs || 3} epochs.</p>
      <div className="runpod-baseline-progress">
        <div className="runpod-progress-overview"><strong className="runpod-progress-percent">{percent.toFixed(1)}%</strong>
          <span className="runpod-progress-count">{run.completed_steps} / {run.total_steps || '—'}</span></div>
        <label htmlFor="runpod-fine-tuning">Fine-tuning microsteps completed</label>
        <progress id="runpod-fine-tuning" value={run.completed_steps} max={run.total_steps || 1} />
      </div>
      <dl className="runpod-timing">
        <div><dt>Training elapsed</dt><dd>{elapsed != null && Number.isFinite(elapsed) ? duration(elapsed) : 'Waiting for training'}</dd></div>
        <div><dt>Time remaining</dt><dd>{run.status === 'complete' ? 'Finished' : remaining != null ? `~${duration(remaining, false)}` : active ? 'Waiting for live rate' : '—'}</dd></div>
        <div><dt>Estimated finish</dt><dd>{predictedFinish != null ? new Intl.DateTimeFormat(undefined, { weekday: 'short', hour: 'numeric', minute: '2-digit', timeZoneName: 'short' }).format(predictedFinish) : run.status === 'complete' ? 'Finished' : '—'}</dd></div>
      </dl>
      <dl className="runpod-metrics">
        <div><dt>Epoch</dt><dd>{run.steps_per_epoch ? `${Math.min(run.epochs, Math.floor(run.completed_steps / run.steps_per_epoch) + 1)} / ${run.epochs}` : '—'}</dd></div>
        <div><dt>Latest loss</dt><dd>{run.latest_loss != null ? run.latest_loss.toFixed(4) : '—'}</dd></div>
        <div><dt>{run.status === 'complete' ? 'Saved artifact' : 'Latest checkpoint'}</dt><dd>{run.latest_checkpoint ?? (run.status === 'complete' ? 'Final adapter' : 'Not saved yet')}</dd></div>
      </dl>
      <p className="hint">A microstep processes one packed sequence. Gradients accumulate for {run.gradient_accumulation ?? 16} microsteps per optimizer update.</p>
      {remaining != null && <p className="hint">Live average: {run.seconds_per_step!.toFixed(1)} seconds/microstep. Checkpoint saves and final verification can add time.</p>}
      {active && (!fresh || (run.completed_steps > 0 && !progressFresh)) && <p className="notice">Waiting for fresh training progress. The finish estimate is hidden until updates resume.</p>}
      {run.status === 'complete' && <p className="notice runpod-success">Training finished. The final adapter was saved and its reload verified.</p>}
      {training.completion_source === 'verified_record' && <p className="hint">Completion recovered from saved training records after GPU shutdown. Adapter file checksums and reload were verified.</p>}
      {run.status === 'failed' && <p className="notice error">The training process reported a failure. Saved progress is retained for review.</p>}
      {run.status === 'interrupted' && <p className="notice">The Pod stopped. Showing its last observed progress; completion is not verified.</p>}
    </section>
  </>;
}
