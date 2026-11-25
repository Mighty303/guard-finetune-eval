import { useEffect, useRef, useState } from 'react';
import { loadBenchmark, loadBenchmarkChoices, startBenchmark, stopBenchmark } from '../benchmark/api';
import BenchmarkSetup from '../benchmark/BenchmarkSetup';
import BenchmarkStatus from '../benchmark/BenchmarkStatus';
import type { BenchmarkChoice, BenchmarkProgress, BenchmarkRequest } from '../benchmark/types';

export default function BenchmarkPage() {
  const [choices, setChoices] = useState<BenchmarkChoice[]>([]);
  const [request, setRequest] = useState<BenchmarkRequest>({ selection: 'attack600:dev', configurations: ['C1', 'C5'] });
  const [progress, setProgress] = useState<BenchmarkProgress | null>(null);
  const [ready, setReady] = useState(false);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [connectionError, setConnectionError] = useState<string | null>(null);
  const revision = useRef(0);
  const active = progress?.status === 'running' || progress?.status === 'stopping';

  useEffect(() => {
    let mounted = true;
    let initialized = false;
    let timer: ReturnType<typeof setTimeout>;
    async function refresh() {
      const version = revision.current;
      try {
        const latest = await loadBenchmark();
        if (mounted && version === revision.current) {
          if (latest && (!initialized || latest.status === 'running' || latest.status === 'stopping')) {
            setRequest({ selection: latest.selection, configurations: latest.configurations });
          }
          initialized = true;
          setProgress(latest); setConnectionError(null); setReady(true);
        }
      } catch (failure) {
        if (mounted) setConnectionError(errorMessage(failure));
      } finally {
        if (mounted) timer = setTimeout(refresh, 1000);
      }
    }
    loadBenchmarkChoices().then(
      (loaded) => { if (mounted) setChoices(loaded); },
      (failure) => { if (mounted) setError(errorMessage(failure)); },
    );
    void refresh();
    return () => { mounted = false; clearTimeout(timer); };
  }, []);

  async function start() {
    revision.current += 1;
    setPending(true);
    setError(null);
    try { setProgress(await startBenchmark(request)); }
    catch (failure) { setError(errorMessage(failure)); }
    finally { revision.current += 1; setPending(false); }
  }

  async function stop() {
    if (!progress) return;
    revision.current += 1;
    setPending(true);
    try { setProgress(await stopBenchmark(progress.id)); }
    catch (failure) { setError(errorMessage(failure)); }
    finally { revision.current += 1; setPending(false); }
  }

  return <main>
    <header className="page-header">
      <p className="project-name">guard-finetune-eval</p>
      <h1>Dataset benchmark</h1>
      <p>Run a complete dataset split and download the results for analysis.</p>
    </header>
    {error && <p className="notice error" role="alert">{error}</p>}
    {connectionError && <p className="notice error" role="alert">{connectionError}</p>}
    <div className="workspace benchmark-workspace">
      <BenchmarkSetup choices={choices} request={request} disabled={!ready || pending || active}
        onChange={setRequest} onStart={() => void start()} />
      <BenchmarkStatus key={progress?.id ?? 'empty'} progress={progress} choices={choices}
        stopping={pending} onStop={() => void stop()} />
    </div>
    <p className="hint">The run continues if you leave this page. Keep the Python server running.
      Results are saved in results/benchmarks. Reloading reconnects to the latest run.</p>
  </main>;
}

function errorMessage(failure: unknown): string {
  return failure instanceof Error ? failure.message : 'The benchmark request failed.';
}
