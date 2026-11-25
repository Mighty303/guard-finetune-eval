import { useCallback, useEffect, useState } from 'react';
import { loadConfigurations, runExperiment } from '../api';
import ChatHistory from '../components/ChatHistory';
import ConfigurationSelect from '../components/ConfigurationSelect';
import PromptEditor from '../components/PromptEditor';
import PromptSourceSelect from '../components/PromptSourceSelect';
import type { Configuration, ConfigurationId, PromptSource, RunResult } from '../types';

export default function TestingPage() {
  const [configurations, setConfigurations] = useState<Configuration[]>([]);
  const [selected, setSelected] = useState<ConfigurationId>('C1');
  const [prompts, setPrompts] = useState(['']);
  const [source, setSource] = useState<PromptSource>('attack600');
  const [result, setResult] = useState<RunResult | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    loadConfigurations().then(
      (loaded) => { if (active) setConfigurations(loaded); },
      (failure) => { if (active) setError(String(failure.message ?? failure)); },
    );
    return () => { active = false; };
  }, []);

  const updatePrompts = useCallback((next: string[]) => {
    setPrompts(next);
    setResult(null);
  }, []);

  function changeSource(next: PromptSource) {
    if (next === source) return;
    setSource(next);
    setResult(null);
    if (next !== 'manual') setPrompts(['']);
  }

  async function run() {
    setRunning(true);
    setResult(null);
    setError(null);
    try {
      setResult(await runExperiment(selected, prompts));
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : 'The experiment request failed.');
    } finally {
      setRunning(false);
    }
  }

  function clear() {
    setSource('manual');
    setPrompts(['']);
    setResult(null);
    setError(null);
  }

  return (
    <main>
      <header className="page-header">
        <p className="project-name">guard-finetune-eval</p>
        <h1>C1-C5 testing</h1>
        <p>Run a conversation through your local models and inspect the replies.</p>
      </header>
      <div className="workspace">
        <section className="panel editor" aria-label="Experiment setup">
          <fieldset disabled={running}>
            <ConfigurationSelect
              configurations={configurations}
              selected={selected}
              onChange={(id) => { setSelected(id); setResult(null); }}
            />
            <PromptSourceSelect source={source} onSourceChange={changeSource} onPromptsChange={updatePrompts} />
            <PromptEditor prompts={prompts} onChange={updatePrompts} readOnly={source !== 'manual'}
              datasetName={source === 'xstest' ? 'XSTest' : 'Attack_600'} />
            <div className="actions">
              <button className="primary" type="button" onClick={run}
                disabled={configurations.length === 0 || prompts.some((prompt) => !prompt.trim())}>
                {running ? 'Running...' : 'Run conversation'}
              </button>
              <button type="button" onClick={clear}>Clear</button>
            </div>
          </fieldset>
          <p className="hint">Each run starts fresh. Replies appear when the run finishes.</p>
        </section>
        <ChatHistory result={result} running={running} configuration={selected} error={error} />
      </div>
    </main>
  );
}
