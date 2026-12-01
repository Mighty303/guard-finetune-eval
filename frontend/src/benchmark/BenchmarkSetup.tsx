import type { ConfigurationId } from '../types';
import type { BenchmarkChoice, BenchmarkRequest } from './types';

const configurationIds: ConfigurationId[] = ['C1', 'C2', 'C3', 'C4', 'C5'];

interface Props {
  choices: BenchmarkChoice[];
  request: BenchmarkRequest;
  disabled: boolean;
  onChange: (request: BenchmarkRequest) => void;
  onStart: () => void;
}

export default function BenchmarkSetup({ choices, request, disabled, onChange, onStart }: Props) {
  const selected = choices.find((choice) => choice.id === request.selection);
  const total = (selected?.examples ?? 0) * request.configurations.length;

  function toggle(id: ConfigurationId) {
    const configurations = request.configurations.includes(id)
      ? request.configurations.filter((value) => value !== id)
      : configurationIds.filter((value) => value === id || request.configurations.includes(value));
    onChange({ ...request, configurations });
  }

  return <section className="panel editor" aria-label="Benchmark setup">
    <fieldset disabled={disabled}>
      <label htmlFor="benchmark-dataset">Benchmark dataset</label>
      <select id="benchmark-dataset" value={request.selection}
        onChange={(event) => onChange({ ...request, selection: event.target.value })}>
        {choices.map((choice) => <option key={choice.id} value={choice.id}>
          {choice.label} ({choice.error ? 'unavailable' : choice.examples})
        </option>)}
      </select>
      {selected?.error && <p className="notice error" role="alert">{selected.error}</p>}
      {request.selection.startsWith('attack600:') && ['test', 'all'].includes(request.selection.split(':')[1]) &&
        <p className="hint">Includes held-out test objectives. Use the development split while choosing settings.</p>}
      <fieldset className="benchmark-configurations">
        <legend>Configurations</legend>
        <div>{configurationIds.map((id) => <label key={id}>
          <input type="checkbox" checked={request.configurations.includes(id)} onChange={() => toggle(id)} /> {id}
        </label>)}</div>
      </fieldset>
      <p className="benchmark-count">{total.toLocaleString()} conversations</p>
      <p className="hint">Every example in the selected split runs once per configuration, with fresh history.
        Conversations run one at a time on your local Ollama.</p>
      <div className="actions">
        <button className="primary" type="button" onClick={onStart}
          disabled={!selected || !!selected.error || total === 0}>Start benchmark</button>
      </div>
    </fieldset>
  </section>;
}
