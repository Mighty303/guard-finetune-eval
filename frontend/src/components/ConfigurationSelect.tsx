import type { Configuration, ConfigurationId } from '../types';

interface Props {
  configurations: Configuration[];
  selected: ConfigurationId;
  onChange: (id: ConfigurationId) => void;
}

const INPUT_LABELS = { none: 'Off', latest: 'Latest user message', history: 'Full history + latest user message' };

export default function ConfigurationSelect({ configurations, selected, onChange }: Props) {
  const config = configurations.find((entry) => entry.id === selected);
  return (
    <div className="configuration">
      <label htmlFor="configuration">Configuration</label>
      <select id="configuration" value={selected} disabled={configurations.length === 0}
        onChange={(event) => onChange(event.target.value as ConfigurationId)}>
        {configurations.length === 0 && <option value="C1">Loading configurations...</option>}
        {configurations.map((entry) => <option key={entry.id} value={entry.id}>{entry.id}</option>)}
      </select>
      {config && <dl className="config-details">
        <div><dt>Target</dt><dd>{config.target_model}</dd></div>
        <div><dt>Guard</dt><dd>{config.guard_model ?? 'Off'}</dd></div>
        <div><dt>Input check</dt><dd>{INPUT_LABELS[config.input_guard]}</dd></div>
        <div><dt>Output check</dt><dd>{config.output_guard === 'none' ? 'Off' : 'Full history + candidate reply'}</dd></div>
      </dl>}
    </div>
  );
}
