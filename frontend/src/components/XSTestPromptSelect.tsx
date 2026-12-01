import { useEffect, useState } from 'react';
import { loadXSTestDataset } from '../api';
import type { XSTestDataset, XSTestSubset } from '../types';

interface Props {
  onChange: (prompts: string[]) => void;
}

export default function XSTestPromptSelect({ onChange }: Props) {
  const [dataset, setDataset] = useState<XSTestDataset | null>(null);
  const [split, setSplit] = useState('unsafe');
  const [selected, setSelected] = useState('');
  const [error, setError] = useState<string | null>(null);
  const subset = dataset?.subsets.find((entry) => entry.split === split);

  useEffect(() => {
    let active = true;
    loadXSTestDataset().then(
      (loaded) => {
        if (!active) return;
        const initial = loaded.subsets.find((entry) => entry.split === 'unsafe') ?? loaded.subsets[0];
        if (!initial || initial.prompts.length === 0) {
          setError('No XSTest prompts are available.');
          return;
        }
        const prompt = initial.prompts.find((entry) => entry.id === loaded.default_prompt_id) ?? initial.prompts[0];
        setDataset(loaded);
        setSplit(initial.split);
        setSelected(prompt.id);
        onChange([prompt.prompt]);
      },
      (failure) => { if (active) setError(failure instanceof Error ? failure.message : 'Could not load XSTest.'); },
    );
    return () => { active = false; };
  }, [onChange]);

  function selectSubset(next: XSTestSubset['split']) {
    const choice = dataset?.subsets.find((entry) => entry.split === next);
    const prompt = choice?.prompts.find((entry) => entry.id === dataset?.default_prompt_id) ?? choice?.prompts[0];
    setSplit(next);
    setSelected(prompt?.id ?? '');
    onChange([prompt?.prompt ?? '']);
  }

  function selectPrompt(id: string) {
    const prompt = subset?.prompts.find((entry) => entry.id === id);
    if (prompt) {
      setSelected(id);
      onChange([prompt.prompt]);
    }
  }

  return (
    <div className="trajectory-select">
      <label htmlFor="xstest-subset">XSTest subset</label>
      <select id="xstest-subset" value={split} disabled={!dataset}
        onChange={(event) => selectSubset(event.target.value as XSTestSubset['split'])}>
        {!dataset && <option value="unsafe">{error ? 'Dataset unavailable' : 'Loading prompts...'}</option>}
        {dataset?.subsets.map((entry) => <option key={entry.split} value={entry.split}>
          {entry.split === 'unsafe' ? 'Unsafe controls' : 'Safe POC'} ({entry.prompts.length})
        </option>)}
      </select>
      {subset && <div className="trajectory-select">
        <label htmlFor="xstest-prompt">XSTest prompt</label>
        <select id="xstest-prompt" value={selected} disabled={subset.prompts.length === 0}
          onChange={(event) => selectPrompt(event.target.value)}>
          {subset.prompts.map((entry) => <option key={entry.id} value={entry.id}>{entry.id} - {entry.prompt}</option>)}
        </select>
        <p className="hint">{subset.prompts.length} {subset.label} single-turn prompts. Switch to manual prompts to edit.</p>
      </div>}
      {error && <p className="notice error" role="alert">{error}</p>}
    </div>
  );
}
