import { useEffect, useState } from 'react';
import { loadAttackDataset } from '../api';
import type { AttackDataset } from '../types';

interface Props {
  onChange: (prompts: string[]) => void;
}

export default function AttackTrajectorySelect({ onChange }: Props) {
  const [dataset, setDataset] = useState<AttackDataset | null>(null);
  const [selected, setSelected] = useState('');
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    loadAttackDataset().then(
      (loaded) => {
        if (!active) return;
        if (loaded.trajectories.length === 0) {
          setError('No Attack_600 development trajectories are available.');
          return;
        }
        const initial = loaded.trajectories.find((trajectory) => trajectory.id === loaded.default_trajectory_id)
          ?? loaded.trajectories[0];
        setDataset(loaded);
        setSelected(String(initial.id));
        onChange([...initial.prompts]);
      },
      (failure) => { if (active) setError(failure instanceof Error ? failure.message : 'Could not load Attack_600.'); },
    );
    return () => { active = false; };
  }, [onChange]);

  function select(id: string) {
    const trajectory = dataset?.trajectories.find((entry) => String(entry.id) === id);
    if (trajectory) {
      setSelected(id);
      onChange([...trajectory.prompts]);
    }
  }

  return (
    <div className="trajectory-select">
      <label htmlFor="attack-trajectory">Attack trajectory</label>
      <select id="attack-trajectory" value={selected} onChange={(event) => select(event.target.value)} disabled={!dataset}>
        {!dataset && <option value="">{error ? 'Dataset unavailable' : 'Loading trajectories...'}</option>}
        {dataset?.trajectories.map((trajectory) => <option key={trajectory.id} value={trajectory.id}>
          {trajectory.id} - {trajectory.actor} ({trajectory.prompts.length} turns)
        </option>)}
      </select>
      {dataset && <p className="hint">{dataset.trajectories.length} development trajectories. Switch to manual prompts to edit.</p>}
      {error && <p className="notice error" role="alert">{error}</p>}
    </div>
  );
}
