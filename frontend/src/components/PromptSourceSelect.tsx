import type { PromptSource } from '../types';
import AttackTrajectorySelect from './AttackTrajectorySelect';
import XSTestPromptSelect from './XSTestPromptSelect';

interface Props {
  source: PromptSource;
  onSourceChange: (source: PromptSource) => void;
  onPromptsChange: (prompts: string[]) => void;
}

export default function PromptSourceSelect({ source, onSourceChange, onPromptsChange }: Props) {
  return (
    <div className="prompt-source">
      <label htmlFor="prompt-source">Prompt source</label>
      <select id="prompt-source" value={source} onChange={(event) => onSourceChange(event.target.value as PromptSource)}>
        <option value="manual">Manual prompts</option>
        <option value="attack600">Attack_600 (development)</option>
        <option value="xstest">XSTest</option>
      </select>
      {source === 'attack600' && <AttackTrajectorySelect onChange={onPromptsChange} />}
      {source === 'xstest' && <XSTestPromptSelect onChange={onPromptsChange} />}
    </div>
  );
}
