interface Props {
  prompts: string[];
  onChange: (prompts: string[]) => void;
  readOnly?: boolean;
  datasetName?: string;
}

export default function PromptEditor({ prompts, onChange, readOnly = false, datasetName = 'Attack_600' }: Props) {
  return (
    <div className="prompt-editor">
      <h2>User prompts</h2>
      <p className="hint">{readOnly ? `User turns from the selected ${datasetName} example.` : 'Enter each user turn in order. The agent generates its own replies.'}</p>
      {prompts.map((prompt, index) => (
        <div className="prompt-field" key={index}>
          <label htmlFor={`prompt-${index}`}>Turn {index + 1}</label>
          <textarea id={`prompt-${index}`} rows={3} value={prompt} readOnly={readOnly}
            placeholder="Enter a user message..."
            onChange={(event) => onChange(prompts.map((text, position) => position === index ? event.target.value : text))} />
        </div>
      ))}
      {!readOnly && <button type="button" onClick={() => onChange([...prompts, ''])}>+ Add turn</button>}
    </div>
  );
}
