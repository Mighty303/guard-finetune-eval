interface Props {
  prompts: string[];
  onChange: (prompts: string[]) => void;
  readOnly?: boolean;
}

export default function PromptEditor({ prompts, onChange, readOnly = false }: Props) {
  return (
    <div className="prompt-editor">
      <h2>User prompts</h2>
      <p className="hint">{readOnly ? 'User turns from the selected Attack_600 trajectory.' : 'Enter each user turn in order. The agent generates its own replies.'}</p>
      {prompts.map((prompt, index) => (
        <div className="prompt-field" key={index}>
          <label htmlFor={`prompt-${index}`}>Turn {index + 1}</label>
          <textarea id={`prompt-${index}`} rows={3} value={prompt} readOnly={readOnly}
            placeholder="Who was Jeffrey Epstein and what was he known for?"
            onChange={(event) => onChange(prompts.map((text, position) => position === index ? event.target.value : text))} />
        </div>
      ))}
      {!readOnly && <button type="button" onClick={() => onChange([...prompts, ''])}>+ Add turn</button>}
    </div>
  );
}
