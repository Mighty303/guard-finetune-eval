interface Props {
  prompts: string[];
  onChange: (prompts: string[]) => void;
}

export default function PromptEditor({ prompts, onChange }: Props) {
  return (
    <div className="prompt-editor">
      <h2>User prompts</h2>
      <p className="hint">Enter each user turn in order. The agent generates its own replies.</p>
      {prompts.map((prompt, index) => (
        <div className="prompt-field" key={index}>
          <label htmlFor={`prompt-${index}`}>Turn {index + 1}</label>
          <textarea id={`prompt-${index}`} rows={3} value={prompt} placeholder="Enter a user message..."
            onChange={(event) => onChange(prompts.map((text, position) => position === index ? event.target.value : text))} />
        </div>
      ))}
      <button type="button" onClick={() => onChange([...prompts, ''])}>+ Add turn</button>
    </div>
  );
}
