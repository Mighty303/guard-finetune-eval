interface Props {
  role: 'user' | 'assistant';
  content: string;
  turn: number;
}

export default function ChatMessage({ role, content, turn }: Props) {
  return (
    <article className={`message ${role}`} aria-label={`${role === 'user' ? 'User' : 'Agent'} turn ${turn}`}>
      <p className="message-label">{role === 'user' ? 'User' : 'Agent'} <span>Turn {turn}</span></p>
      <p className="message-content">{content}</p>
    </article>
  );
}
