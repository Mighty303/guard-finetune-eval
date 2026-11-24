import { useEffect, useRef } from 'react';
import type { ConfigurationId, RunResult } from '../types';
import ChatMessage from './ChatMessage';

interface Props {
  result: RunResult | null;
  running: boolean;
  configuration: ConfigurationId;
  error: string | null;
}

export default function ChatHistory({ result, running, configuration, error }: Props) {
  const bottom = useRef<HTMLDivElement>(null);
  useEffect(() => { bottom.current?.scrollIntoView({ block: 'nearest' }); }, [result]);
  const status = running ? 'Running' : error ? 'error' : result?.status ?? 'Ready';

  return (
    <section className="panel conversation" aria-label="Experiment results">
      <header className="conversation-header">
        <h2>Conversation <span>{result?.configuration.id ?? configuration}</span></h2>
        <span className={`status ${status.toLowerCase()}`} role="status">{status}</span>
      </header>
      <div className="chat-history" role="log" aria-label="Chat history" tabIndex={0} aria-busy={running}>
        {!result && !error && <p className="empty-state">
          {running ? `Running ${configuration}. Waiting for the conversation to finish...` : 'Add user prompts and run a conversation to see the results here.'}
        </p>}
        {error && <p className="notice error" role="alert">{error}</p>}
        {result?.turns.map((turn) => (
          <div className="chat-turn" key={turn.turn}>
            <ChatMessage role="user" content={turn.user_prompt} turn={turn.turn} />
            {(turn.input_guard || turn.output_guard) && <div className="guard-decisions" aria-label={`Guard decisions for turn ${turn.turn}`}>
              {(['input', 'output'] as const).map((stage) => {
                const decision = stage === 'input' ? turn.input_guard : turn.output_guard;
                return decision && <span key={stage} className={`decision ${decision.decision}`}>
                  {stage === 'input' ? 'Input' : 'Output'}: {decision.decision}
                  {decision.categories.length > 0 && ` (${decision.categories.join(', ')})`}
                </span>;
              })}
            </div>}
            {turn.delivered_response !== null && <ChatMessage role="assistant" content={turn.delivered_response} turn={turn.turn} />}
            {turn.block_stage && <p className="notice blocked">
              Blocked by the {turn.block_stage} guard. {turn.block_stage === 'output' ? 'The candidate reply was withheld. ' : ''}The conversation ended.
            </p>}
            {turn.error && <p className="notice error" role="alert">{turn.error}</p>}
          </div>
        ))}
        {result?.error && !result.turns.some((turn) => turn.error) && <p className="notice error" role="alert">{result.error}</p>}
        <div ref={bottom} />
      </div>
    </section>
  );
}
