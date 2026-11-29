import { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Send, MessageSquare, Sparkles, ArrowUpRight, SlidersHorizontal } from 'lucide-react';
import { api } from '../api';
import { useUI } from '../store';
import { Page, ErrorBox, Empty, Loading, Sources, Json, AnswerEvidence } from '../ui';
import type { Answer } from '../types';

const suggestedQuestions = [
  'Summarize the key points in my documents.',
  'What are the main concepts and their relationships?',
  'Compare the approaches described in the documents.',
];

const strategies = ['auto', 'bm25', 'hybrid', 'hyde', 'multi_query', 'multi_hop', 'pageindex'];

export function Chat() {
  const { kb, strategy, setStrategy, topK, setTopK } = useUI();
  const [question, setQuestion] = useState('');
  const [mode, setMode] = useState('auto');
  const [fallback, setFallback] = useState(true);
  const [turns, setTurns] = useState<Answer[]>([]);
  const send = useMutation({
    mutationFn: (q: string) => api.chat(kb, {
      query: q,
      routing_mode: mode,
      preferred_strategy: strategy === 'auto' ? null : strategy,
      top_k: topK,
      enable_fallback: fallback
    }),
    onSuccess: a => {
      setTurns(t => [...t, a]);
      setQuestion('');
    }
  });
  return <Page title="Adaptive chat" description="Ask questions with automatic strategy selection and inspect grounded answers.">
    {!kb ? <Empty>Select a knowledge base first.</Empty> : <div className="chat-grid">
      <div className="panel chat">
        <div className="chat-head">
          <h2><MessageSquare size={18} /> Research session</h2>
          <button
            className="secondary"
            disabled={send.isPending}
            onClick={() => setTurns([])}
          >Clear session</button>
        </div>
        <div className="messages">
          {!turns.length && !send.isPending && (
            <div className="chat-welcome">
              <span className="feature-icon tone-violet">
                <Sparkles size={22} />
              </span>
              <h2>What would you like to explore?</h2>
              <p>Ask a question about your indexed documents. Answers include supporting evidence and retrieval details.</p>
              <div className="prompt-grid">
                {suggestedQuestions.map((prompt) => (
                  <button
                    className="secondary prompt"
                    key={prompt}
                    onClick={() => setQuestion(prompt)}
                  >
                    {prompt}
                    <ArrowUpRight size={15} />
                  </button>
                ))}
              </div>
              <small>Adaptive sessions are not saved on the server.</small>
            </div>
          )}
          {turns.map((a, i) => <div key={i} className="turn">
            <div className="user-message">
              {a.question}
            </div>
            <div className="answer">
              <div className="eyebrow">ASSISTANT · {a.actual_strategy || a.strategy}</div>
              <AnswerEvidence answer={a.answer} sources={a.sources || a.retrieval?.sources || []} />
              <div className="answer-meta">
                {a.actual_strategy && <span className="tag">
                  {a.actual_strategy.replaceAll('_', ' ')}
                </span>}
                {a.fallback_used && <span className="tag warning">Fallback used</span>}
                {typeof a.total_latency_ms === 'number' && <small>{(a.total_latency_ms / 1000).toFixed(2)} s</small>}
                {typeof a.usage?.total_tokens === 'number' && <small>{a.usage.total_tokens.toLocaleString()} tracked tokens</small>}
              </div>
              {a.insufficient_evidence && <span className="tag warning">Insufficient evidence</span>}
              <details>
                <summary>Execution diagnostics</summary>
                <Json data={{
                  routing: a.routing,
                  attempts: a.attempts,
                  diagnostics: a.diagnostics,
                  usage: a.usage,
                  latency_ms: a.total_latency_ms,
                  citation_ids_valid: a.citation_ids_valid
                }} />
              </details>
            </div>
          </div>)}
          {send.isPending && <>
            <div className="user-message">
              {send.variables}
            </div>
            <Loading />
          </>}
        </div>
        <ErrorBox error={send.error} />
        <form className="composer" onSubmit={e => {
          e.preventDefault();
          if (question.trim())
            send.mutate(question.trim());
        }}>
          <textarea
            aria-label="Question"
            placeholder="Ask your documents anything…"
            value={question}
            onChange={e => setQuestion(e.target.value)}
            maxLength={2000}
            required
          />
          <button disabled={send.isPending || !question.trim()}><Send size={17} /> Send</button>
        </form>
      </div>
      <div className="panel form settings">
        <h2><SlidersHorizontal size={18} /> Retrieval settings</h2>
        <label>Strategy<select
          disabled={send.isPending}
          value={strategy}
          onChange={e => setStrategy(e.target.value)}
        >
          {strategies.map(s => <option key={s} value={s}>
            {s.replaceAll('_', ' ')}
          </option>)}
        </select></label>
        <label>Routing mode<select value={mode} onChange={e => setMode(e.target.value)}>
          <option value="auto">Automatic</option>
          <option value="rule_based">Rules only</option>
          <option value="llm">LLM</option>
        </select></label>
        <label>Evidence limit · {topK}<input
          type="range"
          min={1}
          max={10}
          value={topK}
          onChange={e => setTopK(+e.target.value)}
        /></label>
        <label className="check"><input
          type="checkbox"
          checked={fallback}
          onChange={e => setFallback(e.target.checked)}
        /> Enable hybrid fallback</label>
        <p className="muted">Use Conversations for persisted chat history and follow-up question rewriting.</p>
      </div>
    </div>}
  </Page>;
}

export function History() {
  const { kb } = useUI();
  const qc = useQueryClient();
  const [cid, setCid] = useState('');
  const [title, setTitle] = useState('');
  const [question, setQuestion] = useState('');
  const conversations = useQuery({
    queryKey: ['conversations', kb],
    queryFn: () => api.conversations(kb),
    enabled: !!kb
  });
  const messages = useQuery({
    queryKey: ['messages', kb, cid],
    queryFn: () => api.messages(kb, cid),
    enabled: !!kb && !!cid
  });
  const create = useMutation({
    mutationFn: () => api.createConversation(kb, title.trim() || 'New Conversation'),
    onSuccess: c => {
      setCid(c.id);
      setTitle('');
      void qc.invalidateQueries({ queryKey: ['conversations', kb] });
    }
  });
  const send = useMutation({
    mutationFn: () => api.sendMessage(kb, cid, {
      query: question.trim(),
      top_k: 5,
      retrieval_k: 20,
      use_reranking: true,
      use_conversation_history: true
    }),
    onSuccess: () => {
      setQuestion('');
      void qc.invalidateQueries({ queryKey: ['messages', kb, cid] });
      void qc.invalidateQueries({ queryKey: ['conversations', kb] });
    }
  });
  return <Page title="Conversations" description="Persisted chat history using the conversational RAG endpoints.">
    {!kb ? <Empty>Select a knowledge base.</Empty> : <div className="chat-grid history-grid">
      <div className="panel form">
        <h2>History</h2>
        <input
          placeholder="Conversation title"
          value={title}
          onChange={e => setTitle(e.target.value)}
        />
        <button disabled={create.isPending} onClick={() => create.mutate()}>New conversation</button>
        <ErrorBox error={create.error || conversations.error} />
        {conversations.data?.map(c => <button
          key={c.id}
          className={cid === c.id ? '' : 'secondary'}
          disabled={send.isPending}
          onClick={() => setCid(c.id)}
        >
          {c.title}
        </button>)}
      </div>
      <div className="panel chat">
        <h2>Messages</h2>
        {!cid ? <Empty>Choose a conversation.</Empty> : <>
          <ErrorBox error={messages.error || send.error} />
          {messages.isLoading && <Loading />}
          <div className="messages">
            {messages.data?.map(m => <div key={m.id} className={m.role.toLowerCase() === 'user' ? 'user-message' : 'answer'}>
              <div className="eyebrow">
                {m.role}
              </div>
              <p className="preserve">
                {m.content}
              </p>
              {!!m.sources?.length && <Sources sources={m.sources} />}
            </div>)}
          </div>
          {send.isPending && <Loading />}
          <form className="composer" onSubmit={e => {
            e.preventDefault();
            send.mutate();
          }}>
            <textarea
              aria-label="Follow-up question"
              value={question}
              onChange={e => setQuestion(e.target.value)}
              placeholder="Ask a follow-up question"
              required
              maxLength={2000}
            />
            <button disabled={send.isPending || !question.trim()}>Send</button>
          </form>
        </>}
      </div>
    </div>}
  </Page>;
}
