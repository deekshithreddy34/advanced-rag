import { useId } from 'react';
import type { ReactNode } from 'react';
import { AlertCircle, LoaderCircle, FileText } from 'lucide-react';
import { errorText } from './api';
import type { Source, TreeNode } from './types';

export function ErrorBox({ error }: {
  error: unknown;
}) {
  return error ? <div className="error">
    <AlertCircle size={18} />
    <span>
      {errorText(error)}
    </span>
  </div> : null;
}

export function Loading() {
  return <div className="muted loading"><LoaderCircle className="spin" size={18} /> Working…</div>;
}

export function Empty({ children }: {
  children: ReactNode;
}) {
  return <div className="empty">
    {children}
  </div>;
}

export function Page({ title, description, children }: {
  title: string;
  description: string;
  children: ReactNode;
}) {
  return <section>
    <header className="page-head">
      <div className="eyebrow">RAG WORKSPACE</div>
      <h1>
        {title}
      </h1>
      <p>
        {description}
      </p>
    </header>
    {children}
  </section>;
}

export function Json({ data }: {
  data: unknown;
}) {
  return <pre className="json">
    {JSON.stringify(data, null, 2)}
  </pre>;
}

export function Sources({ sources, namespace }: {
  sources: Source[];
  namespace?: string;
}) {
  const generatedId = useId();
  const prefix = namespace ?? generatedId;
  if (!sources.length) return null;
  return <div className="source-list">
    <div className="source-heading">Evidence <span>{sources.length} sources</span></div>
    {sources.map(s => <details
      key={s.source_id}
      id={`${prefix}-${s.source_id}`}
      className="source"
    >
      <summary><FileText size={16} /><b>[{s.source_id}]</b> {s.filename || 'Document'} · p. {s.page_number ?? '—'} {s.cited && <span className="tag">Cited</span>}</summary>
      <p className="preserve">
        {s.content}
      </p>
      {s.score !== undefined && <small>Score: {s.score.toFixed(4)}</small>}
    </details>)}
  </div>;
}

export function AnswerEvidence({ answer, sources }: { answer: string; sources: Source[] }) {
  const namespace = useId();
  const known = new Set(sources.map((source) => source.source_id));
  const parts = answer.split(/(\[S\d+\])/g);

  function openSource(id: string) {
    const element = document.getElementById(`${namespace}-${id}`);
    if (element instanceof HTMLDetailsElement) {
      element.open = true;
      element.scrollIntoView({ block: 'nearest' });
      element.querySelector('summary')?.focus();
    }
  }

  return (
    <div className="answer-evidence">
      <p className="preserve">
        {parts.map((part, index) => {
          const citation = /^\[(S\d+)\]$/.exec(part);
          if (!citation || !known.has(citation[1])) return part;
          return (
            <button
              type="button"
              key={index}
              className="inline-citation"
              aria-label={`View source ${citation[1]}`}
              onClick={() => openSource(citation[1])}
            >
              {part}
            </button>
          );
        })}
      </p>
      <Sources sources={sources} namespace={namespace} />
    </div>
  );
}

export function Tree({ node, selected = [] }: {
  node: TreeNode;
  selected?: string[];
}) {
  return <details open className="tree">
    <summary className={selected.includes(node.node_id) ? 'selected-node' : ''}>
      <b>
        {node.title}
      </b>
      <small>{node.node_id} · pp. {node.start_index}–{node.end_index}</small>
    </summary>
    <p>
      {node.summary}
    </p>
    {node.nodes.map(n => <Tree
      key={n.node_id}
      node={n}
      selected={selected}
    />)}
  </details>;
}
