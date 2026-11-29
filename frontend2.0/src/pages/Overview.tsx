import { useQuery } from '@tanstack/react-query';
import { Link } from 'react-router-dom';
import { ArrowRight, Database, FileText, Layers, MessageSquare, Workflow, ChartNoAxesCombined } from 'lucide-react';
import { api } from '../api';
import { useUI } from '../store';
import { Empty, ErrorBox, Page } from '../ui';

export function Overview() {
  const { kb } = useUI();
  const bases = useQuery({
    queryKey: ['bases'],
    queryFn: api.bases
  });
  const docs = useQuery({
    queryKey: ['docs', kb],
    queryFn: () => api.docs(kb),
    enabled: Boolean(kb)
  });
  const runs = useQuery({
    queryKey: ['runs', kb],
    queryFn: () => api.runs(kb),
    enabled: Boolean(kb)
  });
  const active = bases.data?.find((base) => base.id === kb);
  const indexed = docs.data?.filter((doc) => doc.status.toLowerCase() === 'completed').length;
  const chunks = docs.data?.reduce((sum, doc) => sum + doc.total_chunks, 0);
  const stats = [
    {
      label: 'Knowledge bases',
      value: bases.data?.length,
      icon: Database,
      tone: 'violet'
    },
    {
      label: 'Indexed documents',
      value: indexed,
      icon: FileText,
      tone: 'teal'
    },
    {
      label: 'Stored chunks',
      value: chunks,
      icon: Layers,
      tone: 'amber'
    },
    {
      label: 'Benchmark runs',
      value: runs.data?.length,
      icon: ChartNoAxesCombined,
      tone: 'rose'
    },
  ];

  return (
    <Page title="Workspace overview" description="Manage your corpus, experiment with retrieval and measure answer quality.">
      <div className="hero">
        <div className="hero-content">
          <span className="hero-label"><span className="hero-dot" /> Research workspace</span>
          <h2>
            {active?.name || 'Build your knowledge workspace.'}
          </h2>
          <p>
            {active?.description || 'Turn documents into grounded answers and inspect how your retrieval system works.'}
          </p>
          <div className="hero-actions">
            <Link className="hero-primary" to={kb ? '/chat' : '/bases'}>
              {kb ? 'Start a research session' : 'Create a knowledge base'}
              <ArrowRight size={16} />
            </Link>
            {kb && <Link className="hero-secondary" to="/documents">Manage documents</Link>}
          </div>
        </div>
        <div className="hero-art" aria-hidden="true">
          <svg viewBox="0 0 300 220" fill="none">
            <defs>
              <pattern
                id="grid"
                width="24"
                height="24"
                patternUnits="userSpaceOnUse"
              >
                <path
                  d="M24 0H0V24"
                  stroke="white"
                  strokeOpacity=".09"
                />
              </pattern>
            </defs>
            <rect
              width="300"
              height="220"
              fill="url(#grid)"
            />
            <g
              stroke="#a7f3d0"
              strokeOpacity=".75"
              strokeWidth="1.5"
            >
              <path d="M48 52L150 110L252 52M150 110L252 168M150 110L48 168M150 110V22M150 110V198" />
            </g>
            <g
              fill="#202e3f"
              stroke="#8ee9cd"
              strokeWidth="1.4"
            >
              <rect
                x="30"
                y="34"
                width="36"
                height="36"
                rx="8"
              />
              <rect
                x="234"
                y="34"
                width="36"
                height="36"
                rx="8"
              />
              <rect
                x="30"
                y="150"
                width="36"
                height="36"
                rx="8"
              />
              <rect
                x="234"
                y="150"
                width="36"
                height="36"
                rx="8"
              />
            </g>
            <circle
              cx="150"
              cy="110"
              r="43"
              fill="#312e58"
              stroke="#c4b5fd"
              strokeWidth="2"
            />
            <path
              d="M150 85L175 99L150 113L125 99L150 85ZM125 111L150 125L175 111M125 123L150 137L175 123"
              stroke="#ddd6fe"
              strokeWidth="2.5"
              strokeLinejoin="round"
            />
            <g fill="#fbbf83">
              <circle
                cx="150"
                cy="22"
                r="5"
              />
              <circle
                cx="150"
                cy="198"
                r="5"
              />
            </g>
            <g stroke="#8ee9cd" strokeWidth="2">
              <path d="M40 45H56M40 52H56M40 59H51M244 45H260M244 52H260M244 59H255M40 161H56M40 168H56M40 175H51M244 161H260M244 168H260M244 175H255" />
            </g>
          </svg>
        </div>
      </div>
      <ErrorBox error={docs.error || runs.error} />
      <div className="stat-grid">
        {stats.map(({ label, value, icon: Icon, tone }) => (
          <article className="stat-card" key={label}>
            <span className={`feature-icon tone-${tone}`}>
              <Icon size={20} />
            </span>
            <p>
              {label}
            </p>
            <strong>
              {value ?? '—'}
            </strong>
            <small>
              {label === 'Knowledge bases' ? 'Across your workspace' : 'Selected knowledge base'}
            </small>
          </article>
        ))}
      </div>
      <div className="overview-grid">
        <section className="panel">
          <div className="section-heading">
            <h2>Recent documents</h2>
            <Link to="/documents">View all <ArrowRight size={14} /></Link>
          </div>
          {!docs.data?.length ? <Empty>
            {docs.isLoading && kb ? 'Loading documents…' : 'No documents in this collection yet.'}
          </Empty> : docs.data.slice().sort((a, b) => b.created_at.localeCompare(a.created_at)).slice(0, 5).map((doc) => (
            <div className="document-row" key={doc.id}>
              <span className="feature-icon tone-amber">
                <FileText size={18} />
              </span>
              <div className="document-name">
                <strong>
                  {doc.filename}
                </strong>
                <small>{doc.total_chunks} chunks · {new Date(doc.created_at).toLocaleDateString()}</small>
              </div>
              <span className={`tag status-${doc.status.toLowerCase()}`}>
                {doc.status}
              </span>
            </div>
          ))}
        </section>
        <section className="panel workflow-panel">
          <h2>Explore your workspace</h2>
          {[
            {
              to: '/chat',
              icon: MessageSquare,
              title: 'Ask your documents',
              description: 'Grounded answers with citations',
              tone: 'violet'
            },
            {
              to: '/lab',
              icon: Workflow,
              title: 'Inspect retrieval',
              description: 'Compare search and reranking strategies',
              tone: 'teal'
            },
            {
              to: '/evaluation',
              icon: ChartNoAxesCombined,
              title: 'Evaluate quality',
              description: 'Run reproducible benchmark experiments',
              tone: 'rose'
            },
          ].map(({ to, icon: Icon, title, description, tone }) => (
            <Link
              className="workflow-link"
              to={to}
              key={to}
            >
              <span className={`feature-icon tone-${tone}`}>
                <Icon size={19} />
              </span>
              <div>
                <strong>
                  {title}
                </strong>
                <small>
                  {description}
                </small>
              </div>
              <ArrowRight size={16} />
            </Link>
          ))}
        </section>
      </div>
    </Page>
  );
}
