import { useQuery } from '@tanstack/react-query';
import { RefreshCw, Database, Zap, Network, HardDrive } from 'lucide-react';
import { api } from '../api';
import { Page, ErrorBox, Loading, Json } from '../ui';

const panels = [
  {
    key: 'bm25_cache',
    title: 'BM25 index cache',
    icon: HardDrive,
    tone: 'teal'
  },
  {
    key: 'embedding_cache',
    title: 'Embedding cache',
    icon: Zap,
    tone: 'violet'
  },
  {
    key: 'database_pool',
    title: 'Database pool',
    icon: Database,
    tone: 'amber'
  },
  {
    key: 'llm_http_pool',
    title: 'HTTP connection limits',
    icon: Network,
    tone: 'blue'
  },
];

export function Performance() {
  const stats = useQuery({
    queryKey: ['stats'],
    queryFn: api.stats,
    refetchInterval: 10000
  });

  return (
    <Page title="Performance" description="Observe the health and efficiency of your local retrieval infrastructure.">
      <div className="section-heading">
        <span className="muted">Refreshes every 10 seconds · process-local metrics</span>
        <button
          className="secondary"
          onClick={() => void stats.refetch()}
          disabled={stats.isFetching}
        ><RefreshCw size={16} /> Refresh</button>
      </div>
      <ErrorBox error={stats.error} />
      {stats.isLoading && <Loading />}
      <div className="performance-grid">
        {panels.map(({ key, title, icon: Icon, tone }) => {
          const value = stats.data?.[key];
          if (!value || typeof value !== 'object') return null;
          const fields = value as Record<string, unknown>;
          const hitRate = typeof fields.hit_rate === 'number' ? fields.hit_rate : null;
          return (
            <article className="panel performance-card" key={key}>
              <div className="section-heading">
                <h2>
                  <span className={`feature-icon tone-${tone}`}>
                    <Icon size={19} />
                  </span>
                  {title}
                </h2>
                {fields.enabled !== undefined && <span className={`tag ${fields.enabled ? 'status-completed' : ''}`}>
                  {fields.enabled ? 'Enabled' : 'Disabled'}
                </span>}
              </div>
              {hitRate !== null && <div className="rate">
                <small>Cache hit rate</small>
                <strong>{(hitRate * 100).toFixed(1)}%</strong>
                <div className={`track tone-${tone}`}>
                  <div style={{ width: `${Math.max(0, Math.min(100, hitRate * 100))}%` }} />
                </div>
              </div>}
              <div className="metric-list">
                {Object.entries(fields).filter(([name, val]) => name !== 'hit_rate' && name !== 'enabled' && typeof val === 'number').map(([name, val]) => <div key={name}>
                  <span>
                    {name.replaceAll('_', ' ')}
                  </span>
                  <strong>
                    {String(val)}
                  </strong>
                </div>)}
              </div>
              <details>
                <summary>Raw diagnostics</summary>
                <Json data={value} />
              </details>
            </article>
          );
        })}
      </div>
    </Page>
  );
}
