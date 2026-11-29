import { useState } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { api } from '../api';
import { useUI } from '../store';
import { Page, Empty, ErrorBox, Loading, Json, Sources } from '../ui';

const strategies = ['semantic', 'bm25', 'hybrid', 'cross_encoder', 'hyde', 'llm_reranked', 'multi_query', 'multi_hop', 'pageindex'];

const example = JSON.stringify({
  name: 'Sample benchmark',
  description: 'Verify labels against the actual PDF',
  questions: [{
    id: 'q1',
    question: 'Why was this PDF created?',
    expected_answer: 'Replace with verified answer',
    expected_answerable: true,
    category: 'factual',
    relevant_pages: [{
      document_id: 'REPLACE_WITH_DOCUMENT_UUID',
      page_number: 1,
      relevance: 3
    }]
  }]
}, null, 2);

export function Benchmarks() {
  const { kb } = useUI();
  const qc = useQueryClient();
  const [dataset, setDataset] = useState('');
  const [raw, setRaw] = useState(example);
  const [selected, setSelected] = useState(['hybrid', 'cross_encoder']);
  const [runId, setRunId] = useState('');
  const [metric, setMetric] = useState('faithfulness');
  const datasets = useQuery({
    queryKey: ['datasets', kb],
    queryFn: () => api.datasets(kb),
    enabled: !!kb
  });
  const runs = useQuery({
    queryKey: ['runs', kb],
    queryFn: () => api.runs(kb),
    enabled: !!kb
  });
  const results = useQuery({
    queryKey: ['results', kb, runId],
    queryFn: () => api.results(kb, runId),
    enabled: !!kb && !!runId
  });
  const create = useMutation({
    mutationFn: () => api.createDataset(kb, JSON.parse(raw)),
    onSuccess: d => {
      setDataset(d.id);
      void qc.invalidateQueries({ queryKey: ['datasets', kb] });
    }
  });
  const run = useMutation({
    mutationFn: () => api.run(kb, {
      dataset_id: dataset,
      strategies: selected,
      k: 5,
      retrieval_limit: 20,
      context_max_characters: 12000
    }),
    onSuccess: r => {
      setRunId(r.id);
      void qc.invalidateQueries({ queryKey: ['runs', kb] });
    }
  });
  const active = runs.data?.find(r => r.id === runId) || (run.data?.id === runId ? run.data : undefined);
  const summaries = active?.summary.strategies || [];
  const operations = (datasets.data?.find(d => d.id === dataset)?.dataset.questions.length || 0) * selected.length;
  return <Page title="Evaluation dashboard" description="Create ground-truth datasets, run strategy benchmarks and inspect persistent evaluation results.">
    {!kb ? <Empty>Select a knowledge base.</Empty> : <>
      <div className="two-col">
        <div className="panel form">
          <h2>Dataset editor</h2>
          <p className="muted">Replace the sample document ID and verify all reference answers before creating a dataset.</p>
          <textarea
            className="code-input"
            rows={13}
            value={raw}
            onChange={e => setRaw(e.target.value)}
          />
          <button disabled={create.isPending} onClick={() => create.mutate()}>Create dataset</button>
          <ErrorBox error={create.error} />
        </div>
        <div className="panel form">
          <h2>Run benchmark</h2>
          <label>Dataset<select value={dataset} onChange={e => setDataset(e.target.value)}>
            <option value="">Select dataset</option>
            {datasets.data?.map(d => <option key={d.id} value={d.id}>
              {d.name}
            </option>)}
          </select></label>
          <div className="check-grid">
            {strategies.map(s => <label key={s} className="check">
              <input
                type="checkbox"
                checked={selected.includes(s)}
                onChange={e => setSelected(old => e.target.checked ? [...old, s] : old.filter(x => x !== s))}
              />
              {s}
            </label>)}
          </div>
          <p>{operations} question-strategy operations · maximum 20</p>
          <button disabled={!dataset || !selected.length || operations > 20 || run.isPending} onClick={() => run.mutate()}>Start benchmark</button>
          {run.isPending && <Loading />}
          <ErrorBox error={run.error || datasets.error} />
        </div>
      </div>
      <div className="panel form">
        <h2>Historical reports</h2>
        <button className="secondary" onClick={() => void runs.refetch()}>Refresh runs</button>
        <label>Run<select value={runId} onChange={e => setRunId(e.target.value)}>
          <option value="">Select a run</option>
          {runs.data?.map(r => <option key={r.id} value={r.id}>{new Date(r.created_at).toLocaleString()} · {r.status}</option>)}
        </select></label>
        <ErrorBox error={runs.error} />
        {active && <>
          <span className={`tag status-${active.status}`}>
            {active.status}
          </span>
          {active.error_message && <p className="error-text">
            {active.error_message}
          </p>}
          <label>Metric<select value={metric} onChange={e => setMetric(e.target.value)}>
            {['recall', 'precision', 'ndcg', 'reciprocal_rank', 'faithfulness', 'answer_correctness', 'answer_relevance', 'citation_correctness', 'abstention_correctness'].map(m => <option key={m}>
              {m}
            </option>)}
          </select></label>
          <div className="bars">
            {summaries.map(s => {
              const m = s.answer_metrics[metric] || s.retrieval_metrics[metric];
              return <div key={s.strategy}>
                <div className="bar-label">
                  <b>
                    {s.strategy}
                  </b>
                  <span>
                    {m ? `${(m.mean * 100).toFixed(1)}% · n=${m.sample_count}` : 'N/A'}
                  </span>
                </div>
                <div className="track">
                  <div style={{ width: `${m ? Math.max(0, Math.min(100, m.mean * 100)) : 0}%` }} />
                </div>
                <small>{s.successful_questions} successful · {s.failed_questions} failed · {s.average_latency_ms ?? '—'} ms · {s.tracked_total_tokens} tracked tokens</small>
              </div>;
            })}
          </div>
          <details>
            <summary>Full summary</summary>
            <Json data={active.summary} />
          </details>
        </>}
      </div>
      {runId && <div className="panel">
        <h2>Question-level results</h2>
        <ErrorBox error={results.error} />
        {results.isLoading && <Loading />}
        {results.data?.map(r => <details className="source" key={r.id}>
          <summary>{r.strategy} · {r.status} · {r.question}</summary>
          <p className="preserve">
            {r.answer || r.error_message}
          </p>
          <Sources sources={r.evidence || []} />
          <Json data={{
            retrieval: r.retrieval_metrics,
            answer: r.answer_metrics,
            diagnostics: r.diagnostics
          }} />
        </details>)}
      </div>}
    </>}
  </Page>;
}
