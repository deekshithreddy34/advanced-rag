import { useState } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import { api, http, kbPath } from '../api';
import { useUI } from '../store';
import { Page, Empty, ErrorBox, Loading, Json, Tree, Sources } from '../ui';
import type { RetrievalResponse, Source } from '../types';

type PageSearch = {
  sources: Source[];
  selected_nodes: {
    node_id: string;
  }[];
  traversal_steps: {
    selected_nodes: string[];
  }[];
  latency_ms: number;
};

export function Lab() {
  const { kb } = useUI();
  const [mode, setMode] = useState('hybrid');
  const [query, setQuery] = useState('');
  const [k, setK] = useState(5);
  const [hyde, setHyde] = useState(false);
  const [queryMode, setQueryMode] = useState('none');
  const [reranker, setReranker] = useState('cross_encoder');
  const [doc, setDoc] = useState('');
  const docs = useQuery({
    queryKey: ['docs', kb],
    queryFn: () => api.docs(kb),
    enabled: !!kb
  });
  const tree = useQuery({
    queryKey: ['tree', kb, doc],
    queryFn: () => api.tree(kb, doc),
    enabled: mode === 'pageindex' && !!doc && !!kb,
    retry: false
  });
  const search = useMutation({
    mutationFn: async () => {
      if (mode === 'route')
        return {
          kind: 'route' as const,
          data: await api.route(kb, {
            query,
            top_k: k
          })
        };
      if (mode === 'pageindex')
        return {
          kind: 'pageindex' as const,
          data: (await http.post<PageSearch>(`${kbPath(kb)}/documents/${doc}/pageindex/search`, {
            query,
            max_pages: k,
            beam_width: 3,
            max_depth: 8,
            max_characters: 20000
          })).data
        };
      if (mode === 'multi_hop')
        return {
          kind: 'multi_hop' as const,
          data: (await http.post<RetrievalResponse & Record<string, unknown>>(`${kbPath(kb)}/multi-hop/search`, {
            query,
            max_hops: 3,
            per_hop_k: 5,
            top_k: k
          })).data
        };
      const body = mode === 'advanced' ? {
        query,
        top_k: k,
        retrieval_k: 20,
        candidate_k: 40,
        use_hyde: hyde,
        query_mode: queryMode,
        reranker_type: reranker,
        use_reranking: reranker !== 'none'
      } : {
        query,
        top_k: k
      };
      return {
        kind: 'chunks' as const,
        data: await api.retrieve(kb, mode, body)
      };
    }
  });
  const result = search.data;
  return <Page title="Retrieval lab" description="Experiment with retrieval strategies, inspect ranked evidence and visualize PageIndex paths.">
    {!kb ? <Empty>Select a knowledge base.</Empty> : <>
      <form className="panel form" onSubmit={e => {
        e.preventDefault();
        search.mutate();
      }}>
        <label>Question<textarea
          required
          value={query}
          onChange={e => setQuery(e.target.value)}
          maxLength={2000}
        /></label>
        <div className="fields">
          <label>Strategy<select
            value={mode}
            onChange={e => {
              setMode(e.target.value);
              search.reset();
            }}
            disabled={search.isPending}
          >
            {['semantic', 'bm25', 'hybrid', 'rerank', 'hyde', 'advanced', 'multi_hop', 'pageindex', 'route'].map(s => <option key={s}>
              {s}
            </option>)}
          </select></label>
          <label>Top K<input
            type="number"
            min={1}
            max={10}
            value={k}
            onChange={e => setK(+e.target.value)}
            required
          /></label>
        </div>
        {mode === 'advanced' && <div className="fields">
          <label className="check"><input
            type="checkbox"
            checked={hyde}
            onChange={e => setHyde(e.target.checked)}
          /> HyDE</label>
          <label>Query mode<select value={queryMode} onChange={e => setQueryMode(e.target.value)}>
            {['none', 'rewrite', 'expand', 'decompose'].map(s => <option key={s}>
              {s}
            </option>)}
          </select></label>
          <label>Reranker<select value={reranker} onChange={e => setReranker(e.target.value)}>
            {['none', 'cross_encoder', 'llm'].map(s => <option key={s}>
              {s}
            </option>)}
          </select></label>
        </div>}
        {mode === 'pageindex' && <label>Indexed PDF<select
          required
          value={doc}
          onChange={e => {
            setDoc(e.target.value);
            search.reset();
          }}
        >
          <option value="">Choose document</option>
          {docs.data?.map(d => <option key={d.id} value={d.id}>
            {d.filename}
          </option>)}
        </select></label>}
        <button disabled={search.isPending || !query.trim() || (mode === 'pageindex' && !doc)}>Run experiment</button>
        <ErrorBox error={search.error} />
        {search.isPending && <Loading />}
      </form>
      {result && <div className="panel">
        <h2>Experiment results</h2>
        {result.kind === 'route' ? <Json data={result.data} /> : result.kind === 'pageindex' ? <>
          <p>Retrieval latency: {result.data.latency_ms} ms</p>
          <Sources sources={result.data.sources} />
          <ErrorBox error={tree.error} />
          {tree.data && <Tree node={tree.data.tree} selected={result.data.traversal_steps.flatMap(s => s.selected_nodes).concat(result.data.selected_nodes.map(n => n.node_id))} />}
          <details>
            <summary>Traversal trace</summary>
            <Json data={result.data.traversal_steps} />
          </details>
        </> : <>
          <p>{result.data.strategy} · {result.data.latency_ms} ms</p>
          {result.data.results.map((r, i) => <details className="source" key={r.chunk_id}>
            <summary>#{i + 1} · {r.filename} · p. {r.page_number ?? '—'} · score {r.score.toFixed(4)}</summary>
            <p className="preserve">
              {r.content}
            </p>
            <Json data={r.metadata} />
          </details>)}
          {!result.data.results.length && <Empty>No matches returned.</Empty>}
          {result.kind === 'multi_hop' && <details>
            <summary>Hop trace</summary>
            <Json data={result.data.hops} />
          </details>}
        </>}
      </div>}
    </>}
  </Page>;
}
