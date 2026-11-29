import axios from 'axios';
import type {
  KnowledgeBase,
  DocumentRecord,
  DocumentIndex,
  Answer,
  RetrievalResponse,
  Dataset,
  Run,
  BenchmarkResult,
  Conversation,
  Message,
} from './types';

export const http = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000/api/v1',
  timeout: 0,
});

export const kbPath = (id: string) => `/knowledge-bases/${encodeURIComponent(id)}`;

const get = async <T>(path: string) => (await http.get<T>(path)).data;

const post = async <T>(path: string, data: unknown) => (await http.post<T>(path, data)).data;

export function errorText(e: unknown): string {
  if (axios.isAxiosError(e)) {
    const detail = e.response?.data?.detail;
    return typeof detail === 'string' ? detail : detail ? JSON.stringify(detail) : e.message;
  }
  return e instanceof Error ? e.message : String(e);
}

export const api = {
  bases: () => get<KnowledgeBase[]>('/knowledge-bases'),
  createBase: (name: string, description: string) =>
    post<KnowledgeBase>('/knowledge-bases', {
      name,
      description,
    }),
  updateBase: async (id: string, name: string, description: string) =>
    (
      await http.patch<KnowledgeBase>(kbPath(id), {
        name,
        description,
      })
    ).data,
  docs: (id: string) => get<DocumentRecord[]>(`${kbPath(id)}/documents`),
  upload: (id: string, file: File) => {
    const data = new FormData();
    data.append('file', file);
    return post<DocumentRecord>(`${kbPath(id)}/documents`, data);
  },
  process: (id: string, doc: string, strategy: string) =>
    post<DocumentRecord>(`${kbPath(id)}/documents/${doc}/process`, { strategy }),
  tree: (id: string, doc: string) => get<DocumentIndex>(`${kbPath(id)}/documents/${doc}/pageindex`),
  buildTree: (id: string, doc: string, force_rebuild: boolean) =>
    post<DocumentIndex>(`${kbPath(id)}/documents/${doc}/pageindex`, {
      pages_per_leaf: 2,
      branching_factor: 4,
      force_rebuild,
    }),
  deleteTree: async (id: string, doc: string) => {
    await http.delete(`${kbPath(id)}/documents/${doc}/pageindex`);
  },
  chat: (id: string, body: unknown) => post<Answer>(`${kbPath(id)}/adaptive/chat`, body),
  route: (id: string, body: unknown) =>
    post<Record<string, unknown>>(`${kbPath(id)}/adaptive/route`, body),
  retrieve: (id: string, mode: string, body: unknown) =>
    post<RetrievalResponse>(`${kbPath(id)}/retrieve/${mode}`, body),
  conversations: (id: string) => get<Conversation[]>(`${kbPath(id)}/conversations`),
  createConversation: (id: string, title: string) =>
    post<Conversation>(`${kbPath(id)}/conversations`, { title }),
  messages: (id: string, c: string) => get<Message[]>(`${kbPath(id)}/conversations/${c}/messages`),
  sendMessage: (id: string, c: string, body: unknown) =>
    post<unknown>(`${kbPath(id)}/conversations/${c}/chat`, body),
  datasets: (id: string) => get<Dataset[]>(`${kbPath(id)}/benchmarks/datasets`),
  createDataset: (id: string, body: unknown) =>
    post<Dataset>(`${kbPath(id)}/benchmarks/datasets`, body),
  runs: (id: string) => get<Run[]>(`${kbPath(id)}/benchmarks/runs`),
  run: (id: string, body: unknown) => post<Run>(`${kbPath(id)}/benchmarks/runs`, body),
  results: (id: string, run: string) =>
    get<BenchmarkResult[]>(`${kbPath(id)}/benchmarks/runs/${run}/results`),
  stats: () => get<Record<string, unknown>>('/performance/stats'),
  evaluate: (id: string, body: unknown) =>
    post<Record<string, unknown>>(`${kbPath(id)}/evaluation/answer`, body),
};
